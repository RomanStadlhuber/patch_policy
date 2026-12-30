"""Fast DDIM sampling with a TransformerForDiffusion. Same weights and same math as its forward().

The patch tokens do not depend on the timestep, and no layer mixes them with the time token.
So their keys and values are computed once per call, and those of the time tokens once per schedule.
"""

import copy
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def ddim_coefficients(alphas_cumprod: torch.Tensor, timesteps: Sequence[int], eta: float) -> torch.Tensor:
    """One row per step: sqrt(a_t), sqrt(1 - a_t), sqrt(a_prev), scale of the predicted noise, scale of new noise.

    a_prev belongs to the next entry of `timesteps`, so any spacing is right. The last step goes to a_prev = 1.
    DDIMScheduler.step() derives a_prev from an even spacing instead.
    """
    a = alphas_cumprod.double().cpu()[list(timesteps)]
    a_prev = torch.cat([a[1:], torch.ones(1, dtype=a.dtype)])
    std = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).sqrt()
    return torch.stack([a.sqrt(), (1 - a).sqrt(), a_prev.sqrt(), (1 - a_prev - std**2).sqrt(), std], dim=1).float()


class CachedSampler(nn.Module):
    """Samples actions with its own copy of the network.

    With `compiled`, the first call takes about 10 s, and so does the first call with a new batch size.
    """

    @torch.inference_mode(False)  # normal tensors, which refresh() can update in any mode
    def __init__(self, net: nn.Module, dtype: torch.dtype, compiled: bool):
        super().__init__()
        self.net = copy.deepcopy(net).to(dtype).requires_grad_(False)
        self.dtype = dtype
        self.n_head = net.decoder.layers[0].self_attn.num_heads
        self.register_buffer("self_mask", net.mask == 0)  # True: may attend
        self.register_buffer("cross_mask", net.memory_mask == 0)
        # per step: DDIM coefficients, keys and values of the time token, time part of the action tokens
        self.schedule = []
        self.eta = 0.0
        if compiled:
            # Three small graphs, each call uses two of them. To compile the whole loop takes minutes.
            options = dict(mode="reduce-overhead", fullgraph=True)
            encode, step = torch.compile(self._encode, **options), torch.compile(self._step, **options)
            output = torch.compile(self._output, **options)
            # CUDA graphs reuse their output memory, so keep a copy
            self._encode = lambda *args: encode(*args).clone()
            self._step = lambda *args: step(*args).clone()
            self._output = lambda *args: output(*args).clone()

    @torch.inference_mode(False)
    @torch.no_grad()
    def refresh(self, net: nn.Module, alphas_cumprod: torch.Tensor, timesteps: Sequence[int], eta: float) -> None:
        """Take over the weights of `net` and the schedule. Nothing compiles again."""
        # the compiled graphs hold the addresses of the weights: write into the existing tensors
        torch._foreach_copy_(list(self.net.parameters()), list(net.parameters()))
        device = self.self_mask.device
        self.eta = eta
        coefficients = ddim_coefficients(alphas_cumprod, timesteps, eta).to(device)
        emb = self.net.time_emb(torch.tensor(timesteps, device=device)).to(self.dtype)
        time_kv = self._memory_kv(self.net.encoder(emb.unsqueeze(1) + self.net.cond_pos_emb[:, :1]))
        # checkpoints from before action_time_emb do not have it
        action_time_emb = getattr(self.net, "action_time_emb", None)
        time_emb = torch.zeros_like(emb) if action_time_emb is None else action_time_emb(emb)
        # the tokens of the steps are a batch here: cut it into one batch of 1 per step
        self.schedule = [
            (c, kv.clone(), e.clone()) for c, kv, e in zip(coefficients, time_kv.split(1, dim=2), time_emb.split(1))
        ]

    @torch.inference_mode(False)  # the graphs fail when inference and normal mode take turns
    @torch.no_grad()
    def forward(
        self, noise: torch.Tensor, cond: torch.Tensor, to_clean: Callable[[torch.Tensor], torch.Tensor] | None = None
    ) -> torch.Tensor:
        """noise: (B, T, action_dim), cond: (B, S, cond_dim). Returns the normalized actions.

        to_clean: None for a network that predicts the noise. Else the network predicts the clean
        actions, and to_clean turns its output (fp32) into them. It runs outside the compiled graphs.
        """
        x = noise.clone()  # a normal tensor, also when the caller is in inference mode
        patch_kv = self._encode(cond.to(self.dtype))
        for coefficients, time_kv, time_emb in self.schedule:
            if to_clean is None:
                x = self._step(x, coefficients, time_kv, time_emb, patch_kv)
            else:
                output = self._output(x, time_kv, time_emb, patch_kv)
                sqrt_a, sqrt_b, sqrt_a_prev, eps_scale, _ = coefficients.unbind()
                x0 = to_clean(output).clamp(-1, 1)
                eps = (x - sqrt_a * x0) / sqrt_b  # of the clamped x0
                x = sqrt_a_prev * x0 + eps_scale * eps
            if self.eta > 0:
                x = x + coefficients[4] * torch.randn_like(x)
        return x

    def _encode(self, cond):
        """Keys and values of the patch tokens."""
        net = self.net
        return self._memory_kv(net.encoder(net.cond_obs_emb(cond) + net.cond_pos_emb[:, 1:]))

    def _step(self, x, coefficients, time_kv, time_emb, patch_kv):
        """One DDIM step without its new noise. The update is in fp32, also when the network is in fp16."""
        sqrt_a, sqrt_b, sqrt_a_prev, eps_scale, _ = coefficients.unbind()
        eps = self._predict_noise(x.to(self.dtype), time_kv, time_emb, patch_kv).float()
        x0 = ((x - sqrt_b * eps) / sqrt_a).clamp(-1, 1)
        return sqrt_a_prev * x0 + eps_scale * eps

    def _output(self, x, time_kv, time_emb, patch_kv):
        """The output of the network in fp32."""
        return self._predict_noise(x.to(self.dtype), time_kv, time_emb, patch_kv).float()

    def _predict_noise(self, sample, time_kv, time_emb, patch_kv):
        """The decoder of the network, in eval mode. It returns what the network predicts."""
        net = self.net
        x = net.input_emb(sample) + time_emb + net.pos_emb[:, : sample.shape[1]]
        for i, layer in enumerate(net.decoder.layers):
            attn = layer.self_attn
            q, k, v = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
            q, k, v = self._heads(q), self._heads(k), self._heads(v)
            weights = self._attention_weights(q @ k.mT, self.self_mask)
            x = x + self._merge_heads(attn, weights @ v)

            attn = layer.multihead_attn
            weight, bias = attn.in_proj_weight.chunk(3)[0], attn.in_proj_bias.chunk(3)[0]
            q = self._heads(F.linear(layer.norm2(x), weight, bias))
            # token 0 is the time token. Joined at the scores, which are much smaller than the keys.
            scores = torch.cat([q @ time_kv[0, i].mT, q @ patch_kv[0, i].mT], dim=-1)
            weights = self._attention_weights(scores, self.cross_mask)
            y = weights[..., :1] @ time_kv[1, i] + weights[..., 1:] @ patch_kv[1, i]
            x = x + self._merge_heads(attn, y)

            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm3(x))))
        return net.head(net.ln_f(x))

    def _memory_kv(self, memory):
        """Cross-attention keys and values of all layers: (2, layer, B, head, token, dim)."""
        keys, values = [], []
        for layer in self.net.decoder.layers:
            attn = layer.multihead_attn
            _, w_k, w_v = attn.in_proj_weight.chunk(3)
            _, b_k, b_v = attn.in_proj_bias.chunk(3)
            keys.append(self._heads(F.linear(memory, w_k, b_k)))
            values.append(self._heads(F.linear(memory, w_v, b_v)))
        return torch.stack([torch.stack(keys), torch.stack(values)])

    def _attention_weights(self, scores, mask):
        """Plain attention: for a few action tokens it is much faster than the fused kernels of PyTorch."""
        head_dim = self.net.pos_emb.shape[-1] // self.n_head
        return (scores * head_dim**-0.5).masked_fill(~mask, float("-inf")).softmax(-1)

    def _heads(self, x):
        return x.unflatten(-1, (self.n_head, -1)).transpose(1, 2)

    @staticmethod
    def _merge_heads(attn, y):
        return attn.out_proj(y.transpose(1, 2).flatten(2))
