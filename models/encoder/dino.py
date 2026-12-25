from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True


def _fused_attention(attn, x):
    """Forward pass of a DINOv2 attention layer with PyTorch's fused attention.

    Without xFormers, the DINOv2 code computes the attention by hand, which is slow.
    """
    b, n, c = x.shape
    q, k, v = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
    return attn.proj_drop(attn.proj(x))


class DinoV2Encoder(nn.Module):
    def __init__(self, name, feature_key, output_dim=None, postprocess=None, n_patches=256):
        super().__init__()
        print("Encoder feature_key:", feature_key)
        self.name = name
        self.base_model = torch.hub.load("facebookresearch/dinov2:b48308a", name)
        # the network runs in fp16, its input and output stay fp32
        self.base_model.half()
        # set on these layer objects only, the DINOv2 classes stay as they are
        for block in self.base_model.blocks:
            block.attn.forward = partial(_fused_attention, block.attn)
        self._compiled = None
        self.feature_key = feature_key
        self.emb_dim = self.base_model.num_features
        self.output_dim = self.emb_dim  # for compatibility
        if feature_key == "x_norm_patchtokens":
            self.latent_ndim = 2
        elif feature_key == "x_norm_clstoken":
            self.latent_ndim = 1
        else:
            raise ValueError(f"Invalid feature key: {feature_key}")

        self.patch_size = self.base_model.patch_size

        self.postprocess = postprocess
        if postprocess is not None:
            if postprocess == "avg_pool":
                self.latent_ndim = 1

        self.normalization = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # self.normalization = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

    def forward(self, x):
        assert x.max() <= 1.0 and x.min() >= 0, "expect 0..1 range"
        return self._embed(x, self.base_model.forward_features)

    def compiled(self):
        """A faster forward pass for a fixed input shape, e.g. for rollouts.

        Each new input shape compiles again, which takes several seconds. It does not
        check the range of the input, because that makes the CPU wait for the GPU.
        """
        if self._compiled is None:
            features = torch.compile(self.base_model.forward_features, mode="reduce-overhead", fullgraph=True)
            self._compiled = partial(self._embed, features=features)
        return self._compiled

    def _embed(self, x, features):
        # Accept arbitrary number of leading dimensions before (C, H, W)
        # and preserve them on return.
        # Example: input shape (...prefix, C, H, W)
        x = self.normalization(x)

        prefix_shape = x.shape[:-3]
        c, h, w = x.shape[-3:]

        # Collapse all leading dims into a single batch dimension for the base model
        prod_prefix = 1
        for d in prefix_shape:
            prod_prefix *= d
        x = x.reshape(prod_prefix, c, h, w)

        # float() copies, which matters when compiled: CUDA graphs reuse their output memory
        emb = features(x.half())[self.feature_key].float()
        emb = emb.reshape(*prefix_shape, *emb.shape[1:])

        if self.postprocess == "avg_pool":
            emb = torch.mean(emb, dim=-2)  # (...prefix, E)

        if self.latent_ndim == 1:
            emb = emb.unsqueeze(len(prefix_shape))

        return emb
