"""Parts for a policy that predicts the clean pose chunk (`predict` = clean or prodmp).

Outside the policy, one step of a chunk has 10 values `[x, y, z, r6, gripper]` (utils/pose_chunks.py).
Inside, it has 7 values `[x, y, z, rotation vector, gripper]`.
`pypose` and `mp_pytorch` are imported where they are used: `predict` = noise works without them.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def to_vec7(chunk: torch.Tensor) -> torch.Tensor:
    """(..., 10) to (..., 7). Also (..., 9), a pose without gripper value, to (..., 6)."""
    import pypose as pp

    a1, a2 = chunk[..., 3:6].double(), chunk[..., 6:9].double()
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    R = torch.stack([b1, b2, torch.linalg.cross(b1, b2)], dim=-1)
    rotvec = pp.mat2SO3(R, check=False).Log().tensor().to(chunk.dtype)
    return torch.cat([chunk[..., :3], rotvec, chunk[..., 9:]], dim=-1)


def to_vec10(chunk: torch.Tensor) -> torch.Tensor:
    """(..., 7) to (..., 10)."""
    import pypose as pp

    R = pp.so3(chunk[..., 3:6].double()).Exp().matrix().to(chunk.dtype)  # float64: autocast does not touch it
    return torch.cat([chunk[..., :3], R[..., :, 0], R[..., :, 1], chunk[..., 6:]], dim=-1)


class ProDMPDecoder(nn.Module):
    """Replaces a pose chunk by the ProDMP curve that fits it best and starts at a given pose.

    A ProDMP curve with start velocity 0 is linear in its weights w and its start s: `A w + b s`.
    So the fit of the weights to y, then their decoding, is `A pinv(A) (y - b s) + b s`.
    All six dimensions use the same A and b. `utils/prodmp.py` provides them.
    """

    def __init__(self, num_weights: int, horizon: int):
        super().__init__()
        from utils.prodmp import ProDMP

        prodmp = ProDMP(num_weights, horizon=horizon)
        n = prodmp.num_params  # the shape weights and the goal
        identity = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=torch.float64)
        # x is a plain position, so its curve shows A and b: one unit weight each, then a unit start
        unit_weights = torch.zeros(n, 6, n, dtype=torch.float64)
        unit_weights[:, 0] = torch.eye(n, dtype=torch.float64)
        A = prodmp.decode(unit_weights, identity.expand(n, -1))[..., 0].T  # (horizon, n)
        unit_start = identity.clone()
        unit_start[0] = 1.0
        b = prodmp.decode(torch.zeros(6, n, dtype=torch.float64), unit_start)[:, 0]  # (horizon,)
        # the product in float64: A alone has a high condition number
        self.register_buffer("projection", (A @ torch.linalg.pinv(A)).float())
        self.register_buffer("start_response", b.float())

    def forward(self, chunk: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """chunk: (B, horizon, 6) in metres and radians, start: (B, 6). Returns (B, horizon, 6)."""
        with torch.autocast(chunk.device.type, enabled=False):  # fp32, also in a mixed precision run
            free = self.start_response[:, None] * start[:, None, :].float()  # the curve with w = 0
            return self.projection @ (chunk.float() - free) + free
