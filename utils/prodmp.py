"""ProDMP (arXiv 2210.01531) curves for the pose part of chunks, a thin wrapper around `mp_pytorch`.

One dimension of a curve is `y(t) = c1 * y1(t) + c2 * y2(t) + Phi(t) @ w`. `c1` and `c2` follow from
the start position and the start velocity, which is 0 here. `w` holds the shape weights and one goal.
The six dimensions are the position and the rotation vector, both in the frame of the chunk.
The gripper value is not part of the curve.
"""

import logging

import pypose as pp
import torch
from mp_pytorch.mp import MPFactory

from utils.pose_chunks import rot6d_to_matrix

ALPHA = 25.0  # spring constant of the motion equation, with beta = alpha / 4 (critically damped)
ALPHA_PHASE = 1.0  # decay of the phase variable over one duration
BASIS_BANDWIDTH_FACTOR = 3
NUM_DOF = 6
# `mp_pytorch` reports this on the root logger in each fit with a given start
logging.getLogger().addFilter(lambda record: record.msg != "ProDMP uses the given initial conditions")


def _position_rotvec(pose: torch.Tensor) -> torch.Tensor:
    """(..., 9 or more) position and two rotation matrix columns to (..., 6) position and rotation vector."""
    R = torch.from_numpy(rot6d_to_matrix(pose[..., 3:9].numpy()))
    rotvec = pp.mat2SO3(R, check=False).Log().tensor()
    return torch.cat([pose[..., :3], rotvec], dim=-1)


class ProDMP:
    """Curves over one chunk. All tensors are on the CPU, in float64.

    A pose is a vec9 `[x, y, z, r6]` as in `utils/pose_chunks.py`. A vec10 also works, the gripper value
    is ignored. `start` is the pose at chunk position 0, in the same frame as the chunk.
    """

    def __init__(self, num_weights: int, horizon: int = 16, rate_hz: float = 20.0, auto_scale_basis: bool = False):
        """
        Args:
            num_weights: shape weights of each dimension, without the goal.
            horizon: number of steps in a chunk, the first one is the start.
            rate_hz: steps per second. The duration of a curve is `(horizon - 1) / rate_hz`.
            auto_scale_basis: scale each basis function to a maximum of 1. Changes the size of `w` only.
        """
        self.num_params = num_weights + 1
        self.times = torch.arange(horizon, dtype=torch.float64) / rate_hz
        self.mp = MPFactory.init_mp(
            mp_type="prodmp",
            num_dof=NUM_DOF,
            tau=(horizon - 1) / rate_hz,
            dtype=torch.float64,
            mp_args=dict(
                num_basis=num_weights,
                basis_bandwidth_factor=BASIS_BANDWIDTH_FACTOR,
                num_basis_outside=0,
                alpha=ALPHA,
                alpha_phase=ALPHA_PHASE,
                dt=0.001,  # step of the precomputed integrals, in seconds
                weights_scale=1.0,
                goal_scale=1.0,
                auto_scale_basis=auto_scale_basis,
            ),
        )

    def _conditions(self, start: torch.Tensor) -> dict:
        """The arguments of `mp_pytorch` that are the same for `fit` and `decode`."""
        batch = start.shape[:-1]
        init_pos = _position_rotvec(start)
        return dict(
            times=self.times.expand(*batch, -1),
            init_time=torch.zeros(batch, dtype=torch.float64),
            init_pos=init_pos,
            init_vel=torch.zeros_like(init_pos),
        )

    def fit(self, chunk: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """Least squares fit of the curve to the poses of a chunk.

        Args:
            chunk: (..., horizon, 9 or 10) poses. Position 0 has no effect, the curve starts at `start`.
            start: (..., 9 or 10) start pose.

        Returns:
            w: (..., 6, num_weights + 1), the shape weights and then the goal of each dimension.
        """
        # no ridge term: the default of the library (1e-9) changes the weights and increases the fit error
        params = self.mp.learn_mp_params_from_trajs(trajs=_position_rotvec(chunk), reg=0.0, **self._conditions(start))[
            "params"
        ]
        return params.reshape(*params.shape[:-1], NUM_DOF, self.num_params)

    def decode(self, w: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """The poses of the curve with weights `w` from `start`.

        Args:
            w: (..., 6, num_weights + 1) from `fit`.
            start: (..., 9 or 10) start pose.

        Returns:
            (..., horizon, 9) poses.
        """
        curve = self.mp.get_traj_pos(params=w.flatten(-2), **self._conditions(start))
        R = pp.so3(curve[..., 3:]).Exp().matrix()
        return torch.cat([curve[..., :3], R[..., :, 0], R[..., :, 1]], dim=-1)
