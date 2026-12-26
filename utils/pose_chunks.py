"""Chunks of end-effector poses as policy actions: encode, decode, and pick the targets to execute.

A vec10 is `[x, y, z, r6, gripper]`, with r6 the X column, then the Y column of the rotation. A
pose7 is `xyz + (x, y, z, w)`.

Alignment of one chunk for frame `t`, with `window` 2 and `horizon` 16::

    step              t-1   t     t+1   ...   t+14
    observed          x     x
    chunk position    0     1     2     ...   15

The poses of a chunk are the TARGET poses of the steps, relative to the pose measured at `t`, in
the gripper frame at `t`: `delta = inv(poses[t]) @ targets[t - 1 + k]`. The caller supplies the
targets. With commanded poses, position 1 is the command of step `t`. The gripper value of each
step goes into the chunk unchanged.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def pose7_to_matrix(pose7: np.ndarray) -> np.ndarray:
    """(..., 7) xyz + quaternion (x, y, z, w) to (..., 4, 4) homogeneous transforms."""
    pose7 = np.asarray(pose7, dtype=float)
    X = np.zeros((*pose7.shape[:-1], 4, 4))
    R = Rotation.from_quat(pose7[..., 3:].reshape(-1, 4)).as_matrix()
    X[..., :3, :3] = R.reshape(*pose7.shape[:-1], 3, 3)
    X[..., :3, 3] = pose7[..., :3]
    X[..., 3, 3] = 1.0
    return X


def matrix_to_pose7(X: np.ndarray) -> np.ndarray:
    """(..., 4, 4) to (..., 7) xyz + quaternion (x, y, z, w), w >= 0."""
    X = np.asarray(X, dtype=float)
    quat = Rotation.from_matrix(X[..., :3, :3].reshape(-1, 3, 3)).as_quat()
    quat *= np.where(quat[:, 3:] < 0.0, -1.0, 1.0)
    return np.concatenate([X[..., :3, 3], quat.reshape(*X.shape[:-2], 4)], axis=-1)


def rot6d(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) to (..., 6): the X column, then the Y column."""
    R = np.asarray(R)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """(..., 6) to a proper rotation (..., 3, 3) by Gram-Schmidt on the two columns."""
    r6 = np.asarray(r6, dtype=float)
    a1, a2 = r6[..., :3], r6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def pose_to_vec10(X: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """(..., 4, 4) and (...,) gripper values to (..., 10)."""
    X = np.asarray(X, dtype=float)
    gripper = np.asarray(gripper, dtype=float)
    return np.concatenate([X[..., :3, 3], rot6d(X[..., :3, :3]), gripper[..., None]], axis=-1)


def vec10_to_pose(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., 10) to (..., 4, 4) and (...,) gripper values. Gram-Schmidt rebuilds the rotation."""
    v = np.asarray(v, dtype=float)
    X = np.zeros((*v.shape[:-1], 4, 4))
    X[..., :3, :3] = rot6d_to_matrix(v[..., 3:9])
    X[..., :3, 3] = v[..., :3]
    X[..., 3, 3] = 1.0
    return X, v[..., 9].copy()


def _inv(X: np.ndarray) -> np.ndarray:
    """Inverse of rigid transforms (..., 4, 4)."""
    R_T = np.swapaxes(X[..., :3, :3], -1, -2)
    out = np.zeros_like(X)
    out[..., :3, :3] = R_T
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", R_T, X[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def encode_chunks(
    poses: np.ndarray, targets: np.ndarray, gripper: np.ndarray, horizon: int = 16, window: int = 2
) -> np.ndarray:
    """One chunk of relative target poses for each step of an episode.

    Args:
        poses: (T, 4, 4) measured poses, the start poses of the chunks.
        targets: (T, 4, 4) target pose of each step.
        gripper: (T,) gripper value of each step.
        horizon: number of steps in a chunk.
        window: number of observation steps. A chunk starts at the first of them.

    Returns:
        (T, horizon, 10): row t, position k is the vec10 of `inv(poses[t]) @ targets[j]` with
        `gripper[j]`, `j = clip(t - (window - 1) + k, 0, T - 1)`.
    """
    T = poses.shape[0]
    t = np.arange(T)[:, None]
    j = np.clip(t - (window - 1) + np.arange(horizon)[None, :], 0, T - 1)  # (T, horizon)
    return pose_to_vec10(_inv(poses)[:, None] @ targets[j], np.asarray(gripper)[j])


def decode_chunk(chunk: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Absolute poses of a chunk: the inverse of `encode_chunks`.

    Args:
        chunk: (..., K, 10) relative poses.
        pose: (..., 7) pose7 measured at the start of the chunk.

    Returns:
        (..., K, 10) vec10 with absolute poses. The gripper values do not change.
    """
    delta, gripper = vec10_to_pose(chunk)
    return pose_to_vec10(pose7_to_matrix(pose)[..., None, :, :] @ delta, gripper)


def chunk_targets(chunk: np.ndarray, pose: np.ndarray, n_steps: int, lookahead: int) -> np.ndarray:
    """The absolute targets to send in the next `n_steps` steps.

    The pose target is `lookahead` steps ahead. Commanded poses need 0: they already point ahead
    of the arm. The gripper value is always a command and has no lookahead.

    Args:
        chunk: (..., K, 10) relative poses that start at the current step, K >= n_steps + lookahead.
        pose: (..., 7) pose7 measured at the current step.

    Returns:
        (..., n_steps, 10) vec10 with absolute poses.
    """
    if chunk.shape[-2] < n_steps + lookahead:
        raise ValueError(f"{n_steps} steps with lookahead {lookahead} need more than {chunk.shape[-2]} chunk steps")
    absolute = decode_chunk(chunk, pose)
    targets = absolute[..., lookahead : lookahead + n_steps, :].copy()
    targets[..., 9] = absolute[..., :n_steps, 9]
    return targets
