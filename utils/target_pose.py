"""Target poses: where the gripper should go next, as an optional goal input of the policy.

A target is an absolute gripper pose. The network never gets it. The network gets the target seen
from the gripper, `inv(X_gripper) @ X_target`, as 9 numbers: the position divided by
`POSITION_SCALE`, then the X column and the Y column of the rotation.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from utils.pose_chunks import pose7_to_matrix, rot6d

TARGET_DIM = 9
POSITION_SCALE = 0.1  # metres
# a gripper switch that is reversed within this number of steps does not count
MIN_SWITCH_STEPS = 10
TARGET_MODES = ("image", "target", "both")


def switch_frames(gripper: np.ndarray) -> tuple[list[int], int]:
    """The frames where the gripper command changes, and the number of ignored changes.

    A change that is reversed within `MIN_SWITCH_STEPS` steps is ignored, and so is its reversal.
    """
    changes = (np.flatnonzero(np.diff(np.sign(gripper))) + 1).tolist()
    kept = []
    i = 0
    while i < len(changes):
        if i + 1 < len(changes) and changes[i + 1] - changes[i] <= MIN_SWITCH_STEPS:
            i += 2
        else:
            kept.append(changes[i])
            i += 1
    return kept, len(changes) - len(kept)


def target_frames(n_frames: int, switches: list[int]) -> np.ndarray:
    """(T,) for each frame t the frame of its target: the next switch after t, else the last frame."""
    ends = np.array([*switches, n_frames - 1])
    index = np.searchsorted(ends, np.arange(n_frames), side="right")
    return ends[np.minimum(index, len(ends) - 1)]


def target_input(poses: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The network input (..., 9) of targets (..., 4, 4), seen from the measured poses (..., 7)."""
    delta = np.linalg.solve(pose7_to_matrix(poses), targets)
    return np.concatenate([delta[..., :3, 3] / POSITION_SCALE, rot6d(delta[..., :3, :3])], axis=-1)


def mean_pose(poses: np.ndarray) -> np.ndarray:
    """The mean (4, 4) of poses (N, 7)."""
    X = np.eye(4)
    X[:3, :3] = Rotation.from_quat(poses[:, 3:]).mean().as_matrix()
    X[:3, 3] = poses[:, :3].mean(axis=0)
    return X


def task_targets(eefs: list[np.ndarray], grippers: list[np.ndarray]) -> np.ndarray:
    """The targets (K, 4, 4) of one task from its demos: one per switch, then the end pose.

    eefs: (T, 7) measured poses of each demo. grippers: (T,) gripper commands of each demo.
    Only the demos with the most frequent number of switches count. Each target is their mean.
    """
    switches = [switch_frames(gripper)[0] for gripper in grippers]
    counts = [len(x) for x in switches]
    n_switches = max(sorted(set(counts)), key=counts.count)
    poses = np.stack([eef[[*frames, len(eef) - 1]] for eef, frames in zip(eefs, switches) if len(frames) == n_switches])
    return np.stack([mean_pose(poses[:, k]) for k in range(n_switches + 1)])


class TargetTracker:
    """The current target of each simulator in one batch of rollouts, and its record.

    The next target follows when the executed gripper command changes its sign, at most once in
    `MIN_SWITCH_STEPS` steps.
    """

    def __init__(self, targets: np.ndarray, num_envs: int, poses: np.ndarray, shift) -> None:
        """targets: (K, 4, 4) of the task. poses: (N, 7) measured poses after the reset.

        shift: metres in base axes, moves only the first target.
        """
        self.targets = targets.copy()
        self.shift = [float(x) for x in shift]
        self.targets[0, :3, 3] += self.shift
        self.index = np.zeros(num_envs, dtype=int)
        self.sign = np.zeros(num_envs)  # of the last command, 0: no command yet
        self.advanced_at = np.full(num_envs, -MIN_SWITCH_STEPS)
        self.first_switch = [None] * num_envs
        self.done = np.zeros(num_envs, dtype=bool)
        self.paths = [[pose.tolist()] for pose in poses]
        self.step_count = 0

    def input(self, poses: np.ndarray) -> np.ndarray:
        """(N, 9) the network input at the measured poses (N, 7)."""
        return target_input(poses, self.targets[self.index])

    def step(self, commands: np.ndarray, poses: np.ndarray, done: np.ndarray) -> None:
        """Take over one executed step: gripper commands (N,), and the measured poses (N, 7) after it."""
        sign = np.sign(commands)
        for i in np.flatnonzero(~self.done):
            if sign[i] != 0 and self.sign[i] != 0 and sign[i] != self.sign[i]:
                if self.first_switch[i] is None:
                    self.first_switch[i] = self.step_count
                if self.step_count - self.advanced_at[i] >= MIN_SWITCH_STEPS:
                    self.index[i] = min(self.index[i] + 1, len(self.targets) - 1)
                    self.advanced_at[i] = self.step_count
            if sign[i] != 0:
                self.sign[i] = sign[i]
            self.paths[i].append(poses[i].tolist())
        self.done |= done
        self.step_count += 1

    def records(self) -> list[dict]:
        """One record per episode.

        first_target: 4x4 in base axes, with the shift. gripper_path: measured poses (xyz + quaternion),
        entry k is the pose before step k. first_switch_step: the step that sent the first changed
        gripper command, null without one.
        """
        return [
            {
                "shift": self.shift,
                "first_target": self.targets[0].tolist(),
                "gripper_path": path,
                "first_switch_step": first_switch,
            }
            for path, first_switch in zip(self.paths, self.first_switch)
        ]
