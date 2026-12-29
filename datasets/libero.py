import json
import torch
import einops
import numpy as np
from importlib.util import find_spec
from pathlib import Path
from scipy.spatial.transform import Rotation
from torch.nn.utils.rnn import pad_sequence
from datasets.core import TrajectoryDataset, frames_for
from collections.abc import Collection, Sequence

from datasets.types import Sample, StreamFrames
from utils.pose_chunks import encode_chunks, pose7_to_matrix
from utils.target_pose import switch_frames, target_frames, target_input, task_targets


def commanded_poses(eef: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """The goal pose (T, 4, 4) that the OSC_POSE controller of the simulator got in each step.

    eef: (T, 7) measured poses, xyz + quaternion (x, y, z, w)
    actions: (T, 7) recorded actions. Dims 0 to 5 are a position and a rotation delta in base
        axes. The controller scales them and adds them to the measured pose.

    Exception: for a rotation delta of exactly zero, the controller holds its old rotation
    goal. This function uses the measured rotation in that step.
    """
    # read the file directly: the import of robosuite is slow and this needs no simulator
    package = Path(find_spec("robosuite").submodule_search_locations[0])
    scale = json.loads((package / "controllers/config/osc_pose.json").read_text())["output_max"]
    delta = actions[:, :6] * np.array(scale)
    targets = pose7_to_matrix(eef)
    targets[:, :3, 3] += delta[:, :3]
    targets[:, :3, :3] = Rotation.from_rotvec(delta[:, 3:]).as_matrix() @ targets[:, :3, :3]
    return targets


class LiberoGoalDataset(TrajectoryDataset):
    # one goal image per task, repeated for every requested frame
    goal_per_episode = True
    # control steps per second of the recorded demos
    step_rate_hz = 20

    # data structure:
    # libero_goal
    #      task_name
    #          demo_{i}
    #              agentview_image.mp4
    #              robot0_eye_in_hand_image.mp4
    #              robot0_joint_pos.npy
    #              robot0_eef.npy
    #              robot0_gripper_qpos.npy
    #              object_states.npy
    #              actions.npy
    #
    # action_format:
    #   original: the recorded commands, (T, 7)
    #   pose_chunk: one chunk of commanded poses per frame, relative to the measured pose,
    #       (T, horizon, 10), see utils/pose_chunks.py. window: observation steps, a chunk starts at the first
    # target_pose: a second goal stream, the target pose seen from the gripper, (T, 9), see utils/target_pose.py
    def __init__(
        self,
        data_directory,
        subset_fraction: float | None = None,
        view_idx: int | None = None,
        action_format: str = "original",
        horizon: int = 16,
        window: int = 2,
        target_pose: bool = False,
    ):
        if action_format not in ("original", "pose_chunk"):
            raise ValueError(f"action_format must be original or pose_chunk, got {action_format}")
        self.dir = Path(data_directory) / "libero_goal"
        self.view_idx = view_idx
        self.task_names = list(self.dir.iterdir())
        self.task_names.sort()
        self.demos = []
        for task_name in self.task_names:
            self.demos += list(task_name.iterdir())

        self.subset_fraction = subset_fraction
        if self.subset_fraction:
            assert 0 < self.subset_fraction <= 1
            n = int(len(self.demos) * self.subset_fraction)
            self.demos = self.demos[:n]
        self.task_ids = [self.task_names.index(demo.parent) for demo in self.demos]
        print(f"######### LiberoGoalDataset: loaded {len(self.demos)} demos")

        # prefetch all npy data
        self.joint_pos = []
        self.eef = []
        self.gripper_qpos = []
        self.object_states = []
        self.states = []
        self.actions = []
        for demo in self.demos:
            self.joint_pos.append(np.load(demo / "robot0_joint_pos.npy"))
            self.eef.append(np.load(demo / "robot0_eef.npy"))
            self.gripper_qpos.append(np.load(demo / "robot0_gripper_pos.npy"))
            self.object_states.append(np.load(demo / "object_states.npy"))
            state = np.concatenate(
                [
                    self.joint_pos[-1],
                    self.eef[-1],
                    self.gripper_qpos[-1],
                    self.object_states[-1],
                ],
                axis=1,
            )
            act = np.load(demo / "actions.npy")
            self.states.append(torch.from_numpy(state))
            self.actions.append(torch.from_numpy(act))

        # before the actions change their format below: the gripper command is the last action dim
        self.targets = None
        if target_pose:
            self.grippers = [act[:, 6].numpy() for act in self.actions]
            self.targets = self._demo_targets()

        # pad state dimension to same length for linear probe diagnostics
        MAX_DIM = 128
        for i in range(len(self.states)):
            self.states[i] = torch.cat(
                [
                    self.states[i],
                    torch.zeros(self.states[i].shape[0], MAX_DIM - self.states[i].shape[1]),
                ],
                dim=1,
            )
        # pad states and actions to the same time length
        self.states = pad_sequence(self.states, batch_first=True).float()
        if action_format == "pose_chunk":
            # one tensor per demo, not padded. The gripper command is the last action dim
            for i, (eef, act) in enumerate(zip(self.eef, self.actions)):
                act = act.numpy()
                chunks = encode_chunks(pose7_to_matrix(eef), commanded_poses(eef, act), act[:, 6], horizon, window)
                self.actions[i] = torch.from_numpy(chunks).float()
        else:
            self.actions = pad_sequence(self.actions, batch_first=True).float()

        # last frame goal
        self.goals = None
        goals = []
        for i in range(0, len(self.demos), 50):
            last_obs = self.get_frames(i, [-1])["obs"]  # 1 V C H W
            goals.append(last_obs)
        self.goals = goals

    def _demo_targets(self) -> list[torch.Tensor]:
        """(T, 9) per demo. Prints the ignored gripper switches of each task."""
        targets = []
        ignored = dict.fromkeys(range(len(self.task_names)), 0)
        for task_id, eef, gripper in zip(self.task_ids, self.eef, self.grippers):
            switches, n_ignored = switch_frames(gripper)
            ignored[task_id] += n_ignored
            poses = pose7_to_matrix(eef[target_frames(len(eef), switches)])
            targets.append(torch.from_numpy(target_input(eef, poses)).float())
        for task_id, n_ignored in ignored.items():
            print(f"target_pose: {self.task_names[task_id].name}: ignored {n_ignored} reversed gripper switches")
        return targets

    def get_task_targets(self, indices: Sequence[int]) -> list[np.ndarray]:
        """The mean target poses (K, 4, 4) of each task, from the demos `indices`."""
        result = []
        for task_id in range(len(self.task_names)):
            demos = [i for i in indices if self.task_ids[i] == task_id]
            result.append(task_targets([self.eef[i] for i in demos], [self.grippers[i] for i in demos]))
        return result

    def __len__(self):
        return len(self.demos)

    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: StreamFrames | None = None,
        skip: Collection[str] = (),
    ) -> Sample:
        demo = self.demos[idx]
        sample: Sample = {}
        if "obs" not in skip:
            agentview_obs = torch.load(
                str(demo / "agentview_image.pth"),
            )
            robotview_obs = torch.load(
                str(demo / "robot0_eye_in_hand_image.pth"),
            )
            agentview = agentview_obs[frames]
            robotview = robotview_obs[frames]
            obs = torch.stack([agentview, robotview], dim=1)
            obs = einops.rearrange(obs, "T V H W C -> T V C H W") / 255.0
            if self.view_idx is not None:
                obs = obs[:, self.view_idx : self.view_idx + 1]
            sample["obs"] = obs

        if "action" not in skip:
            sample["action"] = self.actions[idx][frames_for("action", frames, stream_frames)]
        if "target" not in skip and self.targets is not None:
            sample["target"] = self.targets[idx][frames_for("target", frames, stream_frames)]
        if "goal" not in skip and self.goals is not None:
            task_idx = idx // 50
            sample["goal"] = self.goals[task_idx].repeat(len(frames), 1, 1, 1, 1)
        return sample

    def __getitem__(self, idx: int) -> Sample:
        return self.get_frames(idx, range(len(self.joint_pos[idx])))

    def get_seq_length(self, idx):
        return len(self.joint_pos[idx])

    def get_task_id(self, idx: int) -> int:
        """Index of the task folder of the demo."""
        return self.task_ids[idx]

    def get_all_actions(self):
        actions = []
        for i in range(len(self.demos)):
            T = self.get_seq_length(i)
            actions.append(self.actions[i][:T])
        return torch.cat(actions, dim=0)
