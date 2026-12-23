import os
import torch
import einops
import numpy as np
from pathlib import Path
from typing import Optional
from datasets.core import TrajectoryDataset, frames_for
from typing import Collection, Sequence

from datasets.types import Sample, StreamFrames


class PushMultiviewTrajectoryDataset(TrajectoryDataset):
    def __init__(
        self,
        data_directory: os.PathLike,
        onehot_goals=False,
        subset_fraction: Optional[float] = None,
        prefetch: bool = True,
        view_idx: Optional[int] = None,
    ):  
        self.data_directory = Path(data_directory)
        self.states = np.load(self.data_directory / "multimodal_push_observations.npy")
        self.actions = np.load(self.data_directory / "multimodal_push_actions.npy")
        self.masks = np.load(self.data_directory / "multimodal_push_masks.npy")
        self.view_idx = view_idx
        self.subset_fraction = subset_fraction
        if self.subset_fraction:
            assert self.subset_fraction > 0 and self.subset_fraction <= 1
            n = int(len(self.states) * self.subset_fraction)
        else:
            n = len(self.states)
        self.states = self.states[:n]
        self.actions = self.actions[:n]
        self.masks = self.masks[:n]

        self.states = torch.from_numpy(self.states).float()
        self.actions = torch.from_numpy(self.actions).float() / 0.03
        self.masks = torch.from_numpy(self.masks).bool()
        self.prefetch = prefetch
        if self.prefetch:
            self.obses = []
            for i in range(n):
                vid_path = self.data_directory / "obs_multiview" / f"{i:03d}.pth"
                self.obses.append(torch.load(vid_path))
        self.onehot_goals = onehot_goals
        if self.onehot_goals:
            self.goals = torch.load(self.data_directory / "onehot_goals.pth").float()
            self.goals = self.goals[:n]

    def get_seq_length(self, idx):
        return int(self.masks[idx].sum().item())

    def get_all_actions(self):
        result = []
        # mask out invalid actions
        for i in range(len(self.masks)):
            T = int(self.masks[i].sum().item())
            result.append(self.actions[i, :T, :])
        return torch.cat(result, dim=0)

    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: Optional[StreamFrames] = None,
        skip: Collection[str] = (),
    ) -> Sample:
        sample: Sample = {}
        if "obs" not in skip:
            if self.prefetch:
                obs = self.obses[idx][frames]
            else:
                obs = torch.load(self.data_directory / "obs_multiview" / f"{idx:03d}.pth")[
                    frames
                ]
            obs = einops.rearrange(obs, "T V H W C -> T V C H W") / 255.0
            if self.view_idx is not None:
                obs = obs[:, self.view_idx : self.view_idx + 1]
            sample["obs"] = obs
        if "action" not in skip:
            sample["action"] = self.actions[idx, frames_for("action", frames, stream_frames)]
        if "goal" not in skip:
            if self.onehot_goals:
                sample["goal"] = self.goals[idx, frames]
            else:
                # dummy goal, T V P E
                sample["goal"] = torch.ones([len(frames), 1, 1, 1])
        return sample

    def __getitem__(self, idx: int) -> Sample:
        T = self.masks[idx].sum().int().item()
        return self.get_frames(idx, range(T))

    def __len__(self):
        return len(self.states)
