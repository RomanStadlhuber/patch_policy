"""Starting point for a new environment's dataset.

Copy this file, implement the three methods, and point a config's
`dataset._target_` at the class. The slicer and the embedding cache work off
this interface alone.
"""

from pathlib import Path
from collections.abc import Collection, Sequence

from torch.utils.data import TensorDataset

from datasets.core import TrajectoryDataset, frames_for  # noqa: F401 (get_frames needs it)
from datasets.types import Sample, StreamFrames


class YourTrajectoryDataset(TensorDataset, TrajectoryDataset):
    def __init__(self, data_directory: str):
        self.data_directory = Path(data_directory)

    def get_seq_length(self, idx: int) -> int:
        """Number of real (unpadded) timesteps in episode `idx`."""
        raise NotImplementedError

    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: StreamFrames | None = None,
        skip: Collection[str] = (),
    ) -> Sample:
        """Return the requested timesteps of episode `idx`.

        Every tensor in the returned Sample has time on axis 0, in the order
        `frames` asks for. A stream named in `stream_frames` reads its own list
        instead: look it up with `frames_for(name, frames, stream_frames)`.
        Leave out the streams named in `skip` and do not load them: the caller
        already has them. Skip the image read when `"obs"` is in `skip`, and
        take lengths from `len(frames)`, not from `obs`.
        Do work proportional to the frames requested, not to the episode: this
        is called once per training sample.

        If the goal is constant within an episode, set the class attribute
        `goal_per_episode = True`. The embedding cache then stores one goal
        row per episode.

        If the dataset has several tasks, override `get_task_id(idx)`. The
        option `demos_per_task` picks the episodes by it.

        `obs` is T V C H W, scaled to 0..1. `action` is T A. `goal` is
        whatever the policy conditions on, or a placeholder. `state` holds
        proprioception if the environment records it.
        """
        raise NotImplementedError
        # return {"obs": obs / 255.0, "action": actions, "goal": goal}

    def __getitem__(self, idx: int) -> Sample:
        return self.get_frames(idx, range(self.get_seq_length(idx)))
