import abc
import hashlib
import json
import os
import utils
import torch
import numpy as np
from pathlib import Path
from torch import default_generator, randperm
from torch.utils.data import Dataset, Subset
from typing import Any
from collections.abc import Callable, Collection, Sequence

from datasets.streams import StreamStore, StreamWriter
from datasets.types import EncoderRef, Sample, StreamFrames


# Taken from python 3.5 docs
def _accumulate(iterable, fn=lambda x, y: x + y):
    "Return running totals"
    # _accumulate([1,2,3,4,5]) --> 1 3 6 10 15
    # _accumulate([1,2,3,4,5], operator.mul) --> 1 2 6 24 120
    it = iter(iterable)
    try:
        total = next(it)
    except StopIteration:
        return
    yield total
    for element in it:
        total = fn(total, element)
        yield total


class TrajectoryDataset(Dataset, abc.ABC):
    """
    A dataset containing trajectories.
    TrajectoryDataset[i] returns a Sample: {"obs": ..., "action": ..., ...}
        every tensor has time on axis 0, with the same length T
    """

    #: True if the goal is constant within an episode. `get_frames` then repeats
    #: one goal for every requested frame, and an embedding cache may store one
    #: row per episode instead of one per frame.
    goal_per_episode: bool = False

    @abc.abstractmethod
    def get_seq_length(self, idx: int) -> int:
        """
        Returns the length of the idx-th trajectory.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: StreamFrames | None = None,
        skip: Collection[str] = (),
    ) -> Sample:
        """
        Returns the frames from the idx-th trajectory at the specified frames.
        Used to speed up slicing.

        Every stream reads `frames`, except the streams named in
        `stream_frames`, which read their own list instead (see frames_for).
        Streams named in `skip` are left out and not loaded: the caller
        already has them (for example from an embedding cache).
        """
        raise NotImplementedError

    def get_task_id(self, idx: int) -> int:
        """
        Returns the task of the idx-th trajectory. Datasets with one task keep 0.
        """
        return 0


def frames_for(name: str, frames: Sequence[int], stream_frames: StreamFrames | None) -> Sequence[int]:
    """The frames stream `name` reads: its own list if it has one, else `frames`."""
    if stream_frames is None:
        return frames
    return stream_frames.get(name, frames)


class TrajectorySubset(TrajectoryDataset, Subset):
    """
    Subset of a trajectory dataset at specified indices.

    Args:
        dataset (TrajectoryDataset): The whole Dataset
        indices (sequence): Indices in the whole set selected for subset
    """

    def __init__(self, dataset: TrajectoryDataset, indices: Sequence[int]):
        Subset.__init__(self, dataset, indices)

    def get_seq_length(self, idx: int) -> int:
        return self.dataset.get_seq_length(self.indices[idx])

    def get_task_id(self, idx: int) -> int:
        return self.dataset.get_task_id(self.indices[idx])

    def get_all_actions(self) -> torch.Tensor:
        return self.dataset.get_all_actions()

    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: StreamFrames | None = None,
        skip: Collection[str] = (),
    ) -> Sample:
        return self.dataset.get_frames(self.indices[idx], frames, stream_frames, skip)


class TrajectorySlicerDataset(Dataset):
    """
    Slice a trajectory dataset into (overlapping) windows of `window` observations
    paired with an action chunk.

    dataset: a trajectory dataset that satisfies:
        dataset.get_seq_length(i) returns the length of sequence i
        dataset.get_frames(i, frames, stream_frames, skip) -> Sample, each stream
            sliced to frames, or to its own list in stream_frames; streams
            named in skip are left out
        observations: Tensor[T, ...]
        actions: Tensor[T, ...]
    window: int
        number of observation timesteps in each slice
    action_window: int
        number of action timesteps to predict
    vqbet_get_future_action_chunk: bool = True
        if True, return only the action chunk following the observation window;
        otherwise return actions spanning the whole window plus the chunk
    transform: function (values) -> values
    pad_seq_length: bool = True
        pad actions at the end to ensure a fixed length instead of dropping short slices
    chunked_actions: bool = False
        the dataset stores one finished action chunk per frame, (T, H, A). The action
        of a slice is then the chunk of the window's last frame, returned as is: no
        slicing and no padding. A "target" stream is also that of the window's last
        frame only. The other streams do not change.

    Goal conditioning is not handled here: any goal tensor the dataset returns
    is carried through unchanged. The argument only_sample_tail is recorded on
    the instance but does not affect slicing.
    """

    def __init__(
        self,
        dataset: TrajectoryDataset,
        window: int,
        action_window: int,
        vqbet_get_future_action_chunk: bool = True,
        only_sample_tail: bool = False,
        transform: Callable | None = None,
        pad_seq_length: bool = True,  # pad actions at end to ensure fixed length
        chunked_actions: bool = False,
    ):
        self.dataset = dataset
        self.window = window
        self.action_window = action_window
        self.vqbet_get_future_action_chunk = vqbet_get_future_action_chunk
        self.only_sample_tail = only_sample_tail
        self.transform = transform
        self.slices = []
        # finished chunks have their own end padding, so no slice is dropped
        self.pad_seq_length = pad_seq_length or chunked_actions
        self.chunked_actions = chunked_actions

        min_seq_length = np.inf
        min_window_required = window + action_window - 1
        for i in range(len(self.dataset)):  # type: ignore
            T = self.dataset.get_seq_length(i)  # avoid reading actual seq (slow)
            min_seq_length = min(T, min_seq_length)

            self.slices += [
                (i, 0, end + 1) for end in range(window - 1)
            ]  # slice indices follow convention [start, end)

            if self.pad_seq_length:
                if T - self.window >= 0:
                    self.slices += [(i, start, start + self.window) for start in range(T - self.window + 1)]
            else:
                if T - min_window_required < 0:
                    print(f"Ignored short sequence #{i}: len={T}, window={min_window_required}")
                else:
                    self.slices += [(i, start, start + self.window) for start in range(T - min_window_required + 1)]

        if (not self.pad_seq_length) and (min_seq_length < min_window_required):
            print(f"Ignored short sequences. To include all, set window <= {min_seq_length}.")

    def get_seq_length(self, idx: int) -> int:
        return self.window

    def __len__(self):
        return len(self.slices)

    def window_frames(self, idx: int) -> tuple[int, np.ndarray]:
        """Episode of slice `idx`, and the `window` frames of its observations.

        The first slices of an episode are shorter than the window: their first
        frame is repeated, the same as in `get_sample`.
        """
        idx_episode, idx_start, idx_end = self.slices[idx]
        frames = np.arange(idx_end - self.window, idx_end)
        return idx_episode, np.maximum(frames, idx_start)

    def __getitem__(self, idx: int) -> Sample:
        return self.get_sample(idx)

    def get_sample(self, idx: int, skip: Collection[str] = ()) -> Sample:
        """Slice `idx`, without the streams named in `skip` (not "action")."""
        idx_episode, idx_start, idx_end = self.slices[idx]
        # fetch only the frames this slice needs instead of the whole episode:
        # dataset[idx_episode] reprocesses every frame of the episode, while
        # get_frames does work proportional to what's requested
        T = self.dataset.get_seq_length(idx_episode)
        # every stream but "action" reads the observation window, which ends at
        # `idx_end`; "action" also spans the chunk after it (-1 due to overlap
        # for 1 step between obs and act). Both start at `idx_start`, so frame k
        # is the same timestep in every stream.
        if self.chunked_actions:
            action_frames = [idx_end - 1]  # this row holds the whole chunk
        else:
            action_end = min(idx_end - 1 + self.action_window, T)
            action_frames = range(idx_start, action_end)
        stream_frames = {"action": action_frames}
        if self.chunked_actions:
            stream_frames["target"] = action_frames  # of the current frame only
        sample = self.dataset.get_frames(
            idx_episode,
            range(idx_start, idx_end),
            stream_frames=stream_frames,
            skip=skip,
        )
        act = sample["action"]

        values: Sample = {}
        # the first slices of an episode are shorter than the window: repeat
        # their first frame to fill it
        if idx_end - idx_start < self.window:
            if not self.chunked_actions:
                act = utils.inference.repeat_start_to_length(act, self.window + self.action_window - 1, dim=0)
            for name, value in sample.items():
                if name in ("action", "target"):
                    continue
                values[name] = utils.inference.repeat_start_to_length(value, self.window, dim=0)
        else:
            for name, value in sample.items():
                if name in ("action", "target"):
                    continue
                values[name] = value
        if "target" in sample:
            values["target"] = sample["target"][0]

        if self.chunked_actions:
            act = act[0]
            expected_len = act.shape[0]
        elif self.vqbet_get_future_action_chunk:
            expected_len = self.action_window
            act = act[self.window - 1 :]
        else:
            expected_len = self.window + self.action_window - 1

        if act.shape[0] < expected_len:
            if self.pad_seq_length:
                act = utils.inference.repeat_end_to_length(act, expected_len, dim=0)
            else:
                raise ValueError(
                    f"Action chunk too short: {act.shape[0]} < {expected_len}, " f"but pad_seq_length is False"
                )
        values["action"] = act

        # optionally apply transform
        if self.transform is not None:
            values = self.transform(values)
        return values


class TrajectoryEmbeddingDataset(TrajectoryDataset):
    def __init__(
        self,
        model,
        dataset: TrajectoryDataset,
        device="cpu",
        embed_goal=False,
        dtype=None,
    ):
        self.data = utils.inference.embed_trajectory_dataset(
            model,
            dataset,
            obs_only=False,
            device=device,
            embed_goal=embed_goal,
            dtype=dtype,
        )
        assert len(self.data) == len(dataset)
        # one Sample per episode, kept unpadded: padding to the longest episode
        # doubles the RAM and every read takes a whole episode anyway
        self.seq_lengths = [len(x["obs"]) for x in self.data]
        self.task_ids = [dataset.get_task_id(i) for i in range(len(dataset))]

    def get_seq_length(self, idx: int) -> int:
        return self.seq_lengths[idx]

    def get_task_id(self, idx: int) -> int:
        return self.task_ids[idx]

    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: StreamFrames | None = None,
        skip: Collection[str] = (),
    ) -> Sample:
        return {
            name: value[frames_for(name, frames, stream_frames)]
            for name, value in self.data[idx].items()
            if name not in skip
        }

    def __getitem__(self, idx: int) -> Sample:
        # the stored tensors, not get_frames(range(...)): a range index copies the episode
        return dict(self.data[idx])

    def __len__(self) -> int:
        return len(self.seq_lengths)


class FileEmbeddingDataset(TrajectoryDataset):
    """Precomputed embeddings kept in a cache directory instead of in RAM.

    TrajectoryEmbeddingDataset holds every episode's features resident, which
    is ~30 GiB for Cube at fp32 and does not fit a 31 GB host. This writes each
    stream to its own file once and reads back only the rows a sample needs, so
    host RAM bounds the batch rather than the dataset, and later runs reuse the
    files instead of re-running the encoder.

    Only embeddings of images are cached: `obs`, and `goal` when it is an image
    (`embed_goal`). Every other stream, such as the actions, comes from the
    dataset reader at each read, so changing it never makes a cache stale.
    A goal that is constant per episode (`goal_per_episode`) is stored as one
    row per episode.

    Reads go through os.preadv rather than a memmap on purpose. Mapping the file
    grows the process RSS as an epoch walks every row, and that memory is
    charged to us; explicit reads leave the caching to the page cache, which
    the kernel can reclaim under pressure.

    See datasets/streams.py for the on-disk layout. For training,
    datasets/loader.py reads the cached streams directly into fixed buffers.
    """

    def __init__(
        self,
        model: "torch.nn.Module",
        dataset: TrajectoryDataset,
        cache_dir: "os.PathLike",
        cache_key: str,
        dtype: Any = np.float16,
        embed_goal: bool = False,
        encoder: EncoderRef | None = None,
        dataset_name: str = "",
    ):
        self.dtype = np.dtype(dtype)
        self.root = Path(cache_dir) / cache_key
        encoder = encoder or {"hub_repo": "", "name": "", "feature_key": ""}

        if not StreamStore.exists(self.root):
            self.root.mkdir(parents=True, exist_ok=True)
            self._build(model, dataset, embed_goal, encoder, dataset_name)
            print(f"########## Wrote embedding cache to {self.root}")
        else:
            print(f"########## Reusing embedding cache at {self.root}")

        self.store = StreamStore(self.root)
        self.seq_lengths = self.store.seq_lengths
        self.dataset = dataset
        expected = [dataset.get_seq_length(i) for i in range(len(dataset))]
        if self.seq_lengths != expected:
            first = next(
                (i for i, (a, b) in enumerate(zip(self.seq_lengths, expected)) if a != b),
                min(len(self.seq_lengths), len(expected)),
            )
            cached = self.seq_lengths[first] if first < len(self.seq_lengths) else None
            current = expected[first] if first < len(expected) else None
            raise ValueError(
                f"Embedding cache {self.root} does not match the dataset: "
                f"{len(self.seq_lengths)} cached episodes, {len(expected)} in the "
                f"dataset. First difference at episode {first}: cached length "
                f"{cached}, dataset length {current}. Delete this cache folder "
                f"and run again."
            )

    def _build(
        self,
        model: "torch.nn.Module",
        dataset: TrajectoryDataset,
        embed_goal: bool,
        encoder: EncoderRef,
        dataset_name: str,
    ) -> None:
        seq_lengths = [dataset.get_seq_length(i) for i in range(len(dataset))]
        offsets = list(_accumulate([0] + seq_lengths))[:-1]

        accelerator = utils.inference.Accelerator()
        model_device = accelerator.device
        writer = StreamWriter(self.root, encoder, dataset_name)
        writer.disk_stream("obs", "observation", self.dtype.name)
        goal_once = embed_goal and dataset.goal_per_episode
        if embed_goal:
            writer.disk_stream(
                "goal",
                "goal",
                self.dtype.name,
                indexing="episode" if goal_once else "frame",
            )

        with utils.inference.eval_mode(model, no_grad=True):
            for i in utils.inference.tqdm(range(len(dataset)), total=len(dataset)):
                sample = dataset[i]
                obs_enc = model(sample["obs"].to(model_device)).detach()
                writer.append("obs", obs_enc.to("cpu", dtype=torch.float32).numpy())
                if embed_goal:
                    if goal_once:
                        # constant per episode: embed one frame, write one row
                        goal = dataset.get_frames(i, [0], skip=("obs", "action"))["goal"]
                    else:
                        goal = sample["goal"]
                    goal_enc = model(goal.to(model_device)).detach()
                    writer.append("goal", goal_enc.to("cpu", dtype=torch.float32).numpy())
        writer.finalize(seq_lengths, offsets)

    def get_seq_length(self, idx: int) -> int:
        return self.seq_lengths[idx]

    def get_task_id(self, idx: int) -> int:
        return self.dataset.get_task_id(idx)

    def get_frames(
        self,
        idx: int,
        frames: Sequence[int],
        stream_frames: StreamFrames | None = None,
        skip: Collection[str] = (),
    ) -> Sample:
        length = self.seq_lengths[idx]

        def local(stream_list: Sequence[int]) -> np.ndarray:
            rows = np.asarray(stream_list, dtype=np.int64)
            # negative indices address the episode, not the row before it
            return np.where(rows < 0, rows + length, rows)

        cached = {
            name: self.store.read(name, idx, local(frames_for(name, frames, stream_frames)))
            for name in self.store.specs
            if name not in skip
        }
        # the reader serves every other stream. It pads its arrays, so it gets
        # the same non-negative frames as the cache rows.
        rest = self.dataset.get_frames(
            idx,
            local(frames).tolist(),
            {name: local(stream_list).tolist() for name, stream_list in (stream_frames or {}).items()},
            skip=set(self.store.specs) | set(skip),
        )
        return {**cached, **rest}

    def __getitem__(self, idx: int) -> Sample:
        return self.get_frames(idx, range(self.seq_lengths[idx]))

    def __len__(self) -> int:
        return len(self.seq_lengths)


def embedding_cache_key(*parts: Any) -> str:
    """Stable directory name for one (encoder, dataset, dtype) combination."""
    blob = json.dumps([str(p) for p in parts], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def random_split_traj(
    dataset: TrajectoryDataset,
    lengths: Sequence[int],
    generator: torch.Generator | None = default_generator,
) -> list[TrajectorySubset]:
    """
    (Modified from torch.utils.data.dataset.random_split)

    Randomly split a trajectory dataset into non-overlapping new datasets of given lengths.
    Optionally fix the generator for reproducible results, e.g.:

    >>> random_split_traj(range(10), [3, 7], generator=torch.Generator().manual_seed(42))

    Args:
        dataset (TrajectoryDataset): TrajectoryDataset to be split
        lengths (sequence): lengths of splits to be produced
        generator (Generator): Generator used for the random permutation.
    """
    # Cannot verify that dataset is Sized
    if sum(lengths) != len(dataset):  # type: ignore[arg-type]
        raise ValueError("Sum of input lengths does not equal the length of the input dataset!")

    indices = randperm(sum(lengths), generator=generator).tolist()
    return [
        TrajectorySubset(dataset, indices[offset - length : offset])
        for offset, length in zip(_accumulate(lengths), lengths)
    ]


def split_traj_datasets(
    dataset,
    train_fraction=0.95,
    random_seed=42,
    demos_per_task: int | None = None,
    val_demos_per_task: int = 5,
    demos_seed: int = 0,
):
    """Split the episodes at random into a training and a validation set.

    With `demos_per_task`, the split goes by task instead of `train_fraction` (see _split_by_task).
    """
    if demos_per_task is not None:
        return _split_by_task(dataset, demos_per_task, val_demos_per_task, demos_seed)
    dataset_length = len(dataset)
    lengths = [
        int(train_fraction * dataset_length),
        dataset_length - int(train_fraction * dataset_length),
    ]
    train_set, val_set = random_split_traj(dataset, lengths, generator=torch.Generator().manual_seed(random_seed))
    return train_set, val_set


def _split_by_task(
    dataset: TrajectoryDataset, demos_per_task: int, val_demos_per_task: int, seed: int
) -> tuple[TrajectorySubset, TrajectorySubset]:
    """Pick `demos_per_task` training episodes of each task.

    The seed alone fixes the order of the episodes of a task. A smaller pick is thus always part
    of a larger pick. The validation set has the next episodes of each task, at most
    `val_demos_per_task`. It is empty if the training set has all episodes.
    """
    if demos_per_task < 1:
        raise ValueError(f"demos_per_task must be at least 1, got {demos_per_task}")
    tasks: dict[int, list[int]] = {}
    for i in range(len(dataset)):
        tasks.setdefault(dataset.get_task_id(i), []).append(i)

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = [], []
    for task, episodes in sorted(tasks.items()):
        if len(episodes) < demos_per_task:
            raise ValueError(f"task {task} has {len(episodes)} demos, fewer than demos_per_task={demos_per_task}")
        shuffled = [episodes[i] for i in randperm(len(episodes), generator=generator).tolist()]
        train_indices += shuffled[:demos_per_task]
        val_indices += shuffled[demos_per_task : demos_per_task + val_demos_per_task]
    return TrajectorySubset(dataset, train_indices), TrajectorySubset(dataset, val_indices)
