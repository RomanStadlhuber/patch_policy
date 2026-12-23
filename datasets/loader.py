"""Batches from the file cache, read by one thread into a fixed set of buffers.

The reader thread takes an empty buffer, reads the image embeddings of one batch
into it, and puts it into the queue of full buffers. The training loop takes a
full buffer, starts the copy to the GPU, and gives the buffer back. The reader
waits for the end of that copy before it writes into the buffer again. When no
buffer is empty, the reader sleeps. The number of buffers thus limits the RAM.
"""

import atexit
import math
import queue
import threading
from typing import Dict, Iterator, List, NamedTuple, Optional

import torch

from datasets.core import FileEmbeddingDataset, TrajectorySlicerDataset
from datasets.streams import StreamStore
from datasets.types import Sample


class Buffer:
    """Pinned memory for the frame-indexed cache streams of one batch."""

    def __init__(self, store: StreamStore, batch_size: int, window: int) -> None:
        self.streams: Dict[str, torch.Tensor] = {
            name: torch.empty(
                (batch_size, window, *spec.shape),
                dtype=getattr(torch, spec.dtype),
                pin_memory=True,
            )
            for name, spec in store.specs.items()
            if spec.indexing == "frame"
        }
        # marks the end of the last copy to the GPU. blocking: sleep, do not spin
        self.copied = torch.cuda.Event(blocking=True)


class FullBuffer(NamedTuple):
    """One batch in RAM."""

    buffer: Buffer
    size: int  # samples in the buffer, the last batch of an epoch is smaller
    episodes: torch.Tensor  # row of each sample in the episode-indexed streams
    rest: Sample  # streams that are not in the cache, such as the actions


class CacheReader:
    """The buffers and the reader thread, shared by the train and test loader.

    Only one loader can read at a time. The thread runs during one epoch.
    """

    def __init__(
        self,
        store: StreamStore,
        batch_size: int,
        window: int,
        num_buffers: int,
        device: torch.device,
    ) -> None:
        if num_buffers < 2:
            raise ValueError(f"loader_buffers must be at least 2, got {num_buffers}")
        self.store = store
        self.batch_size = batch_size
        self.window = window
        self.device = device
        self.buffers = [Buffer(store, batch_size, window) for _ in range(num_buffers)]
        # one row per episode is small enough to stay on the GPU
        self.episode_streams: Dict[str, torch.Tensor] = {
            name: store.read_all(name).to(device)
            for name, spec in store.specs.items()
            if spec.indexing == "episode"
        }
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        # after an interrupt, the training loop can still hold the iterator
        atexit.register(self.stop)

    def start(self, dataset: TrajectorySlicerDataset, batches: List[List[int]]) -> None:
        """Start to read `batches`, lists of sample indices of `dataset`."""
        if self._thread is not None:
            raise RuntimeError("the buffers are already in use by another iteration")
        self._stop.clear()
        # new queues: all buffers are empty now, also after an unfinished epoch
        self._empty: "queue.SimpleQueue" = queue.SimpleQueue()
        self._full: "queue.SimpleQueue" = queue.SimpleQueue()
        for buffer in self.buffers:
            self._empty.put(buffer)
        self._thread = threading.Thread(
            target=self._run, args=(dataset, batches), name="cache-reader", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """End the thread and wait for it. Does nothing if no thread runs."""
        if self._thread is None:
            return
        self._stop.set()
        self._empty.put(None)  # wake the thread if it waits for a buffer
        self._thread.join()
        self._thread = None

    def next_batch(self) -> Sample:
        """Wait for the next full buffer and return its batch on the GPU."""
        full = self._full.get()
        if isinstance(full, Exception):
            raise full
        batch: Sample = {
            name: stream[: full.size].to(self.device, non_blocking=True)
            for name, stream in full.buffer.streams.items()
        }
        full.buffer.copied.record()
        self._empty.put(full.buffer)

        episodes = full.episodes.to(self.device, non_blocking=True)
        for name, stream in self.episode_streams.items():
            # the same row for each frame of the window
            rows = stream[episodes].unsqueeze(1)
            batch[name] = rows.expand(-1, self.window, *rows.shape[2:])
        return {**batch, **full.rest}

    def _run(self, dataset: TrajectorySlicerDataset, batches: List[List[int]]) -> None:
        try:
            for indices in batches:
                buffer = self._empty.get()
                if self._stop.is_set():
                    return
                buffer.copied.synchronize()
                self._full.put(self._fill(buffer, dataset, indices))
        except Exception as error:
            self._full.put(error)  # next_batch raises it in the training loop

    def _fill(
        self, buffer: Buffer, dataset: TrajectorySlicerDataset, indices: List[int]
    ) -> FullBuffer:
        # the split keeps its own episode numbers, the cache has those of the dataset
        split = dataset.dataset
        episodes = []
        rest = []
        for i, index in enumerate(indices):
            split_episode, frames = dataset.window_frames(index)
            episode = split.indices[split_episode]
            for name, stream in buffer.streams.items():
                self.store.read_into(name, episode, frames, stream[i].numpy())
            episodes.append(episode)
            rest.append(dataset.get_sample(index, skip=self.store.specs))
        return FullBuffer(
            buffer,
            len(indices),
            torch.tensor(episodes).pin_memory(),
            {
                name: torch.stack([sample[name] for sample in rest]).pin_memory()
                for name in rest[0]
            },
        )


class CacheLoader:
    """Iterate over the batches of one split. Replaces the PyTorch DataLoader.

    dataset: windows over a split (TrajectorySubset) of a FileEmbeddingDataset
    shuffle: new order for each epoch, fixed by `seed` and the epoch number
    first_epoch: number of the first epoch, not 0 for a resumed run
    """

    def __init__(
        self,
        dataset: TrajectorySlicerDataset,
        reader: CacheReader,
        shuffle: bool = False,
        seed: int = 0,
        first_epoch: int = 0,
    ) -> None:
        assert isinstance(dataset.dataset.dataset, FileEmbeddingDataset)
        assert dataset.window == reader.window
        self.dataset = dataset
        self.reader = reader
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = first_epoch

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.reader.batch_size)

    def __iter__(self) -> Iterator[Sample]:
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(len(self.dataset), generator=generator)
        else:
            order = torch.arange(len(self.dataset))
        self.epoch += 1
        batches = [batch.tolist() for batch in order.split(self.reader.batch_size)]
        self.reader.start(self.dataset, batches)
        try:
            for _ in batches:
                yield self.reader.next_batch()
        finally:
            self.reader.stop()
