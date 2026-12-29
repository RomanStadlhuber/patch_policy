"""The training data: embed the images once, split by episode, make the loaders."""

import logging
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from datasets.core import (
    FileEmbeddingDataset,
    TrajectoryEmbeddingDataset,
    TrajectorySlicerDataset,
    embedding_cache_key,
    split_traj_datasets,
)
from datasets.loader import CacheLoader, CacheReader

logger = logging.getLogger(__name__)


def uses_file_cache(cfg) -> bool:
    """True if the image embeddings are kept in a cache folder, not in RAM.

    RAM then no longer limits the dataset size, and later runs reuse the encoder
    pass. Actions are not cached: the dataset reader serves them.
    """
    # "memmap" is what the option was called before the streams landed
    return cfg.get("precompute_embeddings", True) and cfg.get("embedding_cache", "ram") in ("file", "memmap")


def embed_and_split(cfg, dataset, encoder, accelerator):
    """Embed the images (if configured) and split the episodes.

    Returns (train_data, test_data, seconds).
    """
    use_file_cache = uses_file_cache(cfg)
    if use_file_cache and accelerator.num_processes > 1:
        raise NotImplementedError(
            "embedding_cache: file works with one process only, but "
            f"num_processes is {accelerator.num_processes}. Its loader does not "
            "split the batches between processes."
        )
    loader_buffers = cfg.get("loader_buffers", 3)
    if use_file_cache and loader_buffers < 2:
        # fail before the encoder pass, which can take long
        raise ValueError(f"loader_buffers must be at least 2, got {loader_buffers}")

    start = time.perf_counter()
    if use_file_cache:
        # split after embedding: the split only sees len(dataset) and the task ids,
        # which are unchanged, so a given seed picks the same episodes either way
        train_data, test_data = split(cfg, _embed_to_files(cfg, dataset, encoder))
    else:
        train_data, test_data = split(cfg, dataset)
        if cfg.get("precompute_embeddings", True):
            # the embeddings live in host RAM, not VRAM, and dominate it: fp16 halves
            # that at no cost to the conditioning features of a frozen encoder
            embed_kwargs = dict(
                device="cpu",
                embed_goal=cfg.data.get("use_image_goal", False),
                dtype=torch.float16 if cfg.get("embedding_fp16", False) else None,
            )
            train_data = TrajectoryEmbeddingDataset(encoder, train_data, **embed_kwargs)
            test_data = TrajectoryEmbeddingDataset(encoder, test_data, **embed_kwargs)
    seconds = time.perf_counter() - start
    print(f"Embedding precompute took {seconds:.1f} s")
    return train_data, test_data, seconds


def split(cfg, dataset):
    """(train_data, test_data): the episodes of the run. The same config gives the same split."""
    return split_traj_datasets(
        dataset,
        train_fraction=cfg.train_fraction,
        random_seed=cfg.seed,
        demos_per_task=cfg.get("demos_per_task", None),
        val_demos_per_task=cfg.get("val_demos_per_task", 5),
        demos_seed=cfg.get("demos_seed", 0),
    )


def _embed_to_files(cfg, dataset, encoder) -> FileEmbeddingDataset:
    """Open the embedding cache of this encoder and dataset, and build it if it does not exist."""
    cache_dir = cfg.get("embedding_cache_dir", None) or (Path(cfg.env_vars.dataset_root) / "embedding_cache")
    np_dtype = np.float16 if cfg.get("embedding_fp16", False) else np.float32
    use_image_goal = cfg.data.get("use_image_goal", False)
    # a change of these parts, or of their order, gives a new folder and a new encoder pass
    cache_key_parts = [
        OmegaConf.to_yaml(cfg.encoder, resolve=True),
        cfg.dataset.data_directory,
        cfg.dataset.get("subset_fraction", None),
        np_dtype().dtype.name,
        use_image_goal,
    ]
    cache_key_parts += _export_fingerprint(Path(cfg.dataset.data_directory))
    # recorded in the manifest so a cache directory says what made it
    encoder_ref = {
        "hub_repo": cfg.encoder.get("hub_repo", ""),
        "name": cfg.encoder.get("name", ""),
        "feature_key": cfg.encoder.get("feature_key", ""),
    }
    return FileEmbeddingDataset(
        encoder,
        dataset,
        cache_dir,
        embedding_cache_key(*cache_key_parts),
        dtype=np_dtype,
        embed_goal=use_image_goal,
        encoder=encoder_ref,
        dataset_name=Path(cfg.dataset.data_directory).name,
    )


def _export_fingerprint(data_directory: Path) -> list[str]:
    """Key parts that change when an exported dataset is rewritten in place.

    A re-export into the same directory changes the images, so it must not
    reuse an embedding cache. The key also covers `actions.pth`, which the
    cache does not hold, to keep the keys of existing caches. Empty for
    datasets without `export.yaml`, which keeps their existing cache keys.
    """
    export = data_directory / "export.yaml"
    if not export.is_file():
        return []
    actions = data_directory / "actions.pth"
    stat = actions.stat() if actions.is_file() else None
    return [
        export.read_text(),
        f"{stat.st_size}:{stat.st_mtime_ns}" if stat is not None else "",
    ]


def make_loaders(cfg, train_data, test_data, accelerator, start_epoch: int):
    """Cut the episodes into windows and return (train_loader, test_loader)."""
    slicer_kwargs = {
        "window": cfg.data.window_size,
        "action_window": cfg.data.action_window_size,
        # VQ-BeT option: only the action chunk after the window. Diffusion needs False
        "vqbet_get_future_action_chunk": cfg.data.get("vqbet_get_future_action_chunk", False),
        # the dataset gives one finished action chunk per frame
        "chunked_actions": cfg.data.get("chunked_actions", False),
    }
    train_slices = TrajectorySlicerDataset(train_data, **slicer_kwargs)
    test_slices = TrajectorySlicerDataset(test_data, **slicer_kwargs)
    if uses_file_cache(cfg):
        # one thread and fixed buffers, no worker processes
        cache_reader = CacheReader(
            train_data.dataset.store,  # train_data is a split of the FileEmbeddingDataset
            batch_size=cfg.gpu_batch_size,
            window=cfg.data.window_size,
            num_buffers=cfg.get("loader_buffers", 3),
            device=accelerator.device,
        )
        train_loader = CacheLoader(train_slices, cache_reader, shuffle=True, seed=cfg.seed, first_epoch=start_epoch)
        test_loader = CacheLoader(test_slices, cache_reader)
    else:
        num_workers = cfg.get("num_workers", 0)
        loader_kwargs = dict(
            batch_size=cfg.gpu_batch_size,
            pin_memory=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = cfg.get("prefetch_factor", 4)
        train_loader = torch.utils.data.DataLoader(train_slices, shuffle=True, **loader_kwargs)
        test_loader = torch.utils.data.DataLoader(test_slices, shuffle=False, **loader_kwargs)
        train_loader = accelerator.prepare(train_loader)
        test_loader = accelerator.prepare(test_loader)
    logger.info(f"dataloader batch size: {cfg.gpu_batch_size}")
    return train_loader, test_loader
