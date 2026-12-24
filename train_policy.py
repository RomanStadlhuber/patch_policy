import contextlib
import einops
import os
import random
import time
import warnings
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import torch
import tqdm
from diffusers.optimization import get_scheduler
from omegaconf import OmegaConf

import wandb
from utils.video import VideoRecorder
from utils.metrics_logger import MetricsLogger
from datasets.core import (
    FileEmbeddingDataset,
    TrajectoryEmbeddingDataset,
    TrajectorySlicerDataset,
    embedding_cache_key,
    split_traj_datasets,
)
from datasets.loader import CacheLoader, CacheReader
from utils.normalizer import LinearNormalizer
from utils.ram_limit import limit_ram
from datetime import timedelta
from accelerate import Accelerator
import logging
from accelerate import InitProcessGroupKwargs, DistributedDataParallelKwargs
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
import torch.distributed as dist

from resources_test import format_params, count_parameters
from training.build import is_diffusion
from training.env_rules import best_score, check_eval_config, eval_score
from training.rollout import evaluate, log_rollout, make_goal_fn, wait_for_others

OmegaConf.register_new_resolver("eval", eval, replace=True)

os.environ["WANDB_START_METHOD"] = "thread"
# metrics go to TensorBoard; WANDB_MODE=online turns wandb logging back on
os.environ.setdefault("WANDB_MODE", "disabled")
logger = logging.getLogger(__name__)

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"


def seed_everything(random_seed: int):
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    random.seed(random_seed)


def nvtx_iter(iterable, name, nvtx_range):
    """Yield from `iterable`, marking each wait for the next item as an NVTX range."""
    iterator = iter(iterable)
    while True:
        with nvtx_range(name):
            try:
                item = next(iterator)
            except StopIteration:
                return
        yield item


def save_snapshot(
    save_path,
    model,
    optimizer,
    accelerator,
    epoch,
    wandb_run_id,
    metrics_history,
    reward_history,
    best_eval_metric,
    lr_scheduler=None,
):
    # Snapshot the full training state so a preempted/requeued job can resume.
    model_raw = accelerator.unwrap_model(model)
    snapshot = {
        "model": model_raw,
        "optimizer_state_dict": optimizer.state_dict(),
        "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "epoch": epoch,
        "wandb_run_id": wandb_run_id,
        "metrics_history": metrics_history,
        "reward_history": reward_history,
        "best_eval_metric": best_eval_metric,
    }
    # Atomic write: write to a temp file then rename, so a preemption mid-save
    # never leaves a corrupt snapshot.pt behind.
    tmp_path = save_path / "snapshot.pt.tmp"
    torch.save(snapshot, tmp_path)
    tmp_path.rename(save_path / "snapshot.pt")


def load_snapshot(snapshot_path, model, optimizer, accelerator):
    snapshot = torch.load(snapshot_path, map_location=accelerator.device, weights_only=False)
    # Load the full model object, then copy its state into the prepared model
    saved_model = snapshot["model"]
    model_raw = accelerator.unwrap_model(model)
    # DiffusionPolicy assigns ema_noise_pred_net (an alias of
    # ema.averaged_model) lazily at first rollout, so a snapshot taken after
    # a rollout has state_dict keys a freshly built model lacks. Mirror the
    # lazy init before loading so the key sets match.
    if (
        getattr(saved_model, "ema_noise_pred_net", None) is not None
        and getattr(model_raw, "ema_noise_pred_net", None) is None
    ):
        model_raw.ema_noise_pred_net = model_raw.ema.averaged_model
    model_raw.load_state_dict(saved_model.state_dict())
    # vqvae_is_fit is a plain attribute, not part of state_dict. Without it a
    # resumed VQ-BeT re-fits a new codebook under the trained heads and
    # silently destroys the policy.
    if hasattr(saved_model, "vqvae_is_fit"):
        model_raw.vqvae_is_fit = saved_model.vqvae_is_fit
    optimizer.load_state_dict(snapshot["optimizer_state_dict"])
    return snapshot


def export_fingerprint(data_directory: Path) -> list[str]:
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


@hydra.main(config_path="configs", config_name="train_diffusion", version_base="1.2")
def main(cfg):
    # first of all: memory used before this call does not count for the limit
    if cfg.get("max_ram_gb"):
        limit_ram(cfg.max_ram_gb)

    if HydraConfig.get().mode == RunMode.MULTIRUN:
        logger.info(" Multirun setup begin...")
        logger.info(f"SLURM_JOB_NODELIST={os.environ['SLURM_JOB_NODELIST']}")
        logger.info(f"DEBUGVAR={os.environ['DEBUGVAR']}")
        # ==== init ddp process group ====
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
        os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
        try:
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                timeout=timedelta(hours=2),  # Extended timeout for eval variance
            )
            logger.info("Multirun setup completed.")
        except Exception as e:
            logger.error(f"DDP setup failed: {e}")
            raise
        torch.distributed.barrier()
    process_group_kwargs = InitProcessGroupKwargs(
        timeout=timedelta(hours=2),  # Extended timeout for eval variance
    )
    dist_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(log_with="wandb", kwargs_handlers=[process_group_kwargs, dist_kwargs])
    logger.info(f"Mixed precision: {accelerator.mixed_precision}")
    logger.info(f"rank: {accelerator.local_process_index}")
    device = accelerator.device
    logger.info(f"device: {device}")
    assert cfg.batch_size % accelerator.num_processes == 0, (
        "Batch size must be divisible by the number of processes. "
        f"Batch_size: {cfg.batch_size} num_processes: {accelerator.num_processes}."
    )

    check_eval_config(cfg)

    OmegaConf.set_struct(cfg, False)
    cfg.effective_batch_size = cfg.batch_size
    cfg.gpu_batch_size = cfg.batch_size // accelerator.num_processes
    OmegaConf.set_struct(cfg, True)

    accelerator.wait_for_everyone()

    print(OmegaConf.to_yaml(cfg))
    seed_everything(cfg.seed)

    use_diffusion = is_diffusion(cfg)

    save_path = Path(os.getcwd())
    model_name = os.getcwd().split("outputs/")[-1]
    slurm_job_id = os.environ.get("SLURM_JOB_ID")  # logged to wandb below
    logger.info(f"Run folder (save_path)={save_path}")

    # Peek at the snapshot for the wandb run id before initializing wandb, so a
    # resumed job continues logging to the same run instead of starting a new one.
    snapshot_path = save_path / "snapshot.pt"
    wandb_run_id = None
    if snapshot_path.exists():
        peek = torch.load(snapshot_path, map_location="cpu", weights_only=False)
        wandb_run_id = peek.get("wandb_run_id")
        del peek

    # Hydra changes working directory to the run directory, so just use current directory
    if accelerator.is_main_process:
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["slurm_job_id"] = slurm_job_id
        wandb_kwargs = dict(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            config=wandb_config,
            name=model_name,  # Use current directory name
        )
        if wandb_run_id is not None:
            wandb_kwargs["id"] = wandb_run_id
            wandb_kwargs["resume"] = "must"
        run = wandb.init(**wandb_kwargs)
        wandb_run_id = run.id

    print("Saving to {}".format(os.getcwd()))
    video = VideoRecorder(dir_name=save_path)

    # init datasets
    dataset = hydra.utils.instantiate(cfg.dataset)
    encoder = hydra.utils.instantiate(cfg.encoder)
    # encoder = encoder.to(cfg.device).eval()
    encoder = accelerator.prepare(encoder)

    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()

    # save_model() writes the whole model as one pickled module, so a
    # checkpoint replaces model outright and has to be loaded before the
    # setup, or else the normalizer and the optimizer bind to the model object we then discard.
    if cfg.load_path:
        ckpt = Path(cfg.load_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"load_path must be a model_<tag>.pt file written by save_model(), " f"got: {ckpt}")
        print(f"Loading model from {ckpt} ...")
        # the file holds a whole nn.Module, not tensors
        model = torch.load(ckpt, map_location=cfg.device, weights_only=False).to(cfg.device)
    else:
        model = hydra.utils.instantiate(cfg.model).to(cfg.device)

    if use_diffusion:
        if getattr(model, "normalizer", None) is not None:
            print("Using the action normalizer stored in the checkpoint")
        else:
            actions = dataset.get_all_actions()
            action_normalizer = LinearNormalizer()
            # optional fit settings, e.g. per (chunk position, dim) limits
            normalizer_kwargs = OmegaConf.to_container(
                cfg.get("action_normalizer", None) or OmegaConf.create({}), resolve=True
            )
            action_normalizer.fit(actions, **normalizer_kwargs)
            model.set_normalizer(action_normalizer)

    optimizer = model.configure_optimizers(
        weight_decay=cfg.optim.weight_decay,
        learning_rate=cfg.optim.lr,
        betas=cfg.optim.betas,
    )

    model, optimizer = accelerator.prepare(model, optimizer)

    # --- Snapshot resume logic (preemptable support) ---
    # If a snapshot exists (job was preempted and requeued), restore model,
    # optimizer, epoch counter, and bookkeeping so training continues seamlessly.
    start_epoch = 0
    resume_metrics_history = None
    resume_reward_history = None
    resume_best_eval_metric = None
    resume_lr_scheduler_state = None
    if snapshot_path.exists():
        logger.info(f"Resuming from snapshot: {snapshot_path}")
        snapshot = load_snapshot(snapshot_path, model, optimizer, accelerator)
        start_epoch = snapshot["epoch"] + 1
        resume_metrics_history = snapshot["metrics_history"]
        resume_reward_history = snapshot["reward_history"]
        resume_best_eval_metric = snapshot.get("best_eval_metric", float("-inf"))
        resume_lr_scheduler_state = snapshot.get("lr_scheduler_state_dict")
        logger.info(f"Resumed from epoch {snapshot['epoch']}, will start at epoch {start_epoch}")

    # No need to create directory or wait - Hydra already set up the working directory
    accelerator.wait_for_everyone()

    ##############################################
    print("\n" + "=" * 60)
    print("MODEL PARAMETER COUNTS")
    print("=" * 60)

    # Encoder parameters
    enc_total, enc_trainable = count_parameters(encoder)
    print("\nEncoder:")
    print(f"  Total parameters:     {format_params(enc_total):>10} ({enc_total:,})")
    print(f"  Trainable parameters: {format_params(enc_trainable):>10} ({enc_trainable:,})")

    # Policy model parameters
    model_total, model_trainable = count_parameters(model)
    print("\nPolicy Model:")
    print(f"  Total parameters:     {format_params(model_total):>10} ({model_total:,})")
    print(f"  Trainable parameters: {format_params(model_trainable):>10} ({model_trainable:,})")

    # Combined
    combined_total = enc_total + model_total
    combined_trainable = enc_trainable + model_trainable
    print("\nCombined (Encoder + Policy):")
    print(f"  Total parameters:     {format_params(combined_total):>10} ({combined_total:,})")
    print(f"  Trainable parameters: {format_params(combined_trainable):>10} ({combined_trainable:,})")

    ##############################################

    # dataset/video already built above (before get_all_actions()); reuse them here
    # the goal is an image, so the encoder embeds it like the camera images
    use_image_goal = cfg.data.get("use_image_goal", False)

    precompute_embeddings = cfg.get("precompute_embeddings", True)
    # the cached embeddings live in host RAM, not VRAM, and dominate it: fp16
    # halves that at no cost to a frozen encoder's conditioning features
    embedding_fp16 = cfg.get("embedding_fp16", False)
    embedding_dtype = torch.float16 if embedding_fp16 else None
    # "file" keeps the image embeddings in a cache folder instead, so host RAM
    # stops being the ceiling on dataset size and the encoder pass is reused
    # across runs. Actions are not cached: the dataset reader serves them.
    use_file_cache = precompute_embeddings and cfg.get("embedding_cache", "ram") in (
        "file",
        "memmap",  # what the option was called before the streams landed
    )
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
    precompute_start = time.perf_counter()
    if use_file_cache:
        cache_dir = cfg.get("embedding_cache_dir", None) or (Path(cfg.env_vars.dataset_root) / "embedding_cache")
        np_dtype = np.float16 if embedding_fp16 else np.float32
        cache_key_parts = [
            OmegaConf.to_yaml(cfg.encoder, resolve=True),
            cfg.dataset.data_directory,
            cfg.dataset.get("subset_fraction", None),
            np_dtype().dtype.name,
            use_image_goal,
        ]
        cache_key_parts += export_fingerprint(Path(cfg.dataset.data_directory))
        cache_key = embedding_cache_key(*cache_key_parts)
        # recorded in the manifest so a cache directory says what made it
        encoder_ref = {
            "hub_repo": cfg.encoder.get("hub_repo", ""),
            "name": cfg.encoder.get("name", ""),
            "feature_key": cfg.encoder.get("feature_key", ""),
        }
        embedded = FileEmbeddingDataset(
            encoder,
            dataset,
            cache_dir,
            cache_key,
            dtype=np_dtype,
            embed_goal=use_image_goal,
            encoder=encoder_ref,
            dataset_name=Path(cfg.dataset.data_directory).name,
        )
        # split after embedding: random_split_traj only sees len(dataset), which
        # is unchanged, so a given seed picks the same episodes either way
        train_data, test_data = split_traj_datasets(
            embedded,
            train_fraction=cfg.train_fraction,
            random_seed=cfg.seed,
        )
    else:
        train_data, test_data = split_traj_datasets(
            dataset,
            train_fraction=cfg.train_fraction,
            random_seed=cfg.seed,
        )
        if precompute_embeddings:
            train_data = TrajectoryEmbeddingDataset(
                encoder,
                train_data,
                device="cpu",
                embed_goal=use_image_goal,
                dtype=embedding_dtype,
            )
            test_data = TrajectoryEmbeddingDataset(
                encoder,
                test_data,
                device="cpu",
                embed_goal=use_image_goal,
                dtype=embedding_dtype,
            )
    precompute_s = time.perf_counter() - precompute_start
    print(f"Embedding precompute took {precompute_s:.1f} s")
    traj_slicer_kwargs = {
        "window": cfg.data.window_size,
        "action_window": cfg.data.action_window_size,
        "vqbet_get_future_action_chunk": cfg.data.vqbet_get_future_action_chunk,
        "future_conditional": (cfg.data.goal_conditional == "future"),
        "min_future_sep": cfg.data.action_window_size,
        "future_seq_len": cfg.data.future_seq_len,
        "use_image_goal": use_image_goal,
    }

    train_data = TrajectorySlicerDataset(train_data, **traj_slicer_kwargs)
    test_data = TrajectorySlicerDataset(test_data, **traj_slicer_kwargs)
    if use_file_cache:
        # one thread and fixed buffers, no worker processes
        cache_reader = CacheReader(
            embedded.store,
            batch_size=cfg.gpu_batch_size,
            window=cfg.data.window_size,
            num_buffers=loader_buffers,
            device=device,
        )
        train_loader = CacheLoader(train_data, cache_reader, shuffle=True, seed=cfg.seed, first_epoch=start_epoch)
        test_loader = CacheLoader(test_data, cache_reader)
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
        train_loader = torch.utils.data.DataLoader(train_data, shuffle=True, **loader_kwargs)
        test_loader = torch.utils.data.DataLoader(test_data, shuffle=False, **loader_kwargs)
        train_loader = accelerator.prepare(train_loader)
        test_loader = accelerator.prepare(test_loader)
    logger.info(f"dataloader batch size: {cfg.gpu_batch_size}")

    goal_fn = make_goal_fn(cfg, dataset, encoder)

    # train_data/test_data hold the embeddings now, and the image-goal branch
    # above (if any) already read the goal images it needs from dataset, so the
    # prefetched raw episodes can be freed instead of staying resident for the run.
    if precompute_embeddings and getattr(dataset, "prefetch", False):
        dataset.obses = None

    # Restore bookkeeping from snapshot when resuming, else start fresh.
    metrics_history = resume_metrics_history if resume_metrics_history is not None else []
    reward_history = resume_reward_history if resume_reward_history is not None else []

    def save_model(tag, force=False):
        # force=True always saves (init/final); otherwise gated by cfg.save_ckpt.
        if not accelerator.is_main_process:
            return
        if not (force or cfg.save_ckpt):
            return
        print("model type", type(model))
        if hasattr(model, "module"):
            model_raw = accelerator.unwrap_model(model)
            torch.save(model_raw, "{}/model_{}.pt".format(save_path, tag))
        else:
            torch.save(model, "{}/model_{}.pt".format(save_path, tag))

    # Only save the init checkpoint on a fresh run, not when resuming.
    if start_epoch == 0:
        save_model("init", force=True)

    # Track the best env-specific eval metric seen so far; only save a ckpt
    # when an eval beats all previous ones (see final_eval_on_env below).
    # Restore it from the snapshot when resuming so the "best so far" gate
    # stays consistent across preemption.
    best_eval_metric = resume_best_eval_metric if resume_best_eval_metric is not None else float("-inf")

    # x-axis of every logged series: optimizer steps done so far. One step per
    # batch, so a resumed run at start_epoch continues on the same step values.
    steps_per_epoch = len(train_loader)

    # Optional LR schedule, e.g. warmup then one half-cosine to 0 at the last step.
    # Set in epochs, stepped per optimizer step. Not passed to accelerator.prepare:
    # steps_per_epoch already counts this process's batches, and the prepared
    # scheduler would step once per process.
    lr_scheduler = None
    lr_scheduler_cfg = cfg.get("lr_scheduler", None)
    if lr_scheduler_cfg is not None:
        lr_scheduler = get_scheduler(
            lr_scheduler_cfg.name,
            optimizer,
            num_warmup_steps=lr_scheduler_cfg.get("warmup_epochs", 0) * steps_per_epoch,
            num_training_steps=cfg.epochs * steps_per_epoch,
        )
        if resume_lr_scheduler_state is not None:
            lr_scheduler.load_state_dict(resume_lr_scheduler_state)
            # load_state_dict leaves the optimizer at the LR of step 0 (0 during warmup)
            for group, lr in zip(optimizer.param_groups, lr_scheduler.get_last_lr()):
                group["lr"] = lr
        elif start_epoch > 0:
            # snapshot from a run without a schedule: replay the steps already done
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # step before optimizer.step
                for _ in range(start_epoch * steps_per_epoch):
                    lr_scheduler.step()

    metrics_logger = MetricsLogger(
        save_path / "tensorboard",
        accelerator.is_main_process,
        purge_step=start_epoch * steps_per_epoch if start_epoch > 0 else None,
    )
    if start_epoch == 0:
        metrics_logger.log_config(cfg)
        metrics_logger.log_scalars({"time/precompute_s": precompute_s}, step=0)
    # peak of the setup phase (embedding precompute), resets the counters
    metrics_logger.log_peak_vram(step=start_epoch * steps_per_epoch)

    # per-step data/GPU timers sync the GPU twice per step, which slows training
    log_step_times = cfg.get("log_step_times", False)
    # nsys capture: NVTX ranges name the step phases, and the training part of
    # this run's second epoch is recorded, when the page cache already holds the
    # embedding file. Launch under nsys with --capture-range=cudaProfilerApi.
    nvtx_profile = cfg.get("nvtx_profile", False)
    nvtx_range = torch.cuda.nvtx.range if nvtx_profile else contextlib.nullcontext

    for epoch in tqdm.trange(start_epoch, cfg.epochs):
        epoch_start_step = epoch * steps_per_epoch
        accelerator.wait_for_everyone()
        model.eval()
        if (epoch + 1) % cfg.eval_on_env_freq == 0:
            rollout_start = time.perf_counter()
            results = evaluate(
                cfg,
                accelerator,
                model,
                encoder,
                goal_fn,
                video,
                epoch,
                cfg.num_env_evals,
                cfg.get("rollout_inference_steps", 100),
            )
            metrics_logger.log_scalars(
                {"time/rollout_s": time.perf_counter() - rollout_start},
                step=epoch_start_step,
                epoch=epoch,
            )
            avg_reward, metrics = log_rollout(
                cfg,
                results,
                save_path / f"completion_idx_{epoch}.json",
                metrics_logger,
                epoch_start_step,
                epoch,
                metrics_history,
                reward_history,
            )

            # Save the ckpt only when this eval beats all previous evals on the
            # env-specific metric used to judge performance.
            current_eval_metric = eval_score(cfg.env.gym.id, metrics, avg_reward)
            if current_eval_metric > best_eval_metric:
                print(
                    f"Eval metric {current_eval_metric} > prev best {best_eval_metric}, "
                    f"saving ckpt to {save_path}/model_{epoch}.pt"
                )
                best_eval_metric = current_eval_metric
                save_model(epoch)
            else:
                print(f"Eval metric {current_eval_metric} <= prev best {best_eval_metric}, " f"NOT saving ckpt")

            wait_for_others(accelerator, "eval_on_env")

        if epoch % cfg.eval_freq == 0:
            eval_start = time.perf_counter()
            total_loss = 0
            action_diff = 0
            action_diff_tot = 0
            action_diff_mean_res1 = 0
            action_diff_mean_res2 = 0
            action_diff_max = 0
            eval_sums = defaultdict(float)
            with torch.no_grad():
                for data in test_loader:
                    obs = data["obs"].to(cfg.device, non_blocking=True)
                    act = data["action"].to(cfg.device, non_blocking=True)
                    goal = data["goal"].to(cfg.device, non_blocking=True)
                    if not precompute_embeddings:
                        obs = encoder(obs)  # N T V P E
                        if use_image_goal:
                            goal = encoder(goal)  # N T V P E
                    obs, goal = obs.float(), goal.float()
                    assert obs.ndim == 5, "expect N T V P E for obs"
                    assert goal.ndim == 5, "expect N T V P E for goals"
                    obs = einops.rearrange(obs, "N T V P E -> N T (V P) E")  # keep the patch dim
                    goal = einops.rearrange(goal, "N T V P E -> N T (V P) E")
                    predicted_act, loss, loss_dict = model(obs, goal, act)
                    total_loss += loss.item()
                    for x, y in loss_dict.items():
                        eval_sums[x] += y
                    if not use_diffusion:
                        action_diff += loss_dict["action_diff"]
                        action_diff_tot += loss_dict["action_diff_tot"]
                        action_diff_mean_res1 += loss_dict["action_diff_mean_res1"]
                        action_diff_mean_res2 += loss_dict["action_diff_mean_res2"]
                        action_diff_max += loss_dict["action_diff_max"]
            print(f"Test loss: {total_loss / len(test_loader)}")
            eval_scalars = {"eval/{}".format(x): y / len(test_loader) for x, y in eval_sums.items()}
            if not use_diffusion:
                eval_scalars.update(
                    {
                        "eval/epoch_wise_action_diff": action_diff,
                        "eval/epoch_wise_action_diff_tot": action_diff_tot,
                        "eval/epoch_wise_action_diff_mean_res1": action_diff_mean_res1,
                        "eval/epoch_wise_action_diff_mean_res2": action_diff_mean_res2,
                        "eval/epoch_wise_action_diff_max": action_diff_max,
                    }
                )
            eval_scalars["time/eval_s"] = time.perf_counter() - eval_start
            metrics_logger.log_scalars(eval_scalars, step=epoch_start_step, epoch=epoch)

        accelerator.wait_for_everyone()
        model.train()
        train_loss = 0
        train_sums = defaultdict(float)
        step_times = {}
        time_sums = defaultdict(float)
        train_start = time.perf_counter()
        if log_step_times:
            data_start = time.perf_counter()
        profile_epoch = nvtx_profile and epoch == start_epoch + 1
        if profile_epoch:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
        batches = nvtx_iter(train_loader, "data_wait", nvtx_range) if nvtx_profile else train_loader
        for i, data in enumerate(tqdm.tqdm(batches, total=len(train_loader))):
            optimizer.zero_grad()
            with nvtx_range("h2d_copy"):
                obs = data["obs"].to(cfg.device, non_blocking=True)
                act = data["action"].to(cfg.device, non_blocking=True)
                goal = data["goal"].to(cfg.device, non_blocking=True)
            if log_step_times:
                torch.cuda.synchronize()
                step_start = time.perf_counter()
                # data_s: loader (slice, collate, pin) plus the copy to the GPU
                step_times = {"time/data_s": step_start - data_start}
            if not precompute_embeddings:
                obs = encoder(obs)  # N T V P E
                if use_image_goal:
                    goal = encoder(goal)  # N T V P E
            with nvtx_range("forward"):
                # fp16 cache: upcast on the GPU, so the copy above moves half the bytes
                obs, goal = obs.float(), goal.float()
                obs = einops.rearrange(obs, "N T V P E -> N T (V P) E")
                goal = einops.rearrange(goal, "N T V P E -> N T (V P) E")
                predicted_act, loss, loss_dict = model(obs, goal, act)
            with nvtx_range("loss_item"):
                train_loss += loss.item()
            with nvtx_range("backward"):
                accelerator.backward(loss)
            with nvtx_range("optimizer"):
                step_lr = optimizer.param_groups[0]["lr"]  # LR of this update
                optimizer.step()
                if lr_scheduler is not None:
                    lr_scheduler.step()

            if use_diffusion:
                with nvtx_range("ema"):
                    if hasattr(model, "module"):
                        model_raw = accelerator.unwrap_model(model)
                        model_raw.ema_step()
                    else:
                        model.ema_step()
            if log_step_times:
                torch.cuda.synchronize()
                # step_s: forward, backward, optimizer and EMA on the GPU
                step_times["time/step_s"] = time.perf_counter() - step_start

            for x, y in loss_dict.items():
                train_sums[x] += y
            for x, y in step_times.items():
                time_sums[x] += y
            with nvtx_range("log"):
                metrics_logger.log_scalars(
                    {**{"train/{}".format(x): y for x, y in loss_dict.items()}, **step_times, "train/lr": step_lr},
                    step=epoch_start_step + i + 1,
                    epoch=epoch,
                )
            if log_step_times:
                data_start = time.perf_counter()
        if profile_epoch:
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()

        if hasattr(model, "module"):
            if hasattr(accelerator.unwrap_model(model), "finish_epoch"):
                accelerator.unwrap_model(model).finish_epoch()
        else:
            if hasattr(model, "finish_epoch"):
                model.finish_epoch()
        print(f"Train loss: {train_loss / len(train_loader)}")
        epoch_end_step = (epoch + 1) * steps_per_epoch
        metrics_logger.log_scalars(
            {"train/epoch_{}".format(x): y / len(train_loader) for x, y in train_sums.items()},
            step=epoch_end_step,
            epoch=epoch,
        )
        epoch_times = {"time/train_epoch_s": time.perf_counter() - train_start}
        if log_step_times:
            epoch_times["time/epoch_data_s"] = time_sums["time/data_s"]
            epoch_times["time/epoch_step_s"] = time_sums["time/step_s"]
        metrics_logger.log_scalars(epoch_times, step=epoch_end_step, epoch=epoch)
        # covers this epoch's rollouts, test-set eval and training steps
        metrics_logger.log_peak_vram(step=epoch_end_step, epoch=epoch)

        # Save a resume snapshot every epoch (preemptable support). This is
        # independent of the best-eval-gated model_{epoch}.pt above: the
        # snapshot always captures the latest training state so a preempted
        # job can be requeued and continue from the next epoch.
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            snapshot_start = time.perf_counter()
            save_snapshot(
                save_path,
                model,
                optimizer,
                accelerator,
                epoch,
                wandb_run_id,
                metrics_history,
                reward_history,
                best_eval_metric,
                lr_scheduler,
            )
            metrics_logger.log_scalars(
                {"time/snapshot_s": time.perf_counter() - snapshot_start},
                step=epoch_end_step,
                epoch=epoch,
            )

    # the last epoch leaves the model in training mode, with dropout on
    model.eval()
    final_step = cfg.epochs * steps_per_epoch
    final_eval_start = time.perf_counter()
    results = evaluate(
        cfg,
        accelerator,
        model,
        encoder,
        goal_fn,
        video,
        cfg.epochs,
        cfg.num_final_evals,
        cfg.get("final_inference_steps", 100),
    )
    metrics_logger.log_scalars(
        {"time/final_eval_s": time.perf_counter() - final_eval_start},
        step=final_step,
        epoch=cfg.epochs,
    )
    wait_for_others(accelerator, "final eval_on_env")

    print(f"Final eval, always saving ckpt to {save_path}/model_final.pt")
    save_model("final", force=True)
    log_rollout(
        cfg,
        results,
        save_path / "completion_idx_final.json",
        metrics_logger,
        final_step,
        cfg.epochs,
        metrics_history,
        reward_history,
    )
    final_eval_on_env = best_score(cfg.env.gym.id, metrics_history, reward_history)
    metrics_logger.log_scalars(
        {"rollout/best_final_eval": final_eval_on_env},
        step=cfg.epochs * steps_per_epoch,
        epoch=cfg.epochs,
    )
    metrics_logger.close()
    return final_eval_on_env


if __name__ == "__main__":
    main()
