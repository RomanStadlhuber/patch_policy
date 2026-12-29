"""One epoch: the test-set loss and the training steps, plus the LR schedule."""

import contextlib
import time
import warnings
from collections import defaultdict

import einops
import torch
import tqdm
from diffusers.optimization import get_scheduler

from training.build import is_diffusion


def make_lr_scheduler(cfg, optimizer, steps_per_epoch: int, start_epoch: int, resume_state: dict | None):
    """The optional LR schedule, e.g. warmup then one half-cosine to 0 at the last step. Else None."""
    scheduler_cfg = cfg.get("lr_scheduler", None)
    if scheduler_cfg is None:
        return None
    # Set in epochs, stepped per optimizer step. Not passed to accelerator.prepare:
    # steps_per_epoch already counts this process's batches, and the prepared
    # scheduler would step once per process.
    lr_scheduler = get_scheduler(
        scheduler_cfg.name,
        optimizer,
        num_warmup_steps=scheduler_cfg.get("warmup_epochs", 0) * steps_per_epoch,
        num_training_steps=cfg.epochs * steps_per_epoch,
    )
    if resume_state is not None:
        lr_scheduler.load_state_dict(resume_state)
        # load_state_dict leaves the optimizer at the LR of step 0 (0 during warmup)
        for group, lr in zip(optimizer.param_groups, lr_scheduler.get_last_lr()):
            group["lr"] = lr
    elif start_epoch > 0:
        # snapshot from a run without a schedule: replay the steps already done
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # step before optimizer.step
            for _ in range(start_epoch * steps_per_epoch):
                lr_scheduler.step()
    return lr_scheduler


def test_epoch(cfg, model, encoder, test_loader, metrics_logger, step: int, epoch: int) -> None:
    """Log the loss on the test episodes. Does nothing without test episodes."""
    if len(test_loader) == 0:
        return
    start = time.perf_counter()
    total_loss = 0
    sums = defaultdict(float)
    with torch.no_grad():
        for data in test_loader:
            obs, act, goal, target = _to_device(data, cfg.device)
            obs, goal = _fold_views(*_encode_raw_images(cfg, encoder, obs, goal))
            _, loss, loss_dict = model(obs, goal, act, **target)
            total_loss += loss.item()
            for x, y in loss_dict.items():
                sums[x] += y
    print(f"Test loss: {total_loss / len(test_loader)}")
    scalars = {f"eval/{x}": y / len(test_loader) for x, y in sums.items()}
    # VQ-BeT: also the sums over the test set of its action differences
    scalars.update({f"eval/epoch_wise_{x}": y for x, y in sums.items() if x.startswith("action_diff")})
    scalars["time/eval_s"] = time.perf_counter() - start
    metrics_logger.log_scalars(scalars, step=step, epoch=epoch)


def train_epoch(
    cfg,
    model,
    encoder,
    optimizer,
    lr_scheduler,
    train_loader,
    accelerator,
    metrics_logger,
    epoch: int,
    start_epoch: int,
) -> None:
    """Train on all batches once, and log each step."""
    first_step = epoch * len(train_loader)
    accelerator.wait_for_everyone()
    model.train()
    model_raw = accelerator.unwrap_model(model)
    use_diffusion = is_diffusion(cfg)
    # per-step data/GPU timers sync the GPU twice per step, which slows training
    log_step_times = cfg.get("log_step_times", False)
    # nsys capture: NVTX ranges name the step phases, and the training part of
    # this run's second epoch is recorded, when the page cache already holds the
    # embedding file. Launch under nsys with --capture-range=cudaProfilerApi.
    nvtx_profile = cfg.get("nvtx_profile", False)
    nvtx_range = torch.cuda.nvtx.range if nvtx_profile else contextlib.nullcontext

    train_loss = 0
    train_sums = defaultdict(float)
    step_times = {}
    time_sums = defaultdict(float)
    train_start = time.perf_counter()
    if log_step_times:
        data_start = time.perf_counter()
    capture = nvtx_profile and epoch == start_epoch + 1
    if capture:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
    batches = _nvtx_iter(train_loader, "data_wait", nvtx_range) if nvtx_profile else train_loader
    for i, data in enumerate(tqdm.tqdm(batches, total=len(train_loader))):
        optimizer.zero_grad()
        with nvtx_range("h2d_copy"):
            obs, act, goal, target = _to_device(data, cfg.device)
        if log_step_times:
            torch.cuda.synchronize()
            step_start = time.perf_counter()
            # data_s: loader (slice, collate, pin) plus the copy to the GPU
            step_times = {"time/data_s": step_start - data_start}
        obs, goal = _encode_raw_images(cfg, encoder, obs, goal)
        with nvtx_range("forward"):
            obs, goal = _fold_views(obs, goal)
            _, loss, loss_dict = model(obs, goal, act, **target)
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
                model_raw.ema_step()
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
                {**{f"train/{x}": y for x, y in loss_dict.items()}, **step_times, "train/lr": step_lr},
                step=first_step + i + 1,
                epoch=epoch,
            )
        if log_step_times:
            data_start = time.perf_counter()
    if capture:
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()

    if hasattr(model_raw, "finish_epoch"):  # VQ-BeT fits its action codes here
        model_raw.finish_epoch()
    print(f"Train loss: {train_loss / len(train_loader)}")
    end_step = (epoch + 1) * len(train_loader)
    metrics_logger.log_scalars(
        {f"train/epoch_{x}": y / len(train_loader) for x, y in train_sums.items()},
        step=end_step,
        epoch=epoch,
    )
    epoch_times = {"time/train_epoch_s": time.perf_counter() - train_start}
    if log_step_times:
        epoch_times["time/epoch_data_s"] = time_sums["time/data_s"]
        epoch_times["time/epoch_step_s"] = time_sums["time/step_s"]
    metrics_logger.log_scalars(epoch_times, step=end_step, epoch=epoch)


def _to_device(data, device):
    """(obs, action, goal, target). `target` holds the model argument of a target pose, if there is one."""
    obs, action, goal = (data[name].to(device, non_blocking=True) for name in ("obs", "action", "goal"))
    target = {"target": data["target"].to(device, non_blocking=True)} if "target" in data else {}
    return obs, action, goal, target


def _encode_raw_images(cfg, encoder, obs, goal):
    """Without precomputed embeddings the batch holds images: run the encoder."""
    if not cfg.get("precompute_embeddings", True):
        obs = encoder(obs)  # N T V P E
        if cfg.data.get("use_image_goal", False):
            goal = encoder(goal)  # N T V P E
    return obs, goal


def _fold_views(obs, goal):
    # fp16 cache: upcast on the GPU, so the copy to the GPU moved half the bytes
    obs, goal = obs.float(), goal.float()
    obs = einops.rearrange(obs, "N T V P E -> N T (V P) E")  # keep the patch dim
    goal = einops.rearrange(goal, "N T V P E -> N T (V P) E")
    return obs, goal


def _nvtx_iter(iterable, name, nvtx_range):
    """Yield from `iterable`, marking each wait for the next item as an NVTX range."""
    iterator = iter(iterable)
    while True:
        with nvtx_range(name):
            try:
                item = next(iterator)
            except StopIteration:
                return
        yield item
