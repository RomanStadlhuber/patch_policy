"""Checkpoints of a run: model_<tag>.pt and the resume snapshot snapshot.pt."""

import hashlib
import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def save_model(model, accelerator, save_path: Path, tag) -> None:
    """Save the whole model as one pickled module to model_<tag>.pt."""
    if not accelerator.is_main_process:
        return
    print("model type", type(model))
    torch.save(accelerator.unwrap_model(model), f"{save_path}/model_{tag}.pt")


def record_loaded_model(load_path, accelerator, save_path: Path) -> None:
    """Write loaded_model.json, which names the loaded model file, instead of a copy of the model."""
    if not accelerator.is_main_process:
        return
    path = Path(load_path).resolve()
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()  # reads in blocks
    record = {"path": str(path), "size": path.stat().st_size, "sha256": sha256}
    (save_path / "loaded_model.json").write_text(json.dumps(record, indent=2) + "\n")


def save_snapshot(
    save_path: Path,
    model,
    optimizer,
    accelerator,
    epoch: int,
    wandb_run_id: str | None,
    metrics_history: list,
    reward_history: list,
    best_eval_metric: float,
    lr_scheduler=None,
) -> None:
    """Save the full training state, so that a stopped run can resume."""
    snapshot = {
        "model": accelerator.unwrap_model(model),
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


def load_snapshot(snapshot_path: Path, model, optimizer, accelerator) -> dict:
    """Restore model and optimizer from a snapshot, and return the snapshot."""
    snapshot = torch.load(snapshot_path, map_location=accelerator.device, weights_only=False)
    # the file holds the full model object: copy its state into the prepared model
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


def resume(snapshot_path: Path, model, optimizer, accelerator) -> dict:
    """The state where training starts: from the snapshot if there is one, else a new run.

    A preempted or stopped run has a snapshot.pt in its run folder.
    """
    state = {
        "start_epoch": 0,
        "metrics_history": [],
        "reward_history": [],
        "best_eval_metric": float("-inf"),
        "lr_scheduler_state": None,
    }
    if not snapshot_path.exists():
        return state
    logger.info(f"Resuming from snapshot: {snapshot_path}")
    snapshot = load_snapshot(snapshot_path, model, optimizer, accelerator)
    state["start_epoch"] = snapshot["epoch"] + 1
    state["metrics_history"] = snapshot["metrics_history"]
    state["reward_history"] = snapshot["reward_history"]
    state["best_eval_metric"] = snapshot.get("best_eval_metric", float("-inf"))
    state["lr_scheduler_state"] = snapshot.get("lr_scheduler_state_dict")
    logger.info(f"Resumed from epoch {snapshot['epoch']}, will start at epoch {state['start_epoch']}")
    return state
