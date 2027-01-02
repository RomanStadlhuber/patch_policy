"""Train a policy and evaluate it in the simulators. A run has these phases:

1. set up the processes and wandb
2. build the dataset, the encoder and the policy, or resume from snapshot.pt
3. embed the images and make the data loaders
4. train. Each epoch: rollouts, test loss, training steps, snapshot
5. evaluate the final policy

A run with load_path and epochs=0 only tests a model: it saves no model file.

The code of the phases is in training/. Everything that depends on the
environment is in training/env_rules.py.
"""

import functools
import logging
import os
import time
from pathlib import Path

import hydra
import tqdm
from omegaconf import OmegaConf

# Sets the multiprocessing start method to "spawn", for the simulators and the
# DataLoader workers. Keep it above the imports of training/ and utils/: zarr,
# which they load, creates a lock when it is imported.
import envs.venv  # noqa: F401
from training.build import (
    build_encoder,
    build_model,
    init_wandb,
    make_accelerator,
    print_parameter_counts,
    rollout_encoder,
    seed_everything,
)
from training.checkpoint import record_loaded_model, resume, save_model, save_snapshot
from training.data import embed_and_split, make_loaders
from training.env_rules import best_score, check_eval_config, eval_score
from training.epoch import make_lr_scheduler, test_epoch, train_epoch
from training.rollout import check_rollout_decoder, evaluate, log_rollout, make_goal_fn, wait_for_others
from utils.metrics_logger import MetricsLogger
from utils.ram_limit import limit_ram
from utils.video import VideoRecorder

OmegaConf.register_new_resolver("eval", eval, replace=True)

os.environ["WANDB_START_METHOD"] = "thread"
# metrics go to TensorBoard; WANDB_MODE=online turns wandb logging back on
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("MUJOCO_GL", "egl")
logger = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="train_diffusion", version_base="1.2")
def main(cfg):
    # first of all: memory used before this call does not count for the limit
    if cfg.get("max_ram_gb"):
        limit_ram(cfg.max_ram_gb)

    accelerator = make_accelerator(cfg)
    check_eval_config(cfg)
    accelerator.wait_for_everyone()
    print(OmegaConf.to_yaml(cfg))
    # the seed fixes every random draw below, so the order of the steps matters
    seed_everything(cfg.seed)

    save_path = Path(os.getcwd())  # the run folder, which hydra made current
    logger.info(f"Run folder (save_path)={save_path}")
    snapshot_path = save_path / "snapshot.pt"
    load_only = bool(cfg.load_path) and cfg.epochs == 0
    # resume() would replace the loaded weights with those of the snapshot
    if load_only and snapshot_path.exists():
        raise RuntimeError(
            f"load_path with epochs=0 tests the loaded model, but the run folder has a snapshot: {snapshot_path}. "
            "Use a new run folder."
        )
    save_models = cfg.save_ckpt and not load_only  # the model_<tag>.pt files
    wandb_run_id = init_wandb(cfg, accelerator, snapshot_path)
    print(f"Saving to {save_path}")
    video = VideoRecorder(dir_name=save_path)

    # ---------------------------------------------------------------- dataset, encoder, policy
    dataset = hydra.utils.instantiate(cfg.dataset)
    encoder = build_encoder(cfg, accelerator)
    model, optimizer = build_model(cfg, dataset, accelerator)
    check_rollout_decoder(cfg, accelerator.unwrap_model(model))
    if load_only:
        record_loaded_model(cfg.load_path, accelerator, save_path)
    state = resume(snapshot_path, model, optimizer, accelerator)
    start_epoch = state["start_epoch"]
    accelerator.wait_for_everyone()
    print_parameter_counts(encoder, model)

    # ---------------------------------------------------------------- data
    train_data, test_data, precompute_s = embed_and_split(cfg, dataset, encoder, accelerator)
    train_loader, test_loader = make_loaders(cfg, train_data, test_data, accelerator, start_epoch)
    goal_fn = make_goal_fn(cfg, dataset, encoder)
    # train_data and test_data hold the embeddings now, and goal_fn has its goals,
    # so free the prefetched raw episodes for the rest of the run
    if cfg.get("precompute_embeddings", True) and getattr(dataset, "prefetch", False):
        dataset.obses = None

    # ---------------------------------------------------------------- training state and logs
    metrics_history = state["metrics_history"]
    reward_history = state["reward_history"]
    best_eval_metric = state["best_eval_metric"]
    if start_epoch == 0 and save_models:
        save_model(model, accelerator, save_path, "init")
    # x-axis of every logged series: optimizer steps done so far. One step per
    # batch, so a resumed run at start_epoch continues on the same step values.
    steps_per_epoch = len(train_loader)
    lr_scheduler = make_lr_scheduler(cfg, optimizer, steps_per_epoch, start_epoch, state["lr_scheduler_state"])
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

    # called with (epoch, num_evals, denoising steps)
    fast_encoder = rollout_encoder(encoder, accelerator)
    rollouts = functools.partial(
        evaluate,
        cfg,
        accelerator,
        model,
        fast_encoder,
        goal_fn,
        video,
        data_step_rate_hz=getattr(dataset, "step_rate_hz", None),
    )

    # ---------------------------------------------------------------- training
    for epoch in tqdm.trange(start_epoch, cfg.epochs):
        step = epoch * steps_per_epoch
        accelerator.wait_for_everyone()
        model.eval()
        if (epoch + 1) % cfg.eval_on_env_freq == 0:
            start = time.perf_counter()
            results = rollouts(epoch, cfg.num_env_evals, cfg.get("rollout_inference_steps", 100))
            metrics_logger.log_scalars({"time/rollout_s": time.perf_counter() - start}, step=step, epoch=epoch)
            completion_file = save_path / f"completion_idx_{epoch}.json"
            avg_reward, metrics = log_rollout(
                cfg, results, completion_file, metrics_logger, step, epoch, metrics_history, reward_history
            )
            # save a checkpoint only when this evaluation beats all previous ones
            score = eval_score(cfg.env.gym.id, metrics, avg_reward)
            if score > best_eval_metric:
                action = f"saving ckpt to {save_path}/model_{epoch}.pt" if save_models else "no model file is saved"
                print(f"Eval metric {score} > prev best {best_eval_metric}, {action}")
                best_eval_metric = score
                if save_models:
                    save_model(model, accelerator, save_path, epoch)
            else:
                print(f"Eval metric {score} <= prev best {best_eval_metric}, NOT saving ckpt")
            wait_for_others(accelerator, "eval_on_env")

        if epoch % cfg.eval_freq == 0:
            test_epoch(cfg, model, encoder, test_loader, metrics_logger, step, epoch)
        train_epoch(
            cfg,
            model,
            encoder,
            optimizer,
            lr_scheduler,
            train_loader,
            accelerator,
            metrics_logger,
            epoch,
            start_epoch,
        )
        end_step = (epoch + 1) * steps_per_epoch
        # covers this epoch's rollouts, test-set eval and training steps
        metrics_logger.log_peak_vram(step=end_step, epoch=epoch)

        # A snapshot every snapshot_freq epochs, and after the last one. Unlike
        # model_{epoch}.pt it holds the full training state, so a preempted or stopped
        # run continues from the epoch after the snapshot.
        accelerator.wait_for_everyone()
        snapshot_due = (epoch + 1) % cfg.get("snapshot_freq", 1) == 0 or epoch + 1 == cfg.epochs
        if snapshot_due and accelerator.is_main_process:
            start = time.perf_counter()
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
            metrics_logger.log_scalars({"time/snapshot_s": time.perf_counter() - start}, step=end_step, epoch=epoch)

    # ---------------------------------------------------------------- final evaluation
    model.eval()  # the last epoch leaves the model in training mode, with dropout on
    step = cfg.epochs * steps_per_epoch
    start = time.perf_counter()
    results = rollouts(cfg.epochs, cfg.num_final_evals, cfg.get("final_inference_steps", 100))
    metrics_logger.log_scalars({"time/final_eval_s": time.perf_counter() - start}, step=step, epoch=cfg.epochs)
    wait_for_others(accelerator, "final eval_on_env")

    if save_models:
        print(f"Final eval, saving ckpt to {save_path}/model_final.pt")
        save_model(model, accelerator, save_path, "final")
    else:
        print("Final eval done, no model file is saved")
    completion_file = save_path / "completion_idx_final.json"
    log_rollout(cfg, results, completion_file, metrics_logger, step, cfg.epochs, metrics_history, reward_history)
    score = best_score(cfg.env.gym.id, metrics_history, reward_history)
    metrics_logger.log_scalars({"rollout/best_final_eval": score}, step=step, epoch=cfg.epochs)
    metrics_logger.close()
    return score


if __name__ == "__main__":
    main()
