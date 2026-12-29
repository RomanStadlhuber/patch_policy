"""Rollouts in the simulators. The rules of each environment are in env_rules.py."""

import json
import logging
import pickle
from collections import deque
from pathlib import Path

import einops
import hydra
import numpy as np
import torch

from envs.venv import SubprocVectorEnv
from training.build import is_diffusion
from training.data import split
from training.env_rules import episode_results, rollout_batches, rollout_metrics, score_name
from utils.pose_chunks import chunk_targets
from utils.target_pose import TargetTracker

logger = logging.getLogger(__name__)


def make_goal_fn(cfg, dataset, encoder):
    """Return goal_fn(goal_idx), the goal of a rollout. Image goals: one per task, embedded here."""
    if not cfg.data.get("use_image_goal", False):
        empty_tensor = torch.zeros(1)
        return lambda goal_idx: empty_tensor
    assert len(dataset.goals) == cfg.env.num_tasks, "the dataset needs one goal per task"
    goals = []
    with torch.no_grad():
        for last_obs in dataset.goals:  # 1 V C H W
            embd = encoder(last_obs.to(cfg.device))[0]  # V P E
            assert embd.ndim == 3, "expect V P E here"
            goals.append(einops.rearrange(embd, "V P E -> (V P) E"))  # don't flatten patch dim
    return goals.__getitem__


def make_target_fn(cfg, dataset):
    """Return the target poses of each task, or None without a target pose input.

    The targets are the mean poses of the training demos of the task.
    """
    if not cfg.get("target_pose", False):
        return None
    return dataset.get_task_targets(split(cfg, dataset)[0].indices).__getitem__


def uses_pose_chunks(cfg) -> bool:
    """True if the policy predicts chunks of relative poses (utils/pose_chunks.py)."""
    return cfg.env.gym.get("action_format", "original") == "pose_chunk"


def evaluate(
    cfg,
    accelerator,
    model,
    encoder,
    goal_fn,
    video,
    epoch: int,
    num_evals: int,
    inference_steps,
    data_step_rate_hz: float | None = None,
    target_fn=None,
    target_mode: str = "image",
):
    """Run `num_evals` episodes in the simulators.

    inference_steps: number of denoising steps, or a list of timesteps.
    data_step_rate_hz: control steps per second of the training data. Pose chunks need
        simulators with the same rate.
    target_fn: the target poses of a task (make_target_fn). With it, the rollouts also write
        targets_<epoch>.json into the run folder.
    target_mode: the goal of the policy: image, target (pose) or both.
    Returns (avg_reward, completion_ids, progress, success), the last three with one entry per episode.
    """
    if is_diffusion(cfg):
        # denoising steps for rollouts. Set on the model object in use, so it
        # also applies to checkpoints loaded through load_path. This also gives
        # the sampler the current EMA weights
        accelerator.unwrap_model(model).set_inference_steps(inference_steps)

    def env_fn():
        return hydra.utils.instantiate(cfg.env.gym)

    # The simulators run only during an evaluation. Each process keeps up to
    # 2 GB of RAM, and only the end of the process releases all of it.
    env = SubprocVectorEnv([env_fn for _ in range(cfg.num_envs)])
    try:
        if uses_pose_chunks(cfg):
            env_step_rate_hz = env.get_env_attr("step_rate_hz", 0)[0]
            if env_step_rate_hz != data_step_rate_hz:
                raise ValueError(
                    f"the step rate of the dataset ({data_step_rate_hz} Hz) and of the "
                    f"simulator ({env_step_rate_hz} Hz) must be the same"
                )
        return _run_rollouts(env, cfg, model, encoder, goal_fn, video, epoch, num_evals, target_fn, target_mode)
    finally:
        env.close()


@torch.no_grad()
def _run_rollouts(env, cfg, model, encoder, goal_fn, video, epoch, num_evals, target_fn, target_mode):
    def embed(obs):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)  # N V C H W
        return einops.rearrange(encoder(obs), "N V P E -> N (V P) E")  # from now on V is folded into P

    use_diffusion = is_diffusion(cfg)
    pose_chunks = uses_pose_chunks(cfg)
    total_rewards = 0
    completion_ids, progress, success = [], [], []
    target_records = []  # one per episode, only with a target pose input
    # also for environments that seed each batch again: the others keep this RNG
    env.seed([cfg.seed + i for i in range(cfg.num_envs)])
    batches = rollout_batches(cfg, num_evals)
    for batch_idx, (goal_idx, seeds, video_name) in enumerate(batches):
        video.init(enabled=True)
        if seeds is not None:
            env.seed(seeds)
        first_obs = env.reset(goal_idx=goal_idx)  # N V C H W
        print(f"Eval batch {batch_idx + 1}/{len(batches)}: goal {goal_idx}, {cfg.num_envs} episodes")
        assert first_obs.min() >= 0 and first_obs.max() <= 1, "expect 0-1 range observation"
        obs_stack = deque([embed(first_obs)], maxlen=cfg.eval_window_size)
        goal = torch.as_tensor(goal_fn(goal_idx), dtype=torch.float32, device=cfg.device)  # V P E
        goal = einops.repeat(goal, "... -> N T ...", N=cfg.num_envs, T=cfg.eval_window_size)
        if pose_chunks:
            eef_pose = np.stack(env.get_env_attr("eef_pose"))  # N 7, measured
        tracker = None
        if target_fn is not None:
            tracker = TargetTracker(target_fn(goal_idx), cfg.num_envs, eef_pose, cfg.target_shift)
        if target_mode == "target":
            goal = None  # the policy gets no goal image
        predictions = []  # VQ-BeT: the action chunks of the last steps
        done, total_reward = np.array([False]), 0
        while not done.all():
            obs = torch.stack(tuple(obs_stack)).float().to(cfg.device)
            obs = einops.rearrange(obs, "T N P E -> N T P E")
            target = {}
            if target_mode != "image":
                pose_input = torch.as_tensor(tracker.input(eef_pose), dtype=torch.float32, device=cfg.device)
                target = {"target": pose_input}
            action, _, _ = model(obs, goal, None, **target)
            if use_diffusion:
                # N, n_action_steps, A: the actions for t .. t + n_action_steps - 1
                chunk = action.cpu().detach().numpy()
                if pose_chunks:  # absolute targets, the model returns more steps than we execute
                    chunk = chunk_targets(chunk, eef_pose, cfg.action_window_size, cfg.lookahead)
                env_actions = [chunk[:, t] for t in range(chunk.shape[1])]
            else:  # N, T, C, A: one action per policy call
                env_actions = [_temporal_ensemble(action, predictions, cfg.action_window_size)]
            for env_action in env_actions:
                raw_obs, reward, done, info = env.step(env_action)
                obs_stack.append(embed(raw_obs))
                if video.enabled:
                    video.record(info[0]["image"])
                total_reward += reward.sum()
                if tracker is not None:
                    poses = np.stack([x["eef_pose"] for x in info])
                    tracker.step(env_action[:, 9], poses, done)
                if done.all():
                    break
            if pose_chunks:
                eef_pose = np.stack([x["eef_pose"] for x in info])
        total_rewards += total_reward
        batch_progress, batch_success = episode_results(cfg.env.gym.id, info)
        progress += batch_progress
        success += batch_success
        completion_ids += [info[i]["all_completions_ids"] for i in range(len(info))]
        video.save(f"eval_{epoch}_{video_name}.mp4")
        if tracker is not None:
            episode = {"task": goal_idx, "target_mode": target_mode}
            target_records += [
                {**episode, "seed": None if seeds is None else seeds[i], **record}
                for i, record in enumerate(tracker.records())
            ]
    if target_fn is not None:
        # the run folder is the current folder
        Path(f"targets_{epoch}.json").write_text(json.dumps(target_records))
    return total_rewards / num_evals, completion_ids, progress, success


def _temporal_ensemble(action, predictions: list, window: int) -> np.ndarray:
    """VQ-BeT: the mean of what the last `window` policy calls predict for this step.

    `predictions` holds the chunks of the earlier calls. This function updates it.
    """
    if window <= 1:
        return action[:, -1, 0, :].cpu().detach().numpy()
    predictions.append(action[:, -1].cpu().detach().numpy())
    del predictions[:-window]
    current = np.array(predictions).mean(axis=0)[:, 0]  # N, A
    # drop the first action of each chunk, so that index 0 is the next step again
    predictions[:] = [
        np.concatenate((chunk[:, 1:], np.zeros((chunk.shape[0], 1, chunk.shape[-1]))), axis=1) for chunk in predictions
    ]
    return current


def log_rollout(
    cfg,
    results,
    completion_file: Path,
    metrics_logger,
    step: int,
    epoch: int,
    metrics_history: list,
    reward_history: list,
):
    """Log the results of `evaluate` and add them to the histories. Returns (avg_reward, metrics)."""
    avg_reward, completion_ids, progress, success = results
    reward_history.append(avg_reward)
    with open(completion_file, "wb") as fp:
        pickle.dump(completion_ids, fp)
    metrics_logger.log_scalars({"rollout/avg_reward": avg_reward}, step=step, epoch=epoch)
    metrics = rollout_metrics(cfg.env.gym.id, progress, success)
    if metrics is not None:
        name = score_name(cfg.env.gym.id)
        print(f"{name}: ", metrics[name])
        scalars = {"rollout/{}".format(k.replace(" ", "_")): v for k, v in metrics.items()}
        metrics_logger.log_scalars(scalars, step=step, epoch=epoch)
        metrics_history.append(metrics)
    return avg_reward, metrics


def wait_for_others(accelerator, finished: str) -> None:
    """Wait until all processes finished their rollouts."""
    logger.info(f"Process {accelerator.local_process_index} finished {finished}, waiting for others...")
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    else:
        accelerator.wait_for_everyone()
    logger.info(f"Process {accelerator.local_process_index} synchronized after {finished}")
