"""Rollouts in the simulators. The rules of each environment are in env_rules.py."""

import logging
import pickle
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import einops
import hydra
import numpy as np
import torch

from datasets.libero import commanded_poses
from envs.venv import SubprocVectorEnv
from models.diffusion_policy.clean_chunk import ProDMPDecoder, to_vec7, to_vec10
from training.build import is_diffusion
from training.env_rules import episode_results, rollout_batches, rollout_metrics, score_name
from utils.pose_chunks import chunk_targets, pose7_to_matrix, pose_to_vec10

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


def uses_pose_chunks(cfg) -> bool:
    """True if the policy predicts chunks of relative poses (utils/pose_chunks.py)."""
    return cfg.env.gym.get("action_format", "original") == "pose_chunk"


def check_rollout_decoder(cfg, model) -> None:
    """Fail before the rollouts if `rollout_prodmp_weights` does not fit the run."""
    weights = cfg.get("rollout_prodmp_weights")
    if weights is None:
        return
    if type(weights) is not int or weights < 1:
        raise ValueError(f"rollout_prodmp_weights must be an integer of at least 1, not {weights!r}")
    if not is_diffusion(cfg):
        raise ValueError("rollout_prodmp_weights needs the Diffusion Policy")
    if not uses_pose_chunks(cfg):
        raise ValueError("rollout_prodmp_weights needs pose chunks (action_format pose_chunk)")
    if model.predict == "prodmp":
        raise ValueError("rollout_prodmp_weights with predict=prodmp would decode twice")
    if model.predict != "noise":
        raise ValueError(f"rollout_prodmp_weights is not tested with predict={model.predict}")


def decode_rollout_chunk(decoder, chunk: np.ndarray, start: np.ndarray | None) -> np.ndarray:
    """Replace the poses of a chunk by the curve of the ProDMP decoder. The gripper values do not change.

    chunk: (N, K, 10), all K predicted steps from the current one on. The curve starts one step
    before them, at `start`: (N, 10) relative to the pose measured now. None: that pose itself.
    """
    chunk = torch.from_numpy(chunk).float()
    if start is None:
        start = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1, 0]).expand(len(chunk), -1)
    else:
        start = torch.from_numpy(start)
    start = to_vec7(start[:, :9].float())  # (N, 6)
    # position 0 of the curve is the start, the value there has no effect on the fit
    curve = decoder(torch.cat([start[:, None], to_vec7(chunk[..., :9])], dim=1), start)
    return torch.cat([to_vec10(curve[:, 1:]), chunk[..., 9:]], dim=-1).numpy()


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
):
    """Run `num_evals` episodes in the simulators.

    inference_steps: number of denoising steps, or a list of timesteps.
    data_step_rate_hz: control steps per second of the training data. Pose chunks need
        simulators with the same rate.
    Returns (avg_reward, completion_ids, progress, success, sent). completion_ids, progress and success
    have one entry per episode. sent: only for pose chunks, else empty. For each episode the targets
    that the controller got (steps, 4, 4) and the step of the first success (-1: none).
    """
    check_rollout_decoder(cfg, accelerator.unwrap_model(model))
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
        with _full_chunks(cfg, accelerator.unwrap_model(model)):
            return _run_rollouts(env, cfg, model, encoder, goal_fn, video, epoch, num_evals)
    finally:
        env.close()


@contextmanager
def _full_chunks(cfg, model):
    """With the rollout decoder, the model returns all predicted steps, not only the executed ones.

    The model gets its old value back: a saved checkpoint holds the whole model.
    """
    if cfg.get("rollout_prodmp_weights") is None:
        yield
        return
    old = getattr(model, "extra_output_steps", 0)
    model.extra_output_steps = model.pred_horizon - model.obs_horizon + 1 - model.action_horizon
    try:
        yield
    finally:
        model.extra_output_steps = old


@torch.no_grad()
def _run_rollouts(env, cfg, model, encoder, goal_fn, video, epoch, num_evals):
    def embed(obs):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=cfg.device)  # N V C H W
        return einops.rearrange(encoder(obs), "N V P E -> N (V P) E")  # from now on V is folded into P

    use_diffusion = is_diffusion(cfg)
    pose_chunks = uses_pose_chunks(cfg)
    prodmp_weights = cfg.get("rollout_prodmp_weights")
    decoder = None  # built at the first chunk, which gives its length
    total_rewards = 0
    completion_ids, progress, success, sent = [], [], [], []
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
            sent_poses = []  # per step (N, 4, 4): the targets after the action limits of the controller
            first_success = np.full(cfg.num_envs, -1)
        predictions = []  # VQ-BeT: the action chunks of the last steps
        done, total_reward = np.array([False]), 0
        while not done.all():
            obs = torch.stack(tuple(obs_stack)).float().to(cfg.device)
            obs = einops.rearrange(obs, "T N P E -> N T P E")
            start = None
            if pose_chunks and use_diffusion:
                # the last sent target, seen from the pose measured now. None at the start of an episode
                if sent_poses:
                    relative = np.linalg.inv(pose7_to_matrix(eef_pose)) @ sent_poses[-1]
                    start = pose_to_vec10(relative, np.zeros(cfg.num_envs))
            policy_inputs = {}
            if start is not None:
                policy_inputs["start"] = torch.as_tensor(start, dtype=torch.float32, device=cfg.device)
            action, _, _ = model(obs, goal, None, **policy_inputs)
            if use_diffusion:
                # N, n_action_steps, A: the actions for t .. t + n_action_steps - 1
                chunk = action.cpu().detach().numpy()
                if prodmp_weights is not None:
                    if decoder is None:
                        decoder = ProDMPDecoder(prodmp_weights, chunk.shape[1] + 1)
                    chunk = decode_rollout_chunk(decoder, chunk, start)
                if pose_chunks:  # absolute targets, the model returns more steps than we execute
                    chunk = chunk_targets(chunk, eef_pose, cfg.action_window_size, cfg.lookahead)
                env_actions = [chunk[:, t] for t in range(chunk.shape[1])]
            else:  # N, T, C, A: one action per policy call
                env_actions = [_temporal_ensemble(action, predictions, cfg.action_window_size)]
            for env_action in env_actions:
                raw_obs, reward, done, info = env.step(env_action)
                obs_stack.append(embed(raw_obs))
                if pose_chunks:
                    sim_actions = np.stack([x["sim_action"] for x in info])
                    sent_poses.append(commanded_poses(eef_pose, sim_actions))
                    eef_pose = np.stack([x["eef_pose"] for x in info])
                    succeeded = np.array([bool(x["all_completions_ids"]) for x in info])
                    first_success[succeeded & (first_success < 0)] = len(sent_poses) - 1
                if video.enabled:
                    video.record(info[0]["image"])
                total_reward += reward.sum()
                if done.all():
                    break
        if pose_chunks:
            sent += list(zip(np.stack(sent_poses, axis=1), first_success.tolist()))
        total_rewards += total_reward
        batch_progress, batch_success = episode_results(cfg.env.gym.id, info)
        progress += batch_progress
        success += batch_success
        completion_ids += [info[i]["all_completions_ids"] for i in range(len(info))]
        video.save(f"eval_{epoch}_{video_name}.mp4")
    return total_rewards / num_evals, completion_ids, progress, success, sent


def save_sent_targets(path: Path, sent: list) -> None:
    """Write the `sent` result of `evaluate` to an npz file.

    poses: (episodes, steps, 4, 4), NaN after the end of a shorter episode. lengths: the steps of
    each episode. first_success: the step of the first success of each episode, -1 without one.
    """
    lengths = np.array([len(poses) for poses, _ in sent])
    padded = np.full((len(sent), lengths.max(), 4, 4), np.nan, dtype=np.float32)
    for row, (poses, _) in zip(padded, sent):
        row[: len(poses)] = poses
    np.savez_compressed(path, poses=padded, lengths=lengths, first_success=[step for _, step in sent])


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
    avg_reward, completion_ids, progress, success, sent = results
    reward_history.append(avg_reward)
    with open(completion_file, "wb") as fp:
        pickle.dump(completion_ids, fp)
    if sent:  # completion_idx_<tag>.json -> sent_targets_<tag>.npz
        name = completion_file.stem.replace("completion_idx", "sent_targets")
        save_sent_targets(completion_file.with_name(f"{name}.npz"), sent)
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
