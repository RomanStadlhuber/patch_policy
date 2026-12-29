"""Everything that depends on the environment id.

`env.gym.id` selects the rules for the episode seeds, the video names, the
rollout metrics and the score of a checkpoint. No other file in `training/`
reads the id.

An environment with a fixed set of tasks sets `env.num_tasks` in its config.
Its rollouts are split by task, and each task has its own goal image.
"""

from typing import NamedTuple

from utils.target_pose import TARGET_MODES

# (progress, success) keys in the `info` of a finished episode. The success value
# judges a checkpoint. An environment without an entry here reports no metrics,
# and the average reward judges its checkpoints.
RESULT_KEYS = {
    "pusht": ("max_coverage", "final_coverage"),
    "blockpush": ("moved", "entered"),
    "cube": ("moved", "entered"),
}


class Batch(NamedTuple):
    """One batch of `num_envs` rollout episodes."""

    goal_idx: int  # the task with num_tasks, else the number of the batch
    seeds: list[int] | None  # one per simulator. None: keep the simulator RNG
    video_name: str


def rollout_batches(cfg, num_evals: int) -> list[Batch]:
    """Split `num_evals` episodes into batches of `cfg.num_envs` simulators."""
    num_tasks = cfg.env.get("num_tasks")
    if not num_tasks:
        assert num_evals % cfg.num_envs == 0, "num_evals must be multiple of num_envs"
        batches = []
        for batch in range(num_evals // cfg.num_envs):
            seeds = None
            if cfg.env.gym.id == "pusht":
                # PushTEnv.reset rebuilds its RNG from the seed, so each batch needs its own seeds
                seeds = _seeds(cfg, cfg.seed + batch * cfg.num_envs)
            batches.append(Batch(batch, seeds, f"{batch}"))
        return batches

    assert (
        num_evals % num_tasks == 0
    ), f"the number of rollouts ({num_evals}) must be a multiple of the number of tasks ({num_tasks})"
    episodes_per_task = num_evals // num_tasks
    assert (
        episodes_per_task % cfg.num_envs == 0
    ), f"the number of episodes per task ({episodes_per_task}) must be a multiple of num_envs ({cfg.num_envs})"
    # The start position depends only on the task and the episode, not on num_envs.
    # LiberoEnv.reset adds 1 to the seed.
    return [
        Batch(task, _seeds(cfg, cfg.seed + task + first_episode), f"task{task}_episode{first_episode}")
        for task in range(num_tasks)
        for first_episode in range(0, episodes_per_task, cfg.num_envs)
    ]


def _seeds(cfg, base_seed: int) -> list[int]:
    return [base_seed + j for j in range(cfg.num_envs)]


def check_eval_config(cfg) -> None:
    """Fail at the start of the run, not at the first or the final evaluation."""
    for num_evals in (cfg.num_env_evals, cfg.num_final_evals):
        rollout_batches(cfg, num_evals)
    if cfg.data.get("use_image_goal", False) and not cfg.env.get("num_tasks"):
        raise NotImplementedError(
            f"use_image_goal: env '{cfg.env.gym.id}' has no goal images for the rollouts. "
            "An environment with goal images sets env.num_tasks."
        )
    _check_target_config(cfg)


def _check_target_config(cfg) -> None:
    target_mode = cfg.get("target_mode", "image")
    if target_mode not in TARGET_MODES:
        raise ValueError(f"target_mode must be one of {TARGET_MODES}, got {target_mode}")
    shift = list(cfg.get("target_shift", [0, 0, 0]))
    if len(shift) != 3:
        raise ValueError(f"target_shift must be [x, y, z], got {shift}")
    if not cfg.get("target_pose", False):
        if target_mode != "image" or any(shift):
            raise ValueError("target_mode and target_shift need target_pose=true")
    elif cfg.env.gym.get("action_format", "original") != "pose_chunk":
        raise NotImplementedError("target_pose works only with env=libero_goal_pose_chunks")


def episode_results(env_id: str, info) -> tuple[list[float], list[float]]:
    """(progress, success) of the episodes of one batch, empty without RESULT_KEYS."""
    if env_id not in RESULT_KEYS:
        return [], []
    progress_key, success_key = RESULT_KEYS[env_id]
    return [x[progress_key] for x in info], [x[success_key] for x in info]


def rollout_metrics(env_id: str, progress: list[float], success: list[float]) -> dict[str, float] | None:
    """Summary of one evaluation from its per-episode results, or None."""
    if env_id not in RESULT_KEYS:
        return None
    metrics = {}
    for key, values in zip(reversed(RESULT_KEYS[env_id]), (success, progress)):
        name = _name(key)
        metrics[f"{name} mean"] = sum(values) / len(values)
        metrics[f"{name} max"] = max(values)
        metrics[f"{name} min"] = min(values)
    return metrics


def score_name(env_id: str) -> str | None:
    """The metric that judges a checkpoint, None: the average reward does."""
    if env_id not in RESULT_KEYS:
        return None
    return f"{_name(RESULT_KEYS[env_id][1])} mean"


def _name(key: str) -> str:
    # these names are TensorBoard tags and keys of metrics_history in snapshot.pt
    return key.replace("_", " ")


def eval_score(env_id: str, metrics: dict[str, float] | None, avg_reward: float) -> float:
    """The score of one evaluation. The best checkpoint has the highest."""
    name = score_name(env_id)
    return avg_reward if name is None else metrics[name]


def best_score(env_id: str, metrics_history: list[dict], reward_history: list[float]) -> float:
    """The highest score of the run, which `main` returns."""
    name = score_name(env_id)
    return max(reward_history) if name is None else max(x[name] for x in metrics_history)
