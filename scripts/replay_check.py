"""Replay recorded LIBERO Goal demos in the simulator, without a policy.

    python scripts/replay_check.py

Compares (a) the recorded actions with (b) chunks of commanded poses that go through the same
decoding and conversion as in a rollout, for several lookaheads. This shows if the pose chunks
can reproduce the demos, and which `lookahead` is the best for configs/env/libero_goal_pose_chunks.yaml.
"""

import argparse
import multiprocessing
import os
import sys
from pathlib import Path

# one thread for each simulator, before numpy loads: the workers share the CPU cores
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.libero import commanded_poses  # noqa: E402
from envs.libero.envs.env_wrapper import OffScreenRenderEnv  # noqa: E402
from envs.libero.libero_env import GOAL_PREDICATES, LiberoEnv, measured_eef_pose, target_to_action  # noqa: E402
from utils.pose_chunks import chunk_targets, encode_chunks, pose7_to_matrix  # noqa: E402

N_EXECUTE = 8  # steps between two measurements of the start pose of a chunk
LOOKAHEADS = range(7)


def replay(env, task: str, demo: Path, lookahead: int | None) -> tuple[bool, float, float]:
    """Replay one demo. lookahead None: the recorded actions.

    Returns (success, mean position error in mm, mean rotation error in degrees).
    """
    actions = np.load(demo / "actions.npy")
    recorded = np.load(demo / "robot0_eef.npy")
    chunks = encode_chunks(pose7_to_matrix(recorded), commanded_poses(recorded, actions), actions[:, 6])

    env.reset()  # also resets the controller and the gripper command
    eef_pose = measured_eef_pose(env.set_init_state(np.load(demo / "states.npy")[0]))
    if not np.allclose(eef_pose[:3], recorded[0, :3], atol=1e-3):
        raise ValueError(f"{demo}: the restored gripper position {eef_pose[:3]} is not {recorded[0, :3]}")
    success = False
    path = []
    for t in range(len(actions)):
        if lookahead is None:
            action = actions[t]
        else:
            if t % N_EXECUTE == 0:  # chunk position 1 is the current step
                targets = chunk_targets(chunks[t, 1:], eef_pose, N_EXECUTE, lookahead)
            action = target_to_action(targets[t % N_EXECUTE], eef_pose, env.robots[0].controller)
        obs = env.step(action)[0]
        eef_pose = measured_eef_pose(obs)
        path.append(eef_pose)
        success = success or bool(env.env._eval_predicate(GOAL_PREDICATES[task][0]))
    # the pose after step t is the recorded pose of frame t + 1
    path, recorded = np.array(path[:-1]), recorded[1:]
    position_error = np.linalg.norm(path[:, :3] - recorded[:, :3], axis=1).mean() * 1000
    rotation = Rotation.from_quat(path[:, 3:]) * Rotation.from_quat(recorded[:, 3:]).inv()
    return success, position_error, np.degrees(rotation.magnitude().mean())


def replay_task(job: tuple[str, Path, int, int | None]) -> np.ndarray:
    """Replay the first demos of one task. Returns (demos, 3), see `replay`."""
    task, data_directory, num_demos, lookahead = job
    demos = sorted((data_directory / "libero_goal" / task).iterdir(), key=lambda x: int(x.name.split("_")[1]))
    env = OffScreenRenderEnv(bddl_file_name=LiberoEnv()._get_task_bddl_file(task), use_camera_obs=False)
    env.seed(0)
    results = [replay(env, task, demo, lookahead) for demo in demos[:num_demos]]
    env.close()
    return np.array(results, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_directory = Path.home() / "data/patch_policy_datasets/libero_dataset"
    parser.add_argument("--data-directory", type=Path, default=default_directory)
    parser.add_argument("--demos", type=int, default=10, help="demos of each task")
    parser.add_argument("--workers", type=int, default=8, help="parallel simulators, about 2 GB of RAM each")
    args = parser.parse_args()

    tasks = list(GOAL_PREDICATES)
    variants = [None, *LOOKAHEADS]  # None: the recorded actions
    jobs = [(task, args.data_directory, args.demos, variant) for variant in variants for task in tasks]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = np.array(pool.map(replay_task, jobs, chunksize=1))
    results = results.reshape(len(variants), len(tasks), args.demos, 3)

    success = results[..., 0].sum(axis=2).astype(int)  # variant, task
    errors = results[..., 1:].mean(axis=(1, 2))  # variant, (mm, deg)
    names = ["actions", *(f"L={x}" for x in LOOKAHEADS)]
    print(f"\n| successes of {args.demos} | " + " | ".join(names) + " |")
    print("| --- |" + " ---: |" * len(names))
    for task, row in zip(tasks, success.T):
        print(f"| {task} | " + " | ".join(map(str, row)) + " |")
    rates = 100 * success.sum(axis=1) / (len(tasks) * args.demos)
    print("| **all tasks (%)** | " + " | ".join(f"{x:.0f}" for x in rates) + " |")
    print("| position error (mm) | " + " | ".join(f"{x:.1f}" for x in errors[:, 0]) + " |")
    print("| rotation error (deg) | " + " | ".join(f"{x:.1f}" for x in errors[:, 1]) + " |")

    # the highest success rate, then the smallest position error
    best = min(range(1, len(variants)), key=lambda i: (-rates[i], errors[i, 0]))
    worst_task = (success[0] - success[best]).max()
    passed = rates[0] - rates[best] <= 5 and worst_task <= 2
    print(f"\nBest lookahead: {variants[best]}. The pose chunks {'pass' if passed else 'DO NOT pass'}:")
    print(f"{rates[best]:.0f} % against {rates[0]:.0f} %, at most {worst_task} demos fewer in one task.")
    if rates[0] < 90:
        print("The recorded actions succeed in less than 90 % of the demos: check the restored scene first.")


if __name__ == "__main__":
    main()
