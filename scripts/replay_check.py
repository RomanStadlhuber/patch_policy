"""Replay recorded LIBERO Goal demos in the simulator, without a policy.

    python scripts/replay_check.py

Compares (a) the recorded actions with (b) chunks of commanded poses that go through the same
decoding and conversion as in a rollout, for several lookaheads. This shows if the pose chunks
can reproduce the demos, and which `lookahead` is the best for configs/env/libero_goal_pose_chunks.yaml.

    python scripts/replay_check.py --prodmp

Compares instead the chunks (lookahead 0) with the same chunks after a ProDMP fit (utils/prodmp.py), for
several numbers of shape weights. The weights are fitted with the last command of the demo before the chunk
as the start. The curve is then decoded from the last target that was really sent in the simulator.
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
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.libero import commanded_poses  # noqa: E402
from envs.libero.envs.env_wrapper import OffScreenRenderEnv  # noqa: E402
from envs.libero.libero_env import GOAL_PREDICATES, LiberoEnv, measured_eef_pose, target_to_action  # noqa: E402
from utils.pose_chunks import chunk_targets, encode_chunks, pose7_to_matrix, pose_to_vec10  # noqa: E402
from utils.prodmp import ProDMP  # noqa: E402

N_EXECUTE = 8  # steps between two measurements of the start pose of a chunk
LOOKAHEADS = range(7)
NUM_WEIGHTS = (3, 5, 8)  # shape weights of the ProDMP variants


def replay(env, task: str, demo: Path, lookahead: int | None, num_weights: int | None = None) -> tuple:
    """Replay one demo. lookahead None: the recorded actions. num_weights: fit each chunk with a ProDMP.

    Returns (success, mean position error in mm, mean rotation error in degrees, mean jump in mm,
    mean fit error of the executed steps in mm, mean fit error of the first command in mm).
    The jump is the distance between the last target of a chunk and the first target of the next one.
    The fit errors are NaN without a ProDMP.
    """
    actions = np.load(demo / "actions.npy")
    recorded = np.load(demo / "robot0_eef.npy")
    chunks = encode_chunks(pose7_to_matrix(recorded), commanded_poses(recorded, actions), actions[:, 6])

    env.reset()  # also resets the controller and the gripper command
    eef_pose = measured_eef_pose(env.set_init_state(np.load(demo / "states.npy")[0]))
    if not np.allclose(eef_pose[:3], recorded[0, :3], atol=1e-3):
        raise ValueError(f"{demo}: the restored gripper position {eef_pose[:3]} is not {recorded[0, :3]}")
    identity = pose_to_vec10(np.eye(4), 0.0)  # the measured pose, seen from itself
    fit_errors = np.full((1, 2), np.nan)
    if num_weights is not None:
        prodmp = ProDMP(num_weights, horizon=chunks.shape[1], rate_hz=LiberoEnv.step_rate_hz)
        # chunk position 0 is the command of the step before. The first frame has none.
        demo_chunks = torch.from_numpy(chunks[::N_EXECUTE])
        demo_starts = demo_chunks[:, 0].clone()
        demo_starts[0] = torch.from_numpy(identity)
        weights = prodmp.fit(demo_chunks, demo_starts)
        difference = prodmp.decode(weights, demo_starts)[..., :3] - demo_chunks[..., :3]
        distance = difference.norm(dim=-1).numpy() * 1000
        fit_errors = np.stack([distance[:, 1 : N_EXECUTE + 1].mean(axis=1), distance[:, 1]], axis=1)
    success = False
    path, jumps = [], []
    sent = None  # (4, 4) the last target that the controller got
    for t in range(len(actions)):
        first = t % N_EXECUTE == 0
        if lookahead is None:
            action = actions[t]
        else:
            if first:  # chunk position 1 is the current step
                chunk = chunks[t]
                if num_weights is not None:
                    start = identity
                    if sent is not None:
                        start = pose_to_vec10(np.linalg.inv(pose7_to_matrix(eef_pose)) @ sent, 0.0)
                    curve = prodmp.decode(weights[t // N_EXECUTE], torch.from_numpy(start)).numpy()
                    chunk = np.concatenate([curve, chunk[:, 9:]], axis=1)
                targets = chunk_targets(chunk[1:], eef_pose, N_EXECUTE, lookahead)
            action = target_to_action(targets[t % N_EXECUTE], eef_pose, env.robots[0].controller)
        previous, sent = sent, commanded_poses(eef_pose[None], action[None])[0]  # after the action limits
        if first and previous is not None:
            jumps.append(np.linalg.norm(sent[:3, 3] - previous[:3, 3]) * 1000)
        obs = env.step(action)[0]
        eef_pose = measured_eef_pose(obs)
        path.append(eef_pose)
        success = success or bool(env.env._eval_predicate(GOAL_PREDICATES[task][0]))
    # the pose after step t is the recorded pose of frame t + 1
    path, recorded = np.array(path[:-1]), recorded[1:]
    position_error = np.linalg.norm(path[:, :3] - recorded[:, :3], axis=1).mean() * 1000
    rotation = Rotation.from_quat(path[:, 3:]) * Rotation.from_quat(recorded[:, 3:]).inv()
    rotation_error = np.degrees(rotation.magnitude().mean())
    return success, position_error, rotation_error, np.mean(jumps), *fit_errors.mean(axis=0)


def list_demos(data_directory: Path, task: str, num_demos: int) -> list[Path]:
    demos = sorted((data_directory / "libero_goal" / task).iterdir(), key=lambda x: int(x.name.split("_")[1]))
    return demos[:num_demos]


def replay_task(job: tuple[str, Path, int, int | None, int | None]) -> np.ndarray:
    """Replay the first demos of one task. Returns (demos, 6), see `replay`."""
    task, data_directory, num_demos, lookahead, num_weights = job
    env = OffScreenRenderEnv(bddl_file_name=LiberoEnv()._get_task_bddl_file(task), use_camera_obs=False)
    env.seed(0)
    demos = list_demos(data_directory, task, num_demos)
    results = [replay(env, task, demo, lookahead, num_weights) for demo in demos]
    env.close()
    return np.array(results, dtype=float)


def run_variants(args, variants: list[tuple[int | None, int | None]]) -> np.ndarray:
    """Replay all variants (lookahead, num_weights). Returns (variant, task, demo, 6)."""
    tasks = list(GOAL_PREDICATES)
    jobs = [(task, args.data_directory, args.demos, *variant) for variant in variants for task in tasks]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = np.array(pool.map(replay_task, jobs, chunksize=1))
    return results.reshape(len(variants), len(tasks), args.demos, 6)


def print_table(header: str, names: list[str], results: np.ndarray, extra_rows: tuple = ()):
    """Successes of each task, the success rate and the errors. extra_rows: (label, column of `replay`)."""
    success = results[..., 0].sum(axis=2).astype(int)  # variant, task
    print(f"\n| {header} | " + " | ".join(names) + " |")
    print("| --- |" + " ---: |" * len(names))
    for task, row in zip(GOAL_PREDICATES, success.T):
        print(f"| {task} | " + " | ".join(map(str, row)) + " |")
    rates = 100 * success.sum(axis=1) / (success.shape[1] * results.shape[2])
    print("| **all tasks (%)** | " + " | ".join(f"{x:.0f}" for x in rates) + " |")
    for label, column in (("position error (mm)", 1), ("rotation error (deg)", 2), *extra_rows):
        values = results[..., column].mean(axis=(1, 2))
        print(f"| {label} | " + " | ".join("-" if np.isnan(x) else f"{x:.1f}" for x in values) + " |")
    return success, rates


def compare_prodmp(args):
    """Replay the chunks with and without a ProDMP fit, on the same demos."""
    results = run_variants(args, [(0, None), *((0, n) for n in NUM_WEIGHTS)])
    names = ["chunks", *(f"ProDMP {n}" for n in NUM_WEIGHTS)]
    extra_rows = (
        ("jump between chunks (mm)", 3),
        ("fit error, executed steps (mm)", 4),
        ("fit error, first command (mm)", 5),
    )
    success, rates = print_table(f"successes of {args.demos}", names, results, extra_rows)

    tasks = list(GOAL_PREDICATES)
    demos = [list_demos(args.data_directory, task, args.demos) for task in tasks]
    for i, n in enumerate(NUM_WEIGHTS, start=1):
        lost = np.argwhere((results[0, ..., 0] == 1) & (results[i, ..., 0] == 0))
        gained = int(((results[0, ..., 0] == 0) & (results[i, ..., 0] == 1)).sum())
        worst_task = (success[0] - success[i]).max()
        passed = rates[0] - rates[i] <= 5 and worst_task <= 2
        print(f"\nProDMP with {n} shape weights {'passes' if passed else 'DOES NOT pass'}:")
        print(f"{rates[i]:.0f} % against {rates[0]:.0f} %, at most {worst_task} demos fewer in one task.")
        print(f"Demos gained: {gained}. Demos lost: {len(lost)}.")
        for task_index, demo_index in lost:
            print(f"  {tasks[task_index]}/{demos[task_index][demo_index].name}")
    if rates[0] < 85:
        print("The chunks without a fit succeed in less than 85 % of the demos: the check itself is broken.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_directory = Path.home() / "data/patch_policy_datasets/libero_dataset"
    parser.add_argument("--data-directory", type=Path, default=default_directory)
    parser.add_argument("--demos", type=int, default=10, help="demos of each task")
    parser.add_argument("--workers", type=int, default=8, help="parallel simulators, about 2 GB of RAM each")
    parser.add_argument("--prodmp", action="store_true", help="compare the chunks with ProDMP fits of them")
    args = parser.parse_args()
    if args.prodmp:
        compare_prodmp(args)
        return

    variants = [None, *LOOKAHEADS]  # None: the recorded actions
    results = run_variants(args, [(variant, None) for variant in variants])
    names = ["actions", *(f"L={x}" for x in LOOKAHEADS)]
    success, rates = print_table(f"successes of {args.demos}", names, results)
    errors = results[..., 1:3].mean(axis=(1, 2))  # variant, (mm, deg)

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
