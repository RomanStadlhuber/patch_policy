import os
import gym
import einops
import numpy as np
from scipy.spatial.transform import Rotation
from utils.pose_chunks import pose7_to_matrix, vec10_to_pose
from . import benchmark
from . import get_libero_path
from .envs.env_wrapper import OffScreenRenderEnv

GOAL_PREDICATES = {
    "open_the_middle_drawer_of_the_cabinet": [["open", "wooden_cabinet_1_middle_region"]],
    "open_the_top_drawer_and_put_the_bowl_inside": [["in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"]],
    "push_the_plate_to_the_front_of_the_stove": [["on", "plate_1", "main_table_stove_front_region"]],
    "put_the_bowl_on_the_plate": [["on", "akita_black_bowl_1", "plate_1"]],
    "put_the_bowl_on_the_stove": [["on", "akita_black_bowl_1", "flat_stove_1_cook_region"]],
    "put_the_bowl_on_top_of_the_cabinet": [["on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"]],
    "put_the_cream_cheese_in_the_bowl": [["on", "cream_cheese_1", "akita_black_bowl_1"]],
    "put_the_wine_bottle_on_the_rack": [["on", "wine_bottle_1", "wine_rack_1_top_region"]],
    "put_the_wine_bottle_on_top_of_the_cabinet": [["on", "wine_bottle_1", "wooden_cabinet_1_top_side"]],
    "turn_on_the_stove": [["turnon", "flat_stove_1"]],
}
IMAGE_SIZE = 224


def measured_eef_pose(obs):
    """The gripper pose of a simulator observation: xyz + quaternion (x, y, z, w).

    The position is in the world frame. Its axes are those of the robot base frame, so pose
    differences are the same in both frames.
    """
    return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"]])


def target_to_action(target, eef_pose, controller):
    """The OSC_POSE action (7) that moves the gripper from `eef_pose` towards an absolute target.

    target: xyz, first two rotation matrix columns, gripper command (10)
    The controller applies the position and rotation delta in base axes to the measured pose.
    """
    X_target, gripper = vec10_to_pose(target)
    X = pose7_to_matrix(eef_pose)
    rotation = Rotation.from_matrix(X_target[:3, :3] @ X[:3, :3].T).as_rotvec()
    delta = np.concatenate([X_target[:3, 3] - X[:3, 3], rotation])
    return np.clip(np.append(delta / controller.output_max, gripper), -1, 1)


class LiberoEnv(gym.Env):
    """
    A wrapper for OffScreenRenderEnv to initialize environment based on task suite and task name.

    action_format:
        original: `step` takes the action of the simulator (7)
        pose_chunk: `step` takes an absolute gripper pose and the gripper command (10), see target_to_action
    `eef_pose` holds the measured gripper pose after `reset` and after each `step`.
    With pose_chunk, `info["sim_action"]` of a step is the action (7) that the simulator got.
    """

    metadata = {"render_modes": ["rgb_array"]}
    # control steps per second
    step_rate_hz = 20

    def __init__(
        self,
        task_suite_name="libero_goal",
        image_size=IMAGE_SIZE,
        id="libero_goal",
        view_idx=None,
        action_format="original",
    ):
        if action_format not in ("original", "pose_chunk"):
            raise ValueError(f"action_format must be original or pose_chunk, got {action_format}")
        self.action_format = action_format
        if action_format == "pose_chunk":
            self.action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)
        else:
            self.action_space = gym.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)
        self.image_size = image_size
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(2, 3, image_size, image_size), dtype=np.float32)
        self.task_names = list(GOAL_PREDICATES.keys())
        self.benchmark_dict = benchmark.get_benchmark_dict()
        self.task_suite = self.benchmark_dict[task_suite_name]()
        self.env = None
        self.goal_predicates = GOAL_PREDICATES
        self.steps = 0
        self.goal_idx = 0
        self.episodes = 0
        self.view_idx = view_idx
        self.eef_pose = None

    def seed(self, seed=None):
        self._seed = seed

        # reset the episode count every time we seed
        # this is done in the main loop for every eval_on_env
        self.episodes = 0

    def reset(self, goal_idx, seed=None):
        self.episodes += 1
        self.goal_idx = goal_idx
        self.steps = 0
        task_name = self.task_names[goal_idx]
        task_bddl_file = self._get_task_bddl_file(task_name)

        env_args = {
            "bddl_file_name": task_bddl_file,
            "camera_heights": self.image_size,
            "camera_widths": self.image_size,
            "control_freq": self.step_rate_hz,
        }

        self.env = OffScreenRenderEnv(**env_args)
        self.env.seed(self._seed + self.episodes)
        obs = self.env.reset()
        zero_action = np.zeros(7)
        for i in range(20):
            obs, _, _, _ = self.env.step(zero_action)  # make sure objects are stable
        self.eef_pose = measured_eef_pose(obs)
        self.finished_tasks = {task_name: False for task_name in self.task_names}
        return (self._get_img_obs(obs) / 255.0).astype(np.float32)

    def step(self, action):
        self.steps += 1
        if self.action_format == "pose_chunk":
            action = target_to_action(action, self.eef_pose, self.env.robots[0].controller)
        obs, _, done, info = self.env.step(action)
        info["sim_action"] = action
        done = done or self.steps >= 300
        info["state"] = obs
        self.eef_pose = measured_eef_pose(obs)
        info["eef_pose"] = self.eef_pose
        obs = self._get_img_obs(obs)
        reward, info["task_rewards"] = self.get_rewards()
        info["finished_tasks"] = self.finished_tasks.copy()
        info["image"] = einops.rearrange(obs, "V C H W -> H (V W) C")
        info["all_completions_ids"] = []

        cur_task = self.task_names[self.goal_idx]
        info["all_completions_ids"] = self.finished_tasks[cur_task]
        obs = (obs / 255.0).astype(np.float32)
        return obs, reward, done, info

    def close(self):
        if self.env is not None:  # None before the first reset
            self.env.close()
            self.env = None

    def render(self, mode="rgb_array"):
        obs = self.env.env._get_observations()
        obs = self._get_img_obs(obs, channel_first=False)
        return np.concatenate((obs[0], obs[1]), axis=1).astype(np.uint8)

    def _get_img_obs(self, obs, flip=True, channel_first=True):
        if flip:
            obs["agentview_image"] = obs["agentview_image"][::-1]
            obs["robot0_eye_in_hand_image"] = obs["robot0_eye_in_hand_image"][::-1]
        obs = np.stack([obs["agentview_image"], obs["robot0_eye_in_hand_image"]], axis=0)
        if self.view_idx is not None:
            obs = obs[self.view_idx : self.view_idx + 1]

        if channel_first:
            obs = einops.rearrange(obs, "V H W C -> V C H W")
        return obs

    def _get_task_bddl_file(self, task_name):
        task_id = self.task_suite.get_task_names().index(task_name)
        task = self.task_suite.get_task(task_id)
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        return task_bddl_file

    def get_rewards(self):
        task_rewards = {}
        for task, goal_states in self.goal_predicates.items():
            task_completed = self.env.env._eval_predicate(goal_states[0])
            task_rewards[task] = int(task_completed and not self.finished_tasks[task])
            self.finished_tasks[task] = self.finished_tasks[task] or task_completed

        cur_task = self.task_names[self.goal_idx]
        reward = task_rewards[cur_task]
        task_rewards = {cur_task: task_rewards[cur_task]}
        return reward, task_rewards
