from __future__ import annotations

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

import supersuit as ss
from pettingzoo.utils.conversions import aec_to_parallel

from tron_zoo.envs.tron_cycles_v0.config import TronConfig
from tron_zoo.envs.tron_cycles_v0.env import TronCyclesEnv


def build_parallel_env(config: TronConfig, frame_stack: int) -> object:
    aec_env = TronCyclesEnv(config)
    parallel_env = aec_to_parallel(aec_env)
    if frame_stack > 1:
        parallel_env = ss.frame_stack_v1(parallel_env, frame_stack)
    if not config.ego_centric_obs and not getattr(config, "local_obs", False):
        parallel_env = ss.agent_indicator_v0(parallel_env, type_only=False)
    return parallel_env


def build_vec_env(
    config: TronConfig,
    frame_stack: int,
    num_envs: int,
    num_agents: int,
    capture_video: bool,
) -> object:
    parallel_env = build_parallel_env(config, frame_stack)
    vec_env = ss.pettingzoo_env_to_vec_env_v1(parallel_env)
    base_envs = num_envs // num_agents
    vec_envs = ss.concat_vec_envs_v1(vec_env, base_envs, num_cpus=0, base_class="gymnasium")
    vec_envs.single_observation_space = vec_envs.observation_space
    vec_envs.single_action_space = vec_envs.action_space
    vec_envs.is_vector_env = True
    if capture_video:
        vec_envs = gym.wrappers.vector.RecordVideo(vec_envs, "videos")
    return vec_envs
