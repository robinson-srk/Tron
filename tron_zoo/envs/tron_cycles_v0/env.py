from __future__ import annotations

from typing import Any

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector

from tron_zoo.envs.tron_cycles_v0.config import TronConfig
from tron_zoo.envs.tron_cycles_v0.dynamics import initialize_world, is_terminal, step_world
from tron_zoo.envs.tron_cycles_v0.observation import (
    state_to_rgb,
    state_to_rgb_ego,
    state_to_rgb_ego_view,
)
from tron_zoo.envs.tron_cycles_v0.spaces import action_space, observation_space
from tron_zoo.envs.tron_cycles_v0.types import Action, WorldState
from tron_zoo.rendering.pygame_renderer import PygameRenderer


class TronCyclesEnv(AECEnv):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "tron_cycles_v0",
        "is_parallelizable": True,
    }

    def __init__(self, config: TronConfig | None = None) -> None:
        super().__init__()
        self.config = config or TronConfig()
        self.render_mode = self.config.render_mode
        self.possible_agents = [f"player_{i}" for i in range(self.config.num_agents)]
        self.agents = []
        self._agent_selector = agent_selector(self.possible_agents)
        self.agent_selection = None
        self._state: WorldState | None = None
        self._pending_actions: dict[str, Action] = {}
        self._renderer: PygameRenderer | None = None
        self._palette = [
            (70, 130, 180),
            (220, 20, 60),
            (34, 139, 34),
            (255, 140, 0),
            (138, 43, 226),
        ]
        self._self_color = (70, 130, 180)
        self._opponent_color = (220, 20, 60)

        self._action_spaces = {agent: action_space() for agent in self.possible_agents}
        obs_space = observation_space(
            self.config.width,
            self.config.height,
            self.config.local_obs,
            self.config.local_obs_range,
        )
        self._observation_spaces = {agent: obs_space for agent in self.possible_agents}

    def observation_space(self, agent: str) -> gym.spaces.Space:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> gym.spaces.Space:
        return self._action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> None:
        actual_seed = seed if seed is not None else self.config.seed
        self._state = initialize_world(
            width=self.config.width,
            height=self.config.height,
            num_agents=self.config.num_agents,
            max_steps=self.config.max_steps,
            seed=actual_seed,
        )
        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()
        self._pending_actions = {}
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        if self.config.render_mode == "human":
            self._ensure_renderer()

    def observe(self, agent: str) -> Any:
        state = self._require_state()
        if self.config.local_obs:
            agent_idx = self.possible_agents.index(agent)
            return state_to_rgb_ego_view(
                state,
                agent_idx,
                self._self_color,
                self._opponent_color,
                self.config.local_obs_range,
            )
        if self.config.ego_centric_obs:
            agent_idx = self.possible_agents.index(agent)
            return state_to_rgb_ego(state, agent_idx, self._self_color, self._opponent_color)
        return state_to_rgb(state, self._palette)

    def step(self, action: int | None) -> None:
        state = self._require_state()
        agent = self.agent_selection
        if agent is None:
            return

        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        self._clear_rewards()
        if action is None:
            raise ValueError("Action cannot be None for a live agent.")
        try:
            act = Action(action)
        except ValueError as exc:  # pragma: no cover
            raise ValueError(f"Invalid action: {action}") from exc

        self._pending_actions[agent] = act

        if self._ready_to_resolve():
            self._resolve_tick()
        else:
            self.agent_selection = self._agent_selector.next()

        if self.config.render_mode == "human":
            self.render()

    def render(self) -> Any:
        state = self._require_state()
        if self.config.render_mode == "rgb_array":
            return state_to_rgb(state, self._palette)
        if self.config.render_mode == "human":
            self._ensure_renderer()
            assert self._renderer is not None
            self._renderer.render(state, self._palette)
            return None
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _ready_to_resolve(self) -> bool:
        state = self._require_state()
        alive_agents = [self.possible_agents[i] for i, a in enumerate(state.agents) if a.alive]
        return all(agent in self._pending_actions for agent in alive_agents)

    def _resolve_tick(self) -> None:
        state = self._require_state()
        actions_by_index: dict[int, Action] = {}
        for idx, agent_name in enumerate(self.possible_agents):
            if agent_name in self._pending_actions:
                actions_by_index[idx] = self._pending_actions[agent_name]

        next_state, rewards, done = step_world(state, actions_by_index)
        self._state = next_state
        self._pending_actions = {}

        if self.config.survival_reward != 0.0:
            alive_count = sum(1 for agent in next_state.agents if agent.alive)
            if alive_count > 0:
                rewards = [reward + self.config.survival_reward for reward in rewards]

        for idx, agent_name in enumerate(self.possible_agents):
            self.rewards[agent_name] = rewards[idx]
        self._accumulate_rewards()

        if done:
            trunc = next_state.step_count >= next_state.max_steps
            for agent in self.possible_agents:
                self.terminations[agent] = not trunc
                self.truncations[agent] = trunc
            # Keep all agents so callers can finish the terminal cycle.
            self.agents = self.possible_agents[:]
            self._agent_selector = agent_selector(self.agents)
            self.agent_selection = self._agent_selector.next()
            return

        for agent in self.possible_agents:
            self.terminations[agent] = False
            self.truncations[agent] = False

        # Remove dead agents from active list so they do not block the cycle.
        self.agents = [
            self.possible_agents[i] for i, a in enumerate(next_state.agents) if a.alive
        ]
        if not self.agents:
            self.agent_selection = None
            return
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()

    def _ensure_renderer(self) -> None:
        if self._renderer is None:
            self._renderer = PygameRenderer(
                width=self.config.width,
                height=self.config.height,
                cell_size=self.config.cell_size,
                fps=self.config.fps,
            )

    def _require_state(self) -> WorldState:
        if self._state is None:
            raise RuntimeError("Environment must be reset before stepping.")
        return self._state
