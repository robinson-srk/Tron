from __future__ import annotations

import random

import pygame

from tron_zoo.envs.tron_cycles_v0.config import TronConfig
from tron_zoo.envs.tron_cycles_v0.env import TronCyclesEnv
from tron_zoo.human.keyboard_controller import AbsoluteKeyboardController


def main() -> None:
    config = TronConfig(render_mode="human", fps=6, width=25, height=25)
    env = TronCyclesEnv(config)
    controller_p0 = AbsoluteKeyboardController()
    controller_p1 = AbsoluteKeyboardController(
        up_key=pygame.K_z,
        down_key=pygame.K_s,
        left_key=pygame.K_q,
        right_key=pygame.K_d,
    )
    env.reset()

    while True:
        if all(env.terminations.values()) or all(env.truncations.values()):
            env.reset()
            continue

        agent = env.agent_selection
        if agent is None:
            env.reset()
            continue

        state = env._state
        if state is None:
            env.reset()
            continue

        agent_index = env.possible_agents.index(agent)
        current_direction = state.agents[agent_index].direction

        if agent == "player_0":
            action = controller_p0.action_for(current_direction).value
        elif agent == "player_1":
            action = controller_p1.action_for(current_direction).value
        else:
            action = random.randint(0, 3)

        env.step(action)


if __name__ == "__main__":
    main()
