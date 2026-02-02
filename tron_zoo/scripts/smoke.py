from __future__ import annotations

import random

from tron_zoo.envs.tron_cycles_v0.config import TronConfig
from tron_zoo.envs.tron_cycles_v0.env import TronCyclesEnv


def main() -> None:
    config = TronConfig(render_mode=None, max_steps=200)
    env = TronCyclesEnv(config)
    env.reset()

    steps = 0
    while steps < config.max_steps:
        if all(env.terminations.values()) or all(env.truncations.values()):
            break
        action = random.randint(0, 2)
        env.step(action)
        steps += 1

    env.close()
    print("Smoke test finished. Steps:", steps)


if __name__ == "__main__":
    main()
