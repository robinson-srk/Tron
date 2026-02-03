# Tron Cycles (PettingZoo)

Deterministic multi-agent Tron Cycles environment with a clean separation of
game logic, environment API, rendering, and human control.

## Quick Start

```bash
python -m tron_zoo.scripts.smoke
```

## Human Play

```bash
python -m tron_zoo.scripts.play
```

Controls:
- player_0: arrow keys (absolute directions)
- player_1: ZQSD (absolute directions)
Other agents act randomly.

## PPO Training

```bash
python -m tron_zoo.scripts.train_ppo
```

## Layout

- `tron_zoo/envs/tron_cycles_v0/`: environment + game logic
- `tron_zoo/rendering/`: pygame renderer
- `tron_zoo/human/`: keyboard controller
- `tron_zoo/scripts/`: smoke, play, and PPO training scripts
- `tron_zoo/tests/`: basic unit tests
