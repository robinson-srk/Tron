from __future__ import annotations

import argparse


def _parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "rainbow"], required=True, help="which trainer to tune")
    parser.add_argument("--n-trials", type=int, default=20, help="number of optuna trials to run")
    parser.add_argument("--study-name", type=str, default=None, help="optuna study name")
    parser.add_argument("--storage", type=str, default=None, help="optuna storage URI")
    parser.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    parser.add_argument("--sampler", choices=["tpe", "random"], default="tpe")
    parser.add_argument("--pruner", choices=["median", "none"], default="median")
    parser.add_argument("--n-startup-trials", type=int, default=5, help="startup trials before pruning")
    parser.add_argument("--seed", type=int, default=None, help="base seed for sampler and trials")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=2_000_000,
        help="override total timesteps per trial",
    )
    parser.add_argument("--report-interval", type=int, default=None, help="report interval in global steps")
    args, extra_args = parser.parse_known_args(argv)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    return args, extra_args


def _build_sampler(optuna, name: str, seed: int | None):
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    raise ValueError(f"Unknown sampler: {name}")


def _build_pruner(optuna, name: str, n_startup_trials: int):
    if name == "none":
        return optuna.pruners.NopPruner()
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=n_startup_trials)
    raise ValueError(f"Unknown pruner: {name}")


def _suggest_ppo_params(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
    }


def _suggest_rainbow_params(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
    }


def _load_trainer(algo: str):
    if algo == "ppo":
        from tron_zoo.scripts import train_ppo as trainer

        return trainer, _suggest_ppo_params
    if algo == "rainbow":
        from tron_zoo.scripts import train_rainbow as trainer

        return trainer, _suggest_rainbow_params
    raise ValueError(f"Unknown algo: {algo}")


def main() -> None:
    args, extra_args = _parse_args()
    try:
        import optuna  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Optuna must be installed to run tuning.") from exc

    trainer, suggest_params = _load_trainer(args.algo)

    sampler = _build_sampler(optuna, args.sampler, args.seed)
    pruner = _build_pruner(optuna, args.pruner, args.n_startup_trials)
    load_if_exists = args.storage is not None
    study = optuna.create_study(
        direction=args.direction,
        sampler=sampler,
        pruner=pruner,
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=load_if_exists,
    )

    def objective(trial):
        trial_args = trainer.parse_args(extra_args)
        base_exp_name = trial_args.exp_name
        trial_args.exp_name = f"{base_exp_name}-{args.algo}-trial{trial.number}"
        if args.seed is not None:
            trial_args.seed = args.seed + trial.number
        if args.total_timesteps is not None:
            trial_args.total_timesteps = args.total_timesteps

        for key, value in suggest_params(trial).items():
            setattr(trial_args, key, value)
        if hasattr(trainer, "finalize_args"):
            trial_args = trainer.finalize_args(trial_args)

        return trainer.train(trial_args, trial=trial, report_interval=args.report_interval)

    study.optimize(objective, n_trials=args.n_trials)

    best = study.best_trial
    print(f"Best value: {best.value}")
    print(f"Best params: {best.params}")


if __name__ == "__main__":
    main()
