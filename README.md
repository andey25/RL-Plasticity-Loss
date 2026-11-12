# PPO KL-preserving neuron-reset pilot

This repository implements the experiment in `ppo_plasticity_joint_reset_codex_plan.md`. It trains PPO on CartPole, switches to an action-reversed task, and compares no reset, a hard reset, gradual reset-only optimization, and joint KL-preserving reset optimization.

## Setup and use

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python run_experiment.py --smoke-test --seeds 0 --output results/smoke
.venv/bin/python run_experiment.py --seeds 0 --output results/seed0
```

To combine completed runs:

```bash
.venv/bin/python run_experiment.py --aggregate results/seed0 results/seed1 --output results/combined
```

Outputs are written incrementally after every completed method. `summary.csv`, raw episode returns, intervention curves, plots, checkpoints, the fixed state dataset, reset target, configuration, and a package lock are retained.
