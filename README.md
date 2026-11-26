# The skill is locked, not lost: softening the policy restores plasticity in PPO

PPO loses plasticity when its task keeps changing. In our experiments the bottleneck is not dead neurons or lost
knowledge but an overconfident output. Periodically softening the policy (divide the action head by T, or equivalently
self-distill toward softmax(logits / T)) restores plasticity and beats ReDo, L2-init, an entropy bonus and P3O.
Report: `paper/main.pdf` (source `paper/main.tex`, references `paper/refs.bib`).

**Setup.** CartPole, Acrobot, LunarLander, MinAtar SpaceInvaders. Every phase the action mapping (`actions`) or the
observation vector (`obs`) is randomly permuted. Interventions run every half phase on a fixed schedule (see the control ablations in the report).
10 seeds per method and env.

## Layout
```
plasticity/envs.py     envs, phase lengths, permutation wrappers
plasticity/methods.py  all methods and hyperparameters (softening, baselines, P3O, earlier attempts)
run.py                 continual runs -> results/<shift>/raw/
transfer.py            branch from vanilla checkpoints at task switches -> results/transfer/
plot.py                figures + tables -> results/<shift>/
plot_transfer.py       transfer figures + table -> results/transfer/
slurm.sh               run job lists on a cluster node (Purdue Scholar)
paper/                 final report (IEEE LaTeX, figures, PDF)
midterm/               midterm report and sources
```

## Usage
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py --shift actions obs           # continual runs (parallel, resumable)
.venv/bin/python transfer.py base && .venv/bin/python transfer.py branch
.venv/bin/python plot.py --shift actions --methods vanilla l2_init redo ent_05 p3o reset_kl soften head_scale
.venv/bin/python plot_transfer.py
```
On Scholar: `python run.py --list ... | sed 's/^/run.py --workers 1 /' > jobs.txt` then
`sbatch -A scholar -p cpu --mem=64G slurm.sh jobs.txt` (limit: 2 running jobs per user, so use many cores per job).
