#!/bin/bash
# Runs job files one after another; the lines of each file (arguments to python) run in parallel on all
# allocated cores. Finished runs are skipped, so resubmitting resumes. Example:
#   python run.py --list --shift obs | sed 's/^/run.py --workers 1 /' > jobs.txt
#   sbatch -A scholar -p cpu slurm.sh jobs.txt
#SBATCH --job-name=plasticity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1  # one thread per run
for jobs in "$@"; do
    xargs -P "$SLURM_CPUS_PER_TASK" -L 1 .venv/bin/python < "$jobs"
done
