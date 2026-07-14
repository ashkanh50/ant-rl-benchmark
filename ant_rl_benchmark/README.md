# Ant-v4 Locomotion: A Controlled RL Benchmark (DDPG · A2C · D4PG)

A reproducible pipeline for a **controlled empirical comparison** of off-policy
and on-policy actor-critic algorithms on the MuJoCo `Ant-v4` locomotion task.
It is the experimental backbone of the thesis: every reported number is produced
by these scripts from logged data, across multiple random seeds, under one
shared evaluation protocol.

## What makes the comparison fair

- **Shared evaluation protocol** (`src/common/evaluation.py`): the deterministic
  policy is evaluated on a *fixed* set of episode seeds, identically for every
  algorithm and at the same step grid.
- **Shared logging schema** (`eval_log.csv`): one format for all algorithms, so
  aggregation across seeds/algorithms is a single read.
- **Controlled seeding** (`src/common/utils.py`): Python/NumPy/PyTorch are all
  seeded; each run records the exact resolved config (`config_used.yaml`).
- **Equal training budget**: `total_steps` (default 1,000,000 environment steps)
  is the same for all algorithms; evaluation cadence is identical.
- **Auto-resume**: every run checkpoints periodically and resumes from its last
  checkpoint, so Colab disconnects never corrupt or restart a run.

## Algorithms

| Algorithm | Implementation | Notes |
|-----------|----------------|-------|
| DDPG | Stable-Baselines3 | OU exploration; 400×300 nets |
| A2C  | Stable-Baselines3 | on-policy; GAE; separate pi/vf heads |
| D4PG | custom (`src/algos/d4pg.py`) | distributional critic; SB3 has no D4PG |

DDPG and A2C use the standard, well-tested Stable-Baselines3 implementations.
D4PG is implemented from scratch in PyTorch and shares the same
evaluation/logging/seeding harness.

## D4PG value support

The original D4PG used a value-distribution support of `[v_min, v_max] = [-10, 10]`,
which **cannot represent Ant's returns** (in the hundreds). `configs/d4pg.yaml`
keeps that setting to *reproduce* the original under-performance;
`configs/d4pg_fixed.yaml` uses a corrected support (`[-100, 1000]`, 101 atoms)
and is the **fair comparison entry** for D4PG. Running both gives a clean
ablation of the effect. The fixed config sets `name: d4pg_fixed`, so its runs
land in `runs/d4pg_fixed/` (CSV algo label `d4pg_fixed`) and never touch the
`runs/d4pg/` results.

## Install

Local (CPU is fine for a smoke test; GPU recommended for full runs):

```bash
pip install -r requirements.txt   # use Colab's preinstalled torch on Colab
```

On Colab, use `colab/ant_benchmark_colab.ipynb`. It installs a numpy-2-compatible
stack (matching Colab's base image, so no runtime restart is needed) and runs a
fail-fast smoke test before any long run.

## Run

Single run:

```bash
python -m src.train --config configs/ddpg.yaml --seed 0 --steps 1000000 --logdir runs
```

Full benchmark (3 seeds × 4 algorithms), resumable:

```bash
python -m scripts.run_all --seeds 0 1 2 --logdir runs
# add configs/d4pg_fixed.yaml for the D4PG support ablation:
python -m scripts.run_all --configs configs/d4pg_fixed.yaml --seeds 0 1 2 --logdir runs
```

A quick end-to-end check (seconds, not hours):

```bash
python -m scripts.run_all --seeds 0 --steps 2000 --logdir runs_smoke
```

## Output layout

```
runs/<algo>/seed_<n>/
    eval_log.csv        # step, eval_return_mean/std, eval_len_mean, wall_time
    config_used.yaml    # exact resolved hyper-parameters
    tb/                 # TensorBoard logs
    checkpoints/        # last_checkpoint(+model/replay) for resume; best_* snapshots
```

## Analysis

After (or during) training, aggregate seeds into tables and figures:

```bash
python -m scripts.analyze runs --threshold 1000
```

This reads every `eval_log.csv` and writes to `runs/_analysis/`:

```
combined.csv     all rows across algos/seeds
curve.csv        per (algo, step): mean + 95% CI across seeds
summary.csv      asymptotic return, AUC (sample efficiency), across-seed std
summary.tex      booktabs table, ready to \input into the thesis
figs/learning_curves.{pdf,png}    mean ± 95% CI bands per algorithm
figs/final_performance.{pdf,png}  asymptotic-return bar chart
```

With only a few seeds the summary reports descriptive stats and t-based
confidence intervals, **not** significance p-values: conclusions stay
proportional to the evidence.

## Reproducibility

Pinned dependencies (`requirements.txt`), fixed seeds, recorded per-run configs,
and append-only metric logs make every figure and table regenerable from the raw
run directories.
