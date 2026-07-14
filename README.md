# Reinforcement Learning Algorithms for Robotic Locomotion

A controlled, reproducible benchmark of four actor-critic reinforcement learning
algorithms on the MuJoCo `Ant-v4` continuous-control locomotion task, together
with the MSc thesis (University of Bologna) that reports the results.

## Overview

Four actor-critic algorithms (vanilla actor-critic, A2C, DDPG, and D4PG,
including a corrected value-support configuration) are trained under a
shared protocol: identical environment steps, evaluation cadence, seeding, and
logging schema across multiple random seeds. Beyond scalar return, each
method's learned policy is characterised behaviourally (forward speed, gait,
duty factor) to separate genuine locomotion from a policy that merely exploits
the environment's survival bonus.

## Repository structure

```
.
├── main.tex                   # Thesis document (LaTeX, book class)
├── bibliography.bib           # Thesis references
├── jupyter.tex                # Shared LaTeX preamble macros
├── style/
│   ├── isi_style_en.sty       # University of Bologna thesis style
│   └── settings.tex
├── images/                    # Thesis figures (PDF)
├── ant_rl_benchmark/          # Experimental backbone
│   ├── src/
│   │   ├── train.py           # Training entry point (all algorithms)
│   │   ├── gait_analysis.py   # Policy rollout + locomotion metrics
│   │   ├── algos/d4pg.py      # D4PG (distributional critic) implementation
│   │   └── common/            # Shared evaluation, seeding, and logging utilities
│   ├── configs/                # Per-algorithm hyperparameters (YAML)
│   ├── scripts/
│   │   ├── run_all.py          # Batch launcher (seeds × algorithms), resumable
│   │   └── analyze.py          # Aggregates runs into tables and figures
│   ├── analysis/                # Aggregation and plotting internals
│   ├── colab/                    # Notebook for GPU training on Colab
│   ├── runs/                      # Logged training runs
│   │   ├── <algorithm>/seed_<n>/    # eval_log.csv, config_used.yaml, checkpoints, TensorBoard
│   │   └── _analysis/                # Cross-seed summary tables and figures
│   └── requirements.txt
└── LICENSE
```

## Algorithms

| Algorithm             | Implementation             | Type                          |
|------------------------|-----------------------------|--------------------------------|
| Vanilla actor-critic   | Stable-Baselines3           | on-policy                     |
| A2C                    | Stable-Baselines3           | on-policy                     |
| DDPG                   | Stable-Baselines3           | off-policy                    |
| D4PG                   | custom (`src/algos/d4pg.py`) | off-policy, distributional critic |

D4PG is evaluated under two value-distribution support configurations:
`configs/d4pg.yaml` (narrow support) and `configs/d4pg_fixed.yaml` (support
sized to Ant's actual return range).

## Building the thesis

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

This produces `main.pdf`. A LaTeX distribution providing the packages used in
`main.tex` (e.g. TeX Live) is required.

## Running the benchmark

From `ant_rl_benchmark/`:

```bash
pip install -r requirements.txt

# Single run
python -m src.train --config configs/ddpg.yaml --seed 0 --steps 1000000 --logdir runs

# Full benchmark: 3 seeds x 4 algorithms, resumable
python -m scripts.run_all --seeds 0 1 2 --logdir runs

# Aggregate seeds into tables and figures
python -m scripts.analyze runs --threshold 1000
```

See `ant_rl_benchmark/README.md` for the full command reference, output
layout, and reproducibility notes.

## License

Released under the [MIT License](LICENSE).

## Author

Ashkan Heidari
