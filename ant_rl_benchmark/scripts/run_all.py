"""Run the full benchmark: each config x each seed, sequentially.

Safe to re-run: every individual run auto-resumes from its last checkpoint, so
on Colab you can simply execute this again after a disconnect and it will skip
finished runs and continue partial ones.

    python -m scripts.run_all --seeds 0 1 2 --logdir runs
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+",
                    default=["configs/vanilla_ac.yaml", "configs/a2c.yaml",
                             "configs/ddpg.yaml", "configs/d4pg.yaml"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=None, help="override total_steps")
    ap.add_argument("--logdir", default="runs")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue with remaining runs if one fails")
    args = ap.parse_args()

    jobs = [(c, s) for c in args.configs for s in args.seeds]
    print(f"Planned {len(jobs)} runs: {len(args.configs)} configs x "
          f"{len(args.seeds)} seeds")
    failures = []
    for cfg, seed in jobs:
        cmd = [sys.executable, "-m", "src.train", "--config", cfg,
               "--seed", str(seed), "--logdir", args.logdir]
        if args.steps:
            cmd += ["--steps", str(args.steps)]
        print("\n>>> " + " ".join(cmd), flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            failures.append((cfg, seed))
            if not args.keep_going:
                print(f"Run failed ({cfg}, seed {seed}); stopping. "
                      f"Use --keep-going to continue.")
                sys.exit(result.returncode)
    if failures:
        print(f"\nFinished with {len(failures)} failed run(s): {failures}")
        sys.exit(1)
    print("\nAll runs complete.")


if __name__ == "__main__":
    main()
