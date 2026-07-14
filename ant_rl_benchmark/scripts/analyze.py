"""Run the full analysis: aggregate tables + figures, in one command.

    python -m scripts.analyze runs --threshold 1000
"""
from __future__ import annotations

import argparse

from analysis import aggregate, plots


def main():
    ap = argparse.ArgumentParser(description="Aggregate runs and make figures.")
    ap.add_argument("runs_dir")
    ap.add_argument("--final-frac", type=float, default=0.2)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    df = aggregate.load_runs(args.runs_dir)

    import os
    out_dir = os.path.join(args.runs_dir, "_analysis")
    os.makedirs(os.path.join(out_dir, "figs"), exist_ok=True)
    df.to_csv(os.path.join(out_dir, "combined.csv"), index=False)
    aggregate.curve_across_seeds(df).to_csv(
        os.path.join(out_dir, "curve.csv"), index=False)
    summary = aggregate.summarize(df, args.final_frac, args.threshold)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with open(os.path.join(out_dir, "summary.tex"), "w", encoding="utf-8") as fh:
        fh.write(aggregate.summary_to_latex(summary))

    plots.plot_learning_curves(df, os.path.join(out_dir, "figs", "learning_curves"))
    plots.plot_final_performance(
        df, os.path.join(out_dir, "figs", "final_performance"), args.final_frac)

    print(summary.to_string(index=False))
    print(f"\nAnalysis written to {out_dir} (tables + figs/).")


if __name__ == "__main__":
    main()
