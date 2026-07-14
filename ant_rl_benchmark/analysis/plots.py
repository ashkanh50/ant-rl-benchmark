"""Figures for the thesis from aggregated benchmark runs.

Writes to ``<runs>/_analysis/figs/``:
  learning_curves.{pdf,png}   eval return vs steps, mean line + 95% CI band per algo
  final_performance.{pdf,png} bar chart of asymptotic return with error bars

PDF is for \\includegraphics in the thesis; PNG is for quick viewing.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless (Colab / no display)
import matplotlib.pyplot as plt  # noqa: E402

from analysis.aggregate import (  # noqa: E402
    curve_across_seeds,
    load_runs,
    summarize,
)

# Display names for figure legends/ticks; anything unlisted falls back to upper().
LABELS = {
    "vanilla_ac": "Vanilla AC",
    "a2c": "A2C",
    "ddpg": "DDPG",
    "d4pg": "D4PG (narrow)",
    "d4pg_fixed": "D4PG (wide)",
}


def _label(algo: str) -> str:
    return LABELS.get(algo, algo.upper())


def plot_learning_curves(df, out_path: str) -> None:
    curve = curve_across_seeds(df)
    plt.figure(figsize=(7, 4.5))
    for algo, d in curve.groupby("algo"):
        d = d.sort_values("step")
        line, = plt.plot(d["step"], d["mean"], label=_label(algo))
        plt.fill_between(d["step"], d["mean"] - d["ci95"], d["mean"] + d["ci95"],
                         color=line.get_color(), alpha=0.2)
    plt.xlabel("Environment steps")
    plt.ylabel("Evaluation return (mean $\\pm$ 95% CI over seeds)")
    plt.title("Ant-v4: learning curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path + ".pdf")
    plt.savefig(out_path + ".png", dpi=150)
    plt.close()


def plot_final_performance(df, out_path: str, final_frac: float = 0.2) -> None:
    summary = summarize(df, final_frac=final_frac)
    plt.figure(figsize=(6, 4))
    x = range(len(summary))
    plt.bar(x, summary["asymptotic_mean"], yerr=summary["asymptotic_std"],
            capsize=5, color="#4C72B0")
    plt.xticks(list(x), [_label(a) for a in summary["algo"]])
    plt.ylabel(f"Asymptotic return (final {int(final_frac * 100)}%)")
    plt.title("Ant-v4: final performance (mean $\\pm$ across-seed std)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path + ".pdf")
    plt.savefig(out_path + ".png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Plot benchmark figures.")
    ap.add_argument("runs_dir")
    ap.add_argument("--final-frac", type=float, default=0.2)
    args = ap.parse_args()

    figs_dir = os.path.join(args.runs_dir, "_analysis", "figs")
    os.makedirs(figs_dir, exist_ok=True)

    df = load_runs(args.runs_dir)
    plot_learning_curves(df, os.path.join(figs_dir, "learning_curves"))
    plot_final_performance(df, os.path.join(figs_dir, "final_performance"),
                           args.final_frac)
    print(f"Wrote learning_curves.* and final_performance.* to {figs_dir}")


if __name__ == "__main__":
    main()
