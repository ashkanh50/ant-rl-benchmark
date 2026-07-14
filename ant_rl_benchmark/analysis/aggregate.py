"""Aggregate eval_log.csv files across seeds and algorithms into tidy tables.

Reads every ``<runs>/<algo>/seed_<n>/eval_log.csv`` and writes, under
``<runs>/_analysis/``:

  combined.csv   all rows (algo, seed, step, eval_return_mean, ...)
  curve.csv      per (algo, step): mean and 95% CI of eval return across seeds
  summary.csv    per algo: asymptotic performance, sample efficiency, stability
  summary.tex    the same summary as a booktabs LaTeX table for the thesis

Honesty note: with only a handful of seeds we report descriptive statistics and
t-based confidence intervals, NOT significance p-values: conclusions should
stay proportional to the evidence.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

# np.trapz was renamed np.trapezoid in numpy 2.0 (np.trapz removed later).
_trapz = getattr(np, "trapezoid", None) or np.trapz


def load_runs(runs_dir: str) -> pd.DataFrame:
    """Load and concatenate every eval_log.csv under runs_dir."""
    pattern = os.path.join(runs_dir, "*", "seed_*", "eval_log.csv")
    frames = []
    for path in sorted(glob.glob(pattern)):
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {path}: {exc}")
            continue
        if not df.empty:
            frames.append(df)
    if not frames:
        raise SystemExit(f"No (non-empty) eval_log.csv found under {runs_dir}")
    return pd.concat(frames, ignore_index=True)


def _t_crit(n: int, conf: float = 0.95) -> float:
    """Two-sided t critical value; falls back to a wide value for tiny n."""
    if n < 2:
        return 0.0
    try:
        from scipy import stats

        return float(stats.t.ppf(0.5 + conf / 2, n - 1))
    except Exception:  # noqa: BLE001 (scipy optional)
        # Reasonable fallbacks if scipy is unavailable (df = n-1).
        table = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}
        return table.get(n - 1, 1.96)


def curve_across_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Per (algo, step): mean, std, n and t-based 95% CI half-width of eval return."""
    g = df.groupby(["algo", "step"])["eval_return_mean"]
    out = g.agg(mean="mean", std="std", n="count").reset_index()
    out["std"] = out["std"].fillna(0.0)
    out["ci95"] = [
        _t_crit(int(n)) * s / np.sqrt(n) if n >= 2 else 0.0
        for n, s in zip(out["n"], out["std"])
    ]
    return out.sort_values(["algo", "step"]).reset_index(drop=True)


def summarize(df: pd.DataFrame, final_frac: float = 0.2,
              threshold: float | None = None) -> pd.DataFrame:
    """Per-algorithm asymptotic performance, sample efficiency and stability.

    - asymptotic: per seed, mean eval return over the final ``final_frac`` of
      that run's steps; reported as across-seed mean ± std and 95% CI.
    - auc: per-seed trapezoidal area under the eval curve, normalised by the
      step range (a threshold-free sample-efficiency proxy).
    - stability: across-seed std of asymptotic performance (lower = more
      consistent) and mean within-run std over the final window.
    - steps_to_threshold (optional): first step whose eval mean >= threshold.
    """
    rows = []
    for algo, d in df.groupby("algo"):
        asym, auc, within_std, thr_steps = [], [], [], []
        for _seed, ds in d.groupby("seed"):
            ds = ds.sort_values("step")
            if ds.empty:
                continue
            cutoff = ds["step"].max() * (1 - final_frac)
            final = ds[ds["step"] >= cutoff]["eval_return_mean"]
            asym.append(final.mean())
            within_std.append(final.std(ddof=0))
            if len(ds) >= 2:
                auc.append(_trapz(ds["eval_return_mean"], ds["step"])
                           / (ds["step"].max() - ds["step"].min()))
            if threshold is not None:
                reached = ds[ds["eval_return_mean"] >= threshold]["step"]
                thr_steps.append(int(reached.iloc[0]) if len(reached) else np.nan)
        asym = np.asarray(asym, dtype=float)
        n = len(asym)
        std = asym.std(ddof=1) if n > 1 else 0.0
        row = {
            "algo": algo,
            "n_seeds": n,
            "asymptotic_mean": asym.mean() if n else np.nan,
            "asymptotic_std": std,
            "asymptotic_ci95": _t_crit(n) * std / np.sqrt(n) if n > 1 else 0.0,
            "auc_norm_mean": float(np.mean(auc)) if auc else np.nan,
            "within_run_std_mean": float(np.mean(within_std)) if within_std else np.nan,
        }
        if threshold is not None:
            valid = [t for t in thr_steps if not np.isnan(t)]
            row[f"steps_to_{int(threshold)}"] = float(np.mean(valid)) if valid else np.nan
            row["n_reached"] = len(valid)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("asymptotic_mean", ascending=False)
    return out.reset_index(drop=True)


def summary_to_latex(summary: pd.DataFrame) -> str:
    """Render the summary as a booktabs table (matches the thesis style)."""
    lines = [
        r"\begin{table}[H]",
        r"  \centering",
        r"  \caption{Performance summary on Ant-v4 (mean over seeds; "
        r"$\pm$ across-seed std). Asymptotic = final 20\% of training.}",
        r"  \label{tab:results_summary}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Algorithm & Seeds & Asymptotic return & AUC (norm.) & "
        r"Across-seed std \\",
        r"    \midrule",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"    {r['algo'].upper()} & {int(r['n_seeds'])} & "
            f"{r['asymptotic_mean']:.0f} $\\pm$ {r['asymptotic_std']:.0f} & "
            f"{r['auc_norm_mean']:.0f} & {r['asymptotic_std']:.0f} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Aggregate benchmark runs.")
    ap.add_argument("runs_dir")
    ap.add_argument("--final-frac", type=float, default=0.2)
    ap.add_argument("--threshold", type=float, default=None,
                    help="report mean steps to first reach this eval return")
    args = ap.parse_args()

    out_dir = os.path.join(args.runs_dir, "_analysis")
    os.makedirs(out_dir, exist_ok=True)

    df = load_runs(args.runs_dir)
    df.to_csv(os.path.join(out_dir, "combined.csv"), index=False)
    curve_across_seeds(df).to_csv(os.path.join(out_dir, "curve.csv"), index=False)
    summary = summarize(df, args.final_frac, args.threshold)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with open(os.path.join(out_dir, "summary.tex"), "w", encoding="utf-8") as fh:
        fh.write(summary_to_latex(summary))

    print(f"Runs found: {sorted(df['algo'].unique())}, "
          f"seeds per algo: {df.groupby('algo')['seed'].nunique().to_dict()}")
    print(summary.to_string(index=False))
    print(f"\nWrote combined.csv, curve.csv, summary.csv, summary.tex to {out_dir}")


if __name__ == "__main__":
    main()
