"""
Equal-budget comparison of the ABC variants on standard benchmark functions.

Every run gets exactly the same number of objective evaluations, so SA/PBSA
refinement steps are paid for out of the same budget as ordinary bee moves.
Each (function, algorithm) pair is run over the same list of seeds; the
variants are compared with StandardABC using paired Wilcoxon signed-rank
tests with a Holm correction across all comparisons.

Usage:
    python benchmarks/equal_budget.py                      # defaults below
    python benchmarks/equal_budget.py --dim 10 --budget 20000 --seeds 15

Writes ``runs.csv`` (one row per run) and ``summary.csv`` to ``--out``.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from abc_framework import (
    EnhancedABC,
    RLABC,
    StandardABC,
    get_benchmark_bounds,
    get_benchmark_function,
)

FUNCTIONS = ["sphere", "rastrigin", "ackley", "rosenbrock", "griewank", "schwefel"]

ALGORITHMS = {
    "StandardABC": lambda **kw: StandardABC(**kw),
    "ABC+SA": lambda **kw: EnhancedABC(use_sa=True, use_pbsa=False, **kw),
    "ABC+SA+PBSA": lambda **kw: EnhancedABC(use_sa=True, use_pbsa=True, **kw),
    "RL-ABC": lambda **kw: RLABC(**kw),
}

BASELINE = "StandardABC"


def run_all(dim, budget, seeds, num_bees):
    rows = []
    for function_name in FUNCTIONS:
        function = get_benchmark_function(function_name)
        bounds = get_benchmark_bounds(function_name, dim)
        for algorithm_name, make in ALGORITHMS.items():
            for seed in seeds:
                algo = make(num_bees=num_bees, bounds=bounds, objective_function=function,
                            max_iterations=None, max_evaluations=budget, seed=seed)
                start = time.perf_counter()
                _, best = algo.optimize()
                rows.append({
                    "function": function_name,
                    "algorithm": algorithm_name,
                    "seed": seed,
                    "best": best,
                    "evaluations": algo.evaluations,
                    "seconds": time.perf_counter() - start,
                })
            done = [r["best"] for r in rows
                    if r["function"] == function_name and r["algorithm"] == algorithm_name]
            print(f"{function_name:<11} {algorithm_name:<12} median {np.median(done):.4g}")
    return pd.DataFrame(rows)


def pair_by_seed(group, base, label):
    """Pair a variant's runs with the baseline's, one run per seed on each side.

    Raises ValueError unless both sides have unique seeds and the same seed set.
    Comparing merged row counts is not enough: duplicated seeds can make the
    counts agree even when the seed lists differ.
    """
    for name, frame in ((label, group), (f"{label} baseline", base)):
        if frame.empty:
            raise ValueError(f"{name}: no runs")
        duplicated = sorted(frame.loc[frame["seed"].duplicated(), "seed"].unique().tolist())
        if duplicated:
            raise ValueError(f"{name}: duplicate seeds {duplicated}")
    if set(group["seed"]) != set(base["seed"]):
        raise ValueError(f"{label}: seeds differ from the baseline "
                         f"({sorted(set(group['seed']) ^ set(base['seed']))} not in both)")
    return group.merge(base, on="seed", suffixes=("", "_base"), validate="one_to_one")


def summarize(runs):
    summary = (runs.groupby(["function", "algorithm"], sort=False)["best"]
               .agg(mean="mean", std="std", median="median", min="min", max="max")
               .reset_index())
    summary["seconds_mean"] = (runs.groupby(["function", "algorithm"], sort=False)["seconds"]
                               .mean().values)

    # Paired Wilcoxon signed-rank test of each variant against the baseline
    # (runs are paired by seed), then Holm correction over all tests.
    p_values = {}
    for (function_name, algorithm_name), group in runs.groupby(["function", "algorithm"], sort=False):
        if algorithm_name == BASELINE:
            continue
        base = runs[(runs["function"] == function_name) & (runs["algorithm"] == BASELINE)]
        paired = pair_by_seed(group, base, f"{function_name}/{algorithm_name}")
        differences = paired["best"].to_numpy() - paired["best_base"].to_numpy()
        # Only exactly equal runs are ties. A tolerance such as np.allclose
        # (atol=1e-8) would erase real differences on functions whose optimum
        # values are themselves tiny (Sphere results here are ~1e-20).
        if np.all(differences == 0):
            p_values[(function_name, algorithm_name)] = 1.0
        else:
            p_values[(function_name, algorithm_name)] = float(wilcoxon(differences).pvalue)

    keys = sorted(p_values, key=p_values.get)
    holm, running_max = {}, 0.0
    for rank, key in enumerate(keys):
        running_max = max(running_max, min(1.0, (len(keys) - rank) * p_values[key]))
        holm[key] = running_max

    summary["p_vs_baseline_holm"] = [holm.get((f, a), np.nan)
                                     for f, a in zip(summary["function"], summary["algorithm"])]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--budget", type=int, default=20_000, help="objective evaluations per run")
    parser.add_argument("--seeds", type=int, default=15, help="number of seeds (0..seeds-1)")
    parser.add_argument("--bees", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--summarize-only", action="store_true",
                        help="recompute summary.csv from the runs.csv already in --out")
    args = parser.parse_args()

    if args.summarize_only:
        runs = pd.read_csv(args.out / "runs.csv")
    else:
        runs = run_all(args.dim, args.budget, list(range(args.seeds)), args.bees)
    summary = summarize(runs)

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        runs.to_csv(args.out / "runs.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.4g}".format):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
