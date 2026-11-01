"""Compare queen/island variants with standard ABC at equal objective budgets.

Examples::

    python benchmarks/queen_equal_budget.py --dim 10 --budget 20000 --seeds 15
    python benchmarks/queen_equal_budget.py --dim 5 --budget 2000 --seeds 3

Each algorithm uses the same objective, bounds, seed list and total number of
function evaluations. ``--bees`` is the number *per colony*; islands receive
no extra evaluation allowance. Results are descriptive and problem-specific.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from abc_framework import (HybridQueenMultiColonyABCFPA, MultiColonyQueenABC,
                           QueenABC, StandardABC, get_benchmark_bounds,
                           get_benchmark_function)


FUNCTIONS = ("sphere", "rastrigin", "ackley", "rosenbrock", "griewank", "schwefel")
ALGORITHMS = {
    "StandardABC": lambda kw, colonies: StandardABC(**kw),
    "QueenABC": lambda kw, colonies: QueenABC(**kw),
    "MultiColonyQueenABC": lambda kw, colonies: MultiColonyQueenABC(
        num_colonies=colonies, **kw),
    "HybridQueenMultiColonyABCFPA": lambda kw, colonies:
        HybridQueenMultiColonyABCFPA(num_colonies=colonies, **kw),
}


def run_all(dim, budget, seeds, bees, colonies):
    rows = []
    for function_name in FUNCTIONS:
        function = get_benchmark_function(function_name)
        bounds = get_benchmark_bounds(function_name, dim)
        for algorithm_name, make in ALGORITHMS.items():
            for seed in seeds:
                kwargs = dict(num_bees=bees, bounds=bounds, objective_function=function,
                              max_iterations=None, max_evaluations=budget, seed=seed)
                algo = make(kwargs, colonies)
                start = time.perf_counter()
                _, best = algo.optimize()
                if algo.evaluations != budget:
                    raise RuntimeError(f"{algorithm_name} spent {algo.evaluations}, not {budget}")
                rows.append(dict(function=function_name, algorithm=algorithm_name,
                                 seed=seed, best=best, evaluations=algo.evaluations,
                                 seconds=time.perf_counter() - start))
    return pd.DataFrame(rows)


def pair_by_seed(group, baseline, label):
    """Pair a variant's runs with Standard ABC's, one run per seed on each side.

    Raises ValueError unless both sides have unique seeds and the same seed set.
    Comparing merged row counts is not enough: duplicated seeds can make the
    counts agree even when the seed lists differ.
    """
    for name, frame in ((label, group), (f"{label} baseline", baseline)):
        if frame.empty:
            raise ValueError(f"{name}: no runs")
        duplicated = sorted(frame.loc[frame.seed.duplicated(), "seed"].unique().tolist())
        if duplicated:
            raise ValueError(f"{name}: duplicate seeds {duplicated}")
    if set(group.seed) != set(baseline.seed):
        raise ValueError(f"{label}: seeds differ from the baseline "
                         f"({sorted(set(group.seed) ^ set(baseline.seed))} not in both)")
    return group.merge(baseline, on="seed", suffixes=("", "_baseline"), validate="one_to_one")


def summarize(runs):
    summary = (runs.groupby(["function", "algorithm"], sort=False)["best"]
               .agg(mean="mean", std="std", median="median", min="min", max="max")
               .reset_index())
    summary["seconds_mean"] = (runs.groupby(["function", "algorithm"], sort=False)
                               ["seconds"].mean().values)
    raw_p = {}
    for (function_name, algorithm_name), group in runs.groupby(
            ["function", "algorithm"], sort=False):
        if algorithm_name == "StandardABC":
            continue
        baseline = runs[(runs.function == function_name)
                        & (runs.algorithm == "StandardABC")]
        paired = pair_by_seed(group, baseline, f"{function_name}/{algorithm_name}")
        differences = paired.best.to_numpy() - paired.best_baseline.to_numpy()
        raw_p[(function_name, algorithm_name)] = (
            1.0 if np.all(differences == 0)
            else float(wilcoxon(differences).pvalue))
    adjusted = {}
    running_max = 0.0
    for rank, key in enumerate(sorted(raw_p, key=raw_p.get)):
        running_max = max(running_max, min(1.0, (len(raw_p) - rank) * raw_p[key]))
        adjusted[key] = running_max
    summary["p_vs_standard_holm"] = [adjusted.get((f, a), np.nan)
                                     for f, a in zip(summary.function, summary.algorithm)]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--budget", type=int, default=20_000)
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--bees", type=int, default=20)
    parser.add_argument("--colonies", type=int, default=4)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).parent / "queen_results")
    parser.add_argument("--summarize-only", action="store_true",
                        help="recompute summary.csv from the runs.csv already in --out")
    args = parser.parse_args()
    if args.summarize_only:
        runs = pd.read_csv(args.out / "runs.csv")
    else:
        if args.dim < 1 or args.seeds < 1 or args.colonies < 2:
            parser.error("dim and seeds must be positive; colonies must be >= 2")
        if args.budget < args.colonies * args.bees:
            parser.error("budget must cover initialization of every island")
        runs = run_all(args.dim, args.budget, range(args.seeds), args.bees, args.colonies)
    summary = summarize(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        runs.to_csv(args.out / "runs.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    with pd.option_context("display.width", 160):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
