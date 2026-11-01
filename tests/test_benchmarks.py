"""Statistics in the benchmark scripts (runs only where benchmarks/ is present)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
if not BENCHMARKS.is_dir():
    pytest.skip("benchmarks/ is not available (installed-package test run)",
                allow_module_level=True)

SCRIPTS = {"equal_budget": "p_vs_baseline_holm", "queen_equal_budget": "p_vs_standard_holm"}


def load(name):
    spec = importlib.util.spec_from_file_location(f"_bench_{name}", BENCHMARKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runs_with(variants, baseline):
    rows = [dict(function="sphere", algorithm="StandardABC", seed=s, best=v, seconds=0.0)
            for s, v in enumerate(baseline)]
    for name, values in variants.items():
        rows += [dict(function="sphere", algorithm=name, seed=s, best=v, seconds=0.0)
                 for s, v in enumerate(values)]
    return pd.DataFrame(rows)


def p_of(summary, column, algorithm):
    return float(summary.loc[summary.algorithm == algorithm, column].iloc[0])


@pytest.mark.parametrize("script", SCRIPTS)
def test_tiny_nonzero_differences_are_not_treated_as_ties(script):
    # Sphere-scale results: every paired difference is ~1e-20, far below
    # np.allclose's default atol of 1e-8, yet consistently in one direction.
    rng = np.random.default_rng(0)
    baseline = rng.uniform(1e-23, 1e-22, 15)
    worse = baseline + rng.uniform(1e-21, 1e-20, 15)
    summary = load(script).summarize(runs_with({"Variant": worse}, baseline))
    p = p_of(summary, SCRIPTS[script], "Variant")
    assert p == pytest.approx(2 / 2 ** 15)  # exact two-sided Wilcoxon, all 15 signs agree
    assert p < 0.001


@pytest.mark.parametrize("script", SCRIPTS)
def test_exactly_equal_runs_are_a_tie(script):
    baseline = np.linspace(1e-22, 1e-21, 15)
    summary = load(script).summarize(runs_with({"Variant": baseline.copy()}, baseline))
    assert p_of(summary, SCRIPTS[script], "Variant") == 1.0


def runs_with_seeds(variant_seeds, baseline_seeds):
    rows = [dict(function="sphere", algorithm="StandardABC", seed=s, best=1.0 + i, seconds=0.0)
            for i, s in enumerate(baseline_seeds)]
    rows += [dict(function="sphere", algorithm="Variant", seed=s, best=2.0 + i, seconds=0.0)
             for i, s in enumerate(variant_seeds)]
    return pd.DataFrame(rows)


MALFORMED_SEEDS = {
    # Row counts agree after merging (3 == 3), so a row-count check passes these.
    "duplicate baseline seed": ([0, 1, 2], [0, 1, 1]),
    "duplicate variant seed": ([0, 0, 1], [0, 1, 2]),
    # Unique but different seed lists of the same length.
    "different seed lists": ([0, 1, 3], [0, 1, 2]),
    "missing baseline seed": ([0, 1, 2], [0, 1]),
    "no baseline runs": ([0, 1, 2], []),
}


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("case", MALFORMED_SEEDS)
def test_seeds_must_be_unique_and_identical_to_the_baseline(script, case):
    variant_seeds, baseline_seeds = MALFORMED_SEEDS[case]
    with pytest.raises(ValueError, match="seed|no runs"):
        load(script).summarize(runs_with_seeds(variant_seeds, baseline_seeds))


@pytest.mark.parametrize("script", SCRIPTS)
def test_seed_order_does_not_matter(script):
    summary = load(script).summarize(runs_with_seeds([2, 0, 1], [0, 1, 2]))
    assert np.isfinite(p_of(summary, SCRIPTS[script], "Variant"))


@pytest.mark.parametrize("script", SCRIPTS)
def test_holm_correction_matches_the_textbook_step_down(script):
    rng = np.random.default_rng(1)
    baseline = rng.normal(size=15)
    variants = {"A": baseline + 1.0,                         # always worse: tiny p
                "B": baseline + rng.normal(0.4, 1.0, 15),   # weaker effect
                "C": baseline + rng.normal(0.0, 1.0, 15)}   # no effect
    summary = load(script).summarize(runs_with(variants, baseline))

    from scipy.stats import wilcoxon
    raw = {name: wilcoxon(values - baseline).pvalue for name, values in variants.items()}
    order = sorted(raw, key=raw.get)
    expected, running = {}, 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * raw[name]))
        expected[name] = running
    for name in variants:
        assert p_of(summary, SCRIPTS[script], name) == pytest.approx(expected[name])
