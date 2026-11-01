"""The contract shared by the six supported algorithms.

Every algorithm must: spend exactly ``max_evaluations`` objective calls,
return a copy of the best point ever evaluated together with its objective
as a Python float, honour the optimization direction, reproduce a run from
its seed, and reject invalid settings at construction.
"""

import numpy as np
import pytest

from abc_framework import (
    EnhancedABC,
    HybridQueenMultiColonyABCFPA,
    MultiColonyQueenABC,
    QueenABC,
    RLABC,
    StandardABC,
)

FACTORIES = {
    "StandardABC": lambda **kw: StandardABC(**kw),
    "ABC+SA": lambda **kw: EnhancedABC(use_sa=True, use_pbsa=True, pbsa_interval=3, **kw),
    "RLABC": lambda **kw: RLABC(**kw),
    "QueenABC": lambda **kw: QueenABC(**kw),
    "MultiColonyQueenABC": lambda **kw: MultiColonyQueenABC(num_colonies=3, **kw),
    "HybridQueenMultiColonyABCFPA": lambda **kw: HybridQueenMultiColonyABCFPA(
        num_colonies=3, p=0.3, **kw),
}
BOUNDS = [(-4.0, 4.0), (-2.0, 6.0), (-5.0, 5.0)]


class Recorder:
    """Shifted sphere (minimum 0 at x = 1) that records every value it returns."""

    def __init__(self, sign=1.0):
        self.sign = sign
        self.values = []

    def __call__(self, x):
        value = self.sign * float(np.sum((np.asarray(x) - 1.0) ** 2))
        self.values.append(value)
        return value


def build(name, objective, **overrides):
    settings = dict(num_bees=6, bounds=BOUNDS, objective_function=objective,
                    max_iterations=None, max_evaluations=600, seed=7)
    settings.update(overrides)
    return FACTORIES[name](**settings)


@pytest.mark.parametrize("name", FACTORIES)
def test_budget_is_spent_exactly(name):
    objective = Recorder()
    algo = build(name, objective, max_evaluations=601)
    algo.optimize()
    assert len(objective.values) == algo.evaluations == 601
    assert algo.get_statistics()["evaluations"] == 601
    assert algo.get_statistics()["evaluation_history"][-1] == 601


@pytest.mark.parametrize("name", FACTORIES)
def test_iteration_limit_alone_stops_the_run(name):
    algo = build(name, Recorder(), max_iterations=5, max_evaluations=None)
    algo.optimize()
    assert algo.get_statistics()["iterations_completed"] == 5


@pytest.mark.parametrize("name", FACTORIES)
def test_return_value_is_the_best_point_ever_evaluated(name):
    objective = Recorder()
    algo = build(name, objective)
    solution, value = algo.optimize()
    assert type(value) is float
    assert isinstance(solution, np.ndarray) and solution.shape == (len(BOUNDS),)
    assert value == min(objective.values)
    assert Recorder()(solution) == value
    lower, upper = np.array(BOUNDS).T
    assert np.all(solution >= lower) and np.all(solution <= upper)
    assert algo.get_statistics()["best_objective"] == value
    history = algo.get_statistics()["convergence_history"]
    assert history[-1] == value and np.all(np.diff(history) <= 0)


@pytest.mark.parametrize("name", FACTORIES)
def test_returned_solution_is_a_copy(name):
    algo = build(name, Recorder())
    solution, _ = algo.optimize()
    kept = solution.copy()
    solution[:] = 99.0
    stored = algo.best_solution if hasattr(algo, "best_solution") else algo.population.best_solution
    np.testing.assert_array_equal(stored, kept)


@pytest.mark.parametrize("name", FACTORIES)
def test_maximization_returns_the_largest_value_seen(name):
    objective = Recorder(sign=-1.0)
    algo = build(name, objective, is_minimize=False)
    assert algo.is_minimize is False
    _, value = algo.optimize()
    assert value == max(objective.values)
    assert value > -1.0  # far better than a random point in the box


@pytest.mark.parametrize("name", FACTORIES)
def test_direction_is_read_from_the_objective(name):
    class Maximized(Recorder):
        is_minimize = False

    objective = Maximized(sign=-1.0)
    algo = build(name, objective, max_evaluations=200)
    assert algo.is_minimize is False
    _, value = algo.optimize()
    assert value == max(objective.values)


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("seed_kind", ["int", "generator"])
def test_same_seed_gives_the_same_run(name, seed_kind):
    runs = []
    for _ in range(2):
        seed = 11 if seed_kind == "int" else np.random.default_rng(11)
        algo = build(name, Recorder(), seed=seed)
        solution, value = algo.optimize()
        runs.append((solution, value, list(algo.get_statistics()["convergence_history"])))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    assert runs[0][1:] == runs[1][1:]


@pytest.mark.parametrize("name", FACTORIES)
def test_different_seeds_give_different_runs(name):
    a = build(name, Recorder(), seed=1).optimize()
    b = build(name, Recorder(), seed=2).optimize()
    assert not np.array_equal(a[0], b[0])


@pytest.mark.parametrize("name", FACTORIES)
def test_nan_objective_values_are_treated_as_worst(name):
    def objective(x):
        return float("nan") if x[0] > 0 else float(np.sum((x - 1.0) ** 2))

    algo = build(name, objective, max_evaluations=300)
    solution, value = algo.optimize()
    assert np.isfinite(value)
    assert solution[0] <= 0


INVALID = {
    "no stopping rule": dict(max_iterations=None, max_evaluations=None),
    "negative iterations": dict(max_iterations=-1),
    "budget below initial population": dict(max_evaluations=5),
    "one bee": dict(num_bees=1),
    "non-integer bees": dict(num_bees=4.5),
    "empty bounds": dict(bounds=[]),
    "reversed bounds": dict(bounds=[(1.0, -1.0)]),
    "degenerate bounds": dict(bounds=[(0.0, 0.0)]),
    "infinite bounds": dict(bounds=[(-np.inf, 1.0)]),
    "malformed bounds": dict(bounds=[(0.0,)]),
    "zero limit": dict(limit=0),
}


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("case", INVALID)
def test_invalid_settings_are_rejected(name, case):
    with pytest.raises(ValueError):
        build(name, Recorder(), **INVALID[case])


@pytest.mark.parametrize("name", FACTORIES)
def test_non_callable_objective_is_rejected(name):
    with pytest.raises(TypeError):
        build(name, objective="sphere")


@pytest.mark.parametrize("kwargs", [dict(rl_learning_rate=0), dict(rl_epsilon=1.5),
                                    dict(exploration_factor=0), dict(exploitation_factor=-1)])
def test_rl_settings_are_validated(kwargs):
    with pytest.raises(ValueError):
        build("RLABC", Recorder(), **kwargs)


def test_pbsa_interval_is_validated():
    with pytest.raises(ValueError):
        EnhancedABC(num_bees=6, bounds=BOUNDS, objective_function=Recorder(),
                    use_pbsa=True, pbsa_interval=0)


@pytest.mark.parametrize("name", FACTORIES)
def test_statistics_share_the_common_keys(name):
    algo = build(name, Recorder(), max_evaluations=200)
    algo.optimize()
    stats = algo.get_statistics()
    for key in ("best_objective", "evaluations", "iterations_completed",
                "convergence_history", "evaluation_history"):
        assert key in stats, key
    assert len(stats["convergence_history"]) == stats["iterations_completed"]
