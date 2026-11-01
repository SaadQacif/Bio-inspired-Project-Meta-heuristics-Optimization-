"""Regression tests for the notebook-derived queen and island operators."""

import numpy as np
import pytest

from abc_framework import (HybridQueenMultiColonyABCFPA, MultiColonyQueenABC,
                           QueenABC)


ALGORITHMS = (QueenABC, MultiColonyQueenABC, HybridQueenMultiColonyABCFPA)


class RecordingSphere:
    def __init__(self):
        self.values = []

    def __call__(self, x):
        value = float(np.sum(np.asarray(x) ** 2))
        self.values.append(value)
        return value


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_exact_shared_budget_and_best_ever_evaluated(algorithm):
    objective = RecordingSphere()
    algo = algorithm(num_bees=5, bounds=[(-5, 5)] * 3,
                     objective_function=objective, max_iterations=None,
                     max_evaluations=401, seed=7, T_exchange=2, T_q=3)
    solution, best = algo.optimize()
    assert algo.evaluations == len(objective.values) == 401
    assert sum(colony.population.evaluations for colony in algo.colonies) == 401
    assert best == min(objective.values)
    assert best == pytest.approx(float(np.sum(solution ** 2)))
    assert np.all(np.diff(algo.convergence_history) <= 0)
    assert algo.evaluation_history[-1] == 401
    if algorithm is not QueenABC:
        assert algo.migration_events
    if algorithm is HybridQueenMultiColonyABCFPA:
        assert algo.pollination_moves > 0


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_seed_reproduces_solution_and_diagnostics(algorithm):
    results = []
    for _ in range(2):
        algo = algorithm(num_bees=5, bounds=[(-5, 5)] * 2,
                         objective_function=RecordingSphere(), max_iterations=None,
                         max_evaluations=300, seed=42, T_exchange=2)
        solution, best = algo.optimize()
        results.append((solution, best, algo.convergence_history,
                        algo.evaluation_history, algo.migration_events))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1:] == results[1][1:]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_maximization_and_bounds(algorithm):
    seen = []

    def objective(x):
        assert np.all(np.abs(x) <= 2)
        value = -float(np.sum((x - 0.7) ** 2))
        seen.append(value)
        return value

    algo = algorithm(num_bees=5, bounds=[(-2, 2)] * 2,
                     objective_function=objective, is_minimize=False,
                     max_iterations=None, max_evaluations=300, seed=3,
                     T_exchange=2)
    _, best = algo.optimize()
    assert best == max(seen)
    assert np.all(np.diff(algo.convergence_history) >= 0)


def test_migration_copies_existing_objectives_without_evaluating():
    objective = RecordingSphere()
    algo = MultiColonyQueenABC(num_bees=4, num_colonies=3,
                               bounds=[(-2, 2)] * 2, objective_function=objective,
                               max_iterations=0, seed=1)
    before = algo.evaluations
    algo._migrate(20)
    assert algo.evaluations == before == len(objective.values)
    assert algo.migration_events[0]["iteration"] == 20


class RecordingPoints(RecordingSphere):
    """Sphere that also records where it was evaluated."""

    def __init__(self):
        super().__init__()
        self.points = []

    def __call__(self, x):
        self.points.append(np.array(x, dtype=float))
        return super().__call__(x)


def test_queen_is_the_best_ever_solution_even_after_it_leaves_the_population():
    objective = RecordingPoints()
    algo = QueenABC(num_bees=4, bounds=[(-5, 5)] * 2, objective_function=objective,
                    max_iterations=0, seed=0, sigma0=1e-9, lambda_=0.0, kappa=0.0)
    colony = algo.colonies[0]
    pop = colony.population
    queen = pop.best_solution.copy()
    # Simulate scouts overwriting every member, the best one included, with
    # the same worse point; x_r1 - x_r2 then vanishes, so offspring = queen.
    worse = np.full(2, 4.5)
    for i in range(pop.size):
        pop._set(i, worse, float(np.sum(worse ** 2)))
    start = len(objective.points)
    algo._queen_phase(colony)
    offspring = objective.points[start:]
    assert offspring
    for point in offspring:
        np.testing.assert_allclose(point, queen, atol=1e-6)


class SwitchableObjective:
    """Sphere for initialization, then a fixed value for later evaluations."""

    def __init__(self):
        self.later_value = None

    def __call__(self, x):
        if self.later_value is not None:
            return self.later_value
        return float(np.sum(np.asarray(x) ** 2))


@pytest.mark.parametrize("later_value, should_replace", [(1e9, False), (-1.0, True)])
def test_stagnant_queen_is_replaced_only_by_a_better_mutant(later_value, should_replace):
    objective = SwitchableObjective()
    algo = QueenABC(num_bees=5, bounds=[(-5, 5)] * 3, objective_function=objective,
                    max_iterations=0, seed=4, T_q=3)
    colony = algo.colonies[0]
    pop = colony.population
    solutions, values = pop.solutions.copy(), pop.objective_values.copy()
    queen_before = pop.best_objective
    colony.queen_history = [queen_before] * 3
    objective.later_value = later_value
    evaluations = algo.evaluations
    algo._stagnation_phase(colony, cycle=3)
    assert algo.evaluations == evaluations + 1
    assert algo.queen_replacements == 1
    np.testing.assert_array_equal(pop.solutions, solutions)   # population untouched
    np.testing.assert_array_equal(pop.objective_values, values)
    assert pop.best_objective == (later_value if should_replace else queen_before)
    assert algo.best_objective == pop.best_objective


def test_first_stagnation_check_happens_after_T_q_cycles():
    def flat(x):
        return 1.0

    for cycles, expected in ((2, 0), (3, 1), (6, 2)):
        algo = QueenABC(num_bees=4, bounds=[(-1, 1)] * 2, objective_function=flat,
                        max_iterations=cycles, seed=0, T_q=3)
        algo.optimize()
        assert algo.queen_replacements == expected


def test_migration_counts_follow_rank_weights_for_nonpositive_objectives():
    def shifted(x):  # every value is negative: the notebook's 1/f weights break
        return -10.0 + float(np.sum(np.asarray(x) ** 2))

    algo = MultiColonyQueenABC(num_bees=4, num_colonies=3, bounds=[(-2, 2)] * 2,
                               objective_function=shifted, max_iterations=0, seed=2,
                               M_max=5)
    queens = [colony.population.best_objective for colony in algo.colonies]
    algo._migrate(20)
    event = algo.migration_events[-1]
    weights = np.array(event["weights"])
    assert np.all(weights > 0) and weights.sum() == pytest.approx(1.0)
    assert np.argmax(weights) == np.argmin(queens)
    expected = np.maximum(np.round(5 * weights).astype(int), 1)
    assert event["migrants_per_colony"] == expected.tolist()


def test_global_pollination_steps_toward_the_global_best():
    algo = HybridQueenMultiColonyABCFPA(num_bees=4, num_colonies=2, bounds=[(-5, 5)] * 2,
                                        objective_function=RecordingSphere(),
                                        max_iterations=0, seed=5, p=1.0, levy_scale=0.5)
    algo._levy_step = lambda: np.ones(2)
    colony = algo.colonies[0]
    index = next(i for i in range(4)
                 if not np.array_equal(colony.population.solutions[i], algo.best_solution))
    x = colony.population.solutions[index].copy()
    candidate = algo._candidate(colony, index)
    np.testing.assert_allclose(candidate, x + 0.5 * (algo.best_solution - x))


def test_levy_steps_are_symmetric_so_the_fpa_sign_convention_is_immaterial():
    algo = HybridQueenMultiColonyABCFPA(num_bees=4, num_colonies=2, bounds=[(-1, 1)] * 10,
                                        objective_function=RecordingSphere(),
                                        max_iterations=0, seed=6)
    steps = np.concatenate([algo._levy_step() for _ in range(4000)])
    assert np.mean(steps > 0) == pytest.approx(0.5, abs=0.01)
    assert abs(np.median(steps)) < 0.02


def test_queen_abc_defaults_match_the_notebook():
    algo = QueenABC(num_bees=4, bounds=[(-1, 1)], objective_function=RecordingSphere(),
                    max_iterations=0, seed=0)
    assert algo.colonies[0].sigma0 == 0.1
    assert algo.colonies[0].offspring0 == 2


@pytest.mark.parametrize("is_minimize", [True, False])
def test_queen_adaptation_shrinks_sigma_when_the_queen_leads_in_either_direction(is_minimize):
    sign = 1.0 if is_minimize else -1.0

    def objective(x):
        return sign * (1.0 + float(np.sum(np.asarray(x) ** 2)))

    algo = QueenABC(num_bees=6, bounds=[(-5, 5)] * 3, objective_function=objective,
                    is_minimize=is_minimize, max_iterations=0, seed=8)
    colony = algo.colonies[0]
    algo._queen_phase(colony)
    assert colony.current_sigma < colony.sigma0


def test_invalid_budget_and_configuration():
    with pytest.raises(ValueError, match="budget"):
        MultiColonyQueenABC(num_bees=5, num_colonies=4, bounds=[(-1, 1)],
                            objective_function=RecordingSphere(), max_evaluations=19)
    with pytest.raises(ValueError, match="bounds"):
        QueenABC(num_bees=5, bounds=[(1, 1)], objective_function=RecordingSphere())
    with pytest.raises(ValueError, match="beta"):
        HybridQueenMultiColonyABCFPA(num_bees=5, bounds=[(-1, 1)],
                                     objective_function=RecordingSphere(), beta=2)
