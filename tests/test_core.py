"""Tests for the ABC core: budgets, best-so-far tracking, seeding and refinement."""

import numpy as np
import pytest

from abc_framework import (
    EnhancedABC,
    HybridABC_SA,
    Population,
    RLABC,
    StandardABC,
    get_benchmark_bounds,
    rastrigin_function,
    sphere_function,
)
from abc_framework.core.local_search import PopulationBasedSA, SimulatedAnnealing

ALGORITHMS = {
    "standard": lambda **kw: StandardABC(**kw),
    "sa": lambda **kw: EnhancedABC(use_sa=True, use_pbsa=False, **kw),
    "sa_pbsa": lambda **kw: EnhancedABC(use_sa=True, use_pbsa=True, pbsa_interval=5, **kw),
    "rl": lambda **kw: RLABC(**kw),
}


class CountingObjective:
    """Sphere function that records how often it is called."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return float(np.sum(x ** 2))


@pytest.mark.parametrize("name", ALGORITHMS)
def test_budget_is_exact_and_matches_true_call_count(name):
    objective = CountingObjective()
    algo = ALGORITHMS[name](num_bees=10, bounds=[(-5, 5)] * 4, objective_function=objective,
                            max_iterations=None, max_evaluations=777, seed=0)
    algo.optimize()
    assert objective.calls == algo.evaluations == 777
    assert algo.evaluation_history[-1] == 777


@pytest.mark.parametrize("name", ALGORITHMS)
def test_best_is_monotone_and_equals_minimum_ever_evaluated(name):
    seen = []

    def objective(x):
        value = rastrigin_function(x)
        seen.append(value)
        return value

    algo = ALGORITHMS[name](num_bees=8, bounds=get_benchmark_bounds("rastrigin", 3),
                            objective_function=objective, max_iterations=40, seed=1)
    _, best = algo.optimize()
    assert best == min(seen)
    history = np.asarray(algo.convergence_history)
    assert np.all(np.diff(history) <= 0)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_same_seed_reproduces_the_run(name):
    runs = []
    for _ in range(2):
        algo = ALGORITHMS[name](num_bees=8, bounds=[(-5, 5)] * 3, objective_function=sphere_function,
                                max_iterations=None, max_evaluations=500, seed=42)
        solution, value = algo.optimize()
        runs.append((solution, value, algo.convergence_history))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    assert runs[0][1] == runs[1][1]
    assert runs[0][2] == runs[1][2]


def test_standard_abc_solves_low_dimensional_sphere():
    algo = StandardABC(num_bees=20, bounds=[(-5.12, 5.12)] * 5, objective_function=sphere_function,
                       max_iterations=None, max_evaluations=20_000, seed=3)
    _, best = algo.optimize()
    assert best < 1e-6


def test_maximization_direction_is_respected():
    def objective(x):
        return -float(np.sum((x - 1.0) ** 2))  # maximum 0 at x = 1

    algo = StandardABC(num_bees=15, bounds=[(-3, 3)] * 2, objective_function=objective,
                       is_minimize=False, max_iterations=None, max_evaluations=5000, seed=0)
    solution, best = algo.optimize()
    assert best > -1e-4
    np.testing.assert_allclose(solution, 1.0, atol=1e-2)


def test_direction_is_read_from_the_problem_when_not_given():
    class Maximize:
        is_minimize = False

        def __call__(self, x):
            return -float(np.sum(x ** 2))

    algo = StandardABC(num_bees=5, bounds=[(-1, 1)], objective_function=Maximize(), max_iterations=1, seed=0)
    assert algo.is_minimize is False


def test_greedy_selection_resolves_objectives_below_fitness_precision():
    # The fitness transform 1/(1+f) rounds every f below ~1e-16 to 1.0;
    # selection must still prefer the smaller objective.
    pop = Population(2, [(-1, 1)], lambda x: 1e-20, rng=0)
    pop.update_solution(0, np.array([0.0]), objective_value=1e-30)
    assert pop.objective_values[0] == 1e-30
    assert pop.trials[0] == 0


def test_replace_population_never_loses_the_best():
    pop = Population(4, [(-1, 1)], lambda x: float(x[0] ** 2), rng=0)
    best_solution, best_value = pop.best_solution.copy(), pop.best_objective
    pop.replace_population([np.array([0.9])] * 4, [0.81] * 4)
    assert pop.best_objective == best_value
    np.testing.assert_array_equal(pop.best_solution, best_solution)


def test_simulated_annealing_counts_one_evaluation_per_step_and_never_worsens():
    objective = CountingObjective()
    sa = SimulatedAnnealing(max_iters=25)
    start = np.array([1.0, -2.0, 0.5])
    solution, value = sa.optimize(start, objective, [(-5, 5)] * 3, initial_objective=objective(start), rng=0)
    assert objective.calls == 1 + 25
    assert value <= float(np.sum(start ** 2))
    assert value == pytest.approx(float(np.sum(solution ** 2)))


def test_pbsa_refines_elites_in_place_without_duplicates():
    rng = np.random.default_rng(0)
    population = [rng.uniform(-5, 5, 3) for _ in range(10)]
    values = [float(np.sum(p ** 2)) for p in population]
    pbsa = PopulationBasedSA(elite_percentage=0.3, sa_params={"max_iters": 10})
    new_population, new_values = pbsa.refine_population(population, values, sphere_function,
                                                        [(-5, 5)] * 3, rng=1)
    assert len({tuple(p) for p in new_population}) == len(new_population)
    assert all(new <= old for new, old in zip(new_values, values))
    elites = set(np.argsort(values)[:3])
    for i in set(range(10)) - elites:
        np.testing.assert_array_equal(new_population[i], population[i])


def test_rl_agent_receives_nonzero_rewards_and_learns():
    algo = RLABC(num_bees=10, bounds=[(-5, 5)] * 5, objective_function=sphere_function,
                 max_iterations=60, seed=0)
    algo.optimize()
    stats = algo.get_rl_statistics()
    assert stats["mean_reward"] > 0
    assert np.any(algo.rl_agent.q_table != 0)
    assert sum(stats["action_counts"]) == 60


def test_hybrid_compatibility_attributes_are_live():
    algo = HybridABC_SA(num_bees=6, num_parameters=2, parameter_ranges=[(-5, 5)] * 2,
                        objective_function=sphere_function, max_iterations=30, seed=0)
    algo.optimize()
    assert algo.best_objective == algo.population.best_objective
    assert algo.best_source is algo.population.best_solution
    assert algo.fitness_history == algo.convergence_history


def test_invalid_configurations_are_rejected():
    with pytest.raises(ValueError):
        StandardABC(num_bees=10, bounds=[(-1, 1)], objective_function=sphere_function,
                    max_iterations=None, max_evaluations=5)
    with pytest.raises(ValueError):
        StandardABC(num_bees=1, bounds=[(-1, 1)], objective_function=sphere_function)
    with pytest.raises(ValueError):
        StandardABC(num_bees=5, bounds=[(-1, 1)], objective_function=sphere_function,
                    max_iterations=None, max_evaluations=None)
