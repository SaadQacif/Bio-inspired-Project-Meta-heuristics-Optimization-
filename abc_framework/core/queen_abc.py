"""Budgeted, reproducible queen and multi-colony ABC variants.

The operators follow ``notebook/0-beeswarm.ipynb`` (``QueenBeeColony``,
``MultiColonyQueenABC`` and ``HybridQueenMultiColonyABCFPA``). This
implementation makes the evaluation budget global across islands and keeps
the best *evaluated* objective even when a scout or migration replaces its
population member.

Deliberate differences from the notebook, each kept as small as possible:

* The queen of a colony is its best-ever evaluated solution, as in the
  notebook, held in ``Population.best_solution``.
* Queen adaptation uses the direction-aware advantage of the queen over the
  colony mean, so maximization adapts the same way as minimization (the
  notebook formula assumes minimization). The advantage is clipped to
  [-5, 5] and the offspring count to the colony size.
* Migration keeps the notebook's structure (each destination receives
  ``max(1, round(M_max * w_c))`` migrants drawn uniformly from the other
  colonies' elites), but ``w_c`` comes from colony *ranks* instead of
  ``1 / (f + 1e-10)``, which is undefined or negative for objectives <= 0.
* Global pollination is written ``x + s * L * (g - x)`` as in Yang (2012).
  The notebook wrote ``x + s * L * (x - g)``; because each component of the
  Mantegna step ``L`` is symmetric about zero and independent, both forms
  give identically distributed candidates, so this changes no behaviour in
  distribution. It does mean the colony's current best never moves under
  global pollination (``x = g`` gives a zero step).
* The notebook's ``top_k`` argument had no effect (it always mutated the
  single best member) and is not exposed.
"""

from dataclasses import dataclass, field
from math import gamma, sin, pi
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .population import BudgetExhausted, Population
from .utils import (as_generator, clamp_solution_to_bounds, infer_minimize,
                    is_better, roulette_wheel_selection, validate_run_settings)


@dataclass
class _Colony:
    population: Population
    sigma0: float
    offspring0: int
    pollination_probability: float
    current_sigma: float = 0.0
    current_offspring: int = 0
    queen_history: List[float] = field(default_factory=list)


class _QueenIslands:
    """Shared implementation for single- and multi-colony queen ABC.

    ``max_evaluations`` is shared across *all* colonies. An objective call in
    initialization, ABC search, FPA, queen offspring, scouts, or stagnation
    repair costs one evaluation; migration copies already evaluated solutions.
    """

    def __init__(
        self, num_bees: int, bounds: Sequence[Tuple[float, float]],
        objective_function: Callable[[np.ndarray], float], *,
        num_colonies: int = 1, max_iterations: Optional[int] = 100,
        max_evaluations: Optional[int] = None, limit: int = 20,
        is_minimize: Optional[bool] = None, seed=None,
        sigma0_range: Tuple[float, float] = (0.05, 0.2),
        M0_range: Tuple[int, int] = (2, 5), lambda_: float = 2.0,
        kappa: float = 0.5, T_q: int = 10, epsilon_q: float = 1e-6,
        T_exchange: int = 20, elite_size: int = 3, M_max: int = 5,
        p: float = 0.0, beta: float = 1.5, levy_scale: float = 0.01,
    ):
        if num_colonies < 1:
            raise ValueError("need at least one colony")
        self.bounds = validate_run_settings(num_bees, bounds, objective_function,
                                            max_iterations, max_evaluations, limit,
                                            num_colonies=num_colonies)
        if T_q < 1 or T_exchange < 1 or elite_size < 1 or M_max < 1:
            raise ValueError("T_q, T_exchange, elite_size and M_max must be positive")
        if not 0 <= p <= 1 or not 1 < beta < 2 or levy_scale < 0:
            raise ValueError("require 0 <= p <= 1, 1 < beta < 2, levy_scale >= 0")
        if (sigma0_range[0] < 0 or sigma0_range[1] < sigma0_range[0]
                or M0_range[0] < 1 or M0_range[1] < M0_range[0]
                or lambda_ < 0 or kappa < 0 or epsilon_q < 0):
            raise ValueError("invalid queen adaptation parameters")

        self.num_bees = num_bees
        self.num_colonies = num_colonies
        self.objective_function = objective_function
        self.is_minimize = infer_minimize(objective_function, is_minimize)
        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations
        self.limit = limit
        self.lambda_ = lambda_
        self.kappa = kappa
        self.T_q = T_q
        self.epsilon_q = epsilon_q
        self.T_exchange = T_exchange
        self.elite_size = min(elite_size, num_bees)
        self.M_max = M_max
        self.p = p
        self.beta = beta
        self.levy_scale = levy_scale
        self.rng = as_generator(seed)
        self.evaluations = 0
        self.iteration = 0
        self.convergence_history: List[float] = []
        self.evaluation_history: List[int] = []
        self.colony_best_history: List[List[float]] = [[] for _ in range(num_colonies)]
        self.migration_events: List[dict] = []
        self.pollination_moves = 0
        self.queen_offspring_evaluated = 0
        self.queen_replacements = 0
        self.best_solution = None
        self.best_objective = np.inf if self.is_minimize else -np.inf

        numerator = gamma(1 + beta) * sin(pi * beta / 2)
        denominator = gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
        self._levy_sigma = (numerator / denominator) ** (1 / beta)
        self.colonies: List[_Colony] = []
        for c in range(num_colonies):
            fraction = c / max(1, num_colonies - 1)
            sigma0 = sigma0_range[0] + fraction * (sigma0_range[1] - sigma0_range[0])
            offspring0 = int(M0_range[0] + fraction * (M0_range[1] - M0_range[0]))
            # Notebook: p_c = p + (c - C/2) * 0.05 / C (it clipped to [0.1, 0.4];
            # here only to a valid probability).
            colony_p = float(np.clip(p + (c - num_colonies / 2) * 0.05 / num_colonies,
                                      0, 1)) if p else 0.0
            pop = Population(num_bees, self.bounds, self._evaluate, self.is_minimize,
                             rng=self.rng)
            self.colonies.append(_Colony(pop, sigma0, offspring0, colony_p,
                                         current_sigma=sigma0, current_offspring=offspring0,
                                         queen_history=[pop.best_objective]))
        self._refresh_best()

    def _check_budget(self):
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted

    def _evaluate(self, solution: np.ndarray) -> float:
        self._check_budget()
        self.evaluations += 1
        return float(self.objective_function(solution))

    def _refresh_best(self):
        for colony in self.colonies:
            pop = colony.population
            if self.best_solution is None or is_better(pop.best_objective, self.best_objective,
                                                       self.is_minimize):
                self.best_solution = pop.best_solution.copy()
                self.best_objective = pop.best_objective

    def _levy_step(self) -> np.ndarray:
        u = self.rng.normal(0, self._levy_sigma, len(self.bounds))
        v = self.rng.normal(0, 1, len(self.bounds))
        steps = u / np.maximum(np.abs(v), np.finfo(float).tiny) ** (1 / self.beta)
        return np.clip(np.nan_to_num(steps, nan=0.0, posinf=1e6, neginf=-1e6),
                       -1e6, 1e6)

    def _candidate(self, colony: _Colony, index: int) -> np.ndarray:
        pop = colony.population
        if self.rng.random() >= colony.pollination_probability:
            return pop.get_neighbor_solution(index)
        self.pollination_moves += 1
        # Yang's global pollination x + s * L * (g - x); equal in distribution
        # to the notebook's x + s * L * (x - g) because L is symmetric.
        candidate = pop.solutions[index] + self.levy_scale * self._levy_step() * (
            self.best_solution - pop.solutions[index])
        return clamp_solution_to_bounds(candidate, self.bounds)

    def _search(self, colony: _Colony, index: int):
        self._check_budget()
        pop = colony.population
        candidate = self._candidate(colony, index)
        objective, _ = pop.evaluate_solution(candidate)
        pop.update_solution(index, candidate, objective)
        self._refresh_best()

    def _queen_phase(self, colony: _Colony):
        pop = colony.population
        order = np.argsort(pop.objective_values)
        if not self.is_minimize:
            order = order[::-1]
        # The queen is the colony's best-ever solution, which a scout may
        # already have removed from the population.
        queen = pop.best_solution.copy()
        queen_value = float(pop.best_objective)
        mean = float(np.mean(pop.objective_values))
        advantage = (mean - queen_value) if self.is_minimize else (queen_value - mean)
        delta = (float(np.clip(advantage / max(abs(mean), 1e-12), -5, 5))
                 if np.isfinite(advantage) and np.isfinite(mean) else 0.0)
        colony.current_sigma = colony.sigma0 * np.exp(-self.lambda_ * delta)
        colony.current_offspring = min(self.num_bees, max(1, int(np.floor(
            colony.offspring0 * (1 + self.kappa * delta)))))

        offspring = []
        for _ in range(colony.current_offspring):
            self._check_budget()
            r1, r2 = self.rng.choice(self.num_bees, size=2, replace=False)
            eta = self.rng.random()
            candidate = queen + eta * (pop.solutions[r1] - pop.solutions[r2])
            candidate += self.rng.normal(0, colony.current_sigma, len(self.bounds))
            candidate = clamp_solution_to_bounds(candidate, self.bounds)
            value, _ = pop.evaluate_solution(candidate)
            offspring.append((candidate, value))
            self.queen_offspring_evaluated += 1
            self._refresh_best()
        offspring.sort(key=lambda item: item[1], reverse=not self.is_minimize)
        worst_first = order[::-1]
        new_solutions = pop.get_population_copy()
        new_values = list(pop.objective_values)
        for index, (candidate, value) in zip(worst_first, offspring):
            if is_better(value, new_values[index], self.is_minimize):
                new_solutions[index] = candidate
                new_values[index] = value
        pop.replace_population(new_solutions, new_values)

    def _stagnation_phase(self, colony: _Colony, cycle: int):
        if cycle % self.T_q or len(colony.queen_history) < self.T_q:
            return
        previous = colony.queen_history[-self.T_q]
        current = colony.population.best_objective
        improvement = (previous - current if self.is_minimize
                       else current - previous)
        if improvement >= self.epsilon_q:
            return
        # Queen replacement: mutate the best current member with 2 * sigma0.
        # As in the notebook, the mutant becomes the queen only if it beats
        # the queen (evaluate_solution updates the best-ever record), and
        # the population itself is left unchanged.
        self._check_budget()
        pop = colony.population
        source = int(np.argmin(pop.objective_values) if self.is_minimize
                     else np.argmax(pop.objective_values))
        candidate = clamp_solution_to_bounds(
            pop.solutions[source] + self.rng.normal(0, colony.sigma0 * 2, len(self.bounds)),
            self.bounds)
        pop.evaluate_solution(candidate)
        self.queen_replacements += 1
        self._refresh_best()

    def _colony_step(self, colony: _Colony, cycle: int):
        pop = colony.population
        for i in range(self.num_bees):
            self._search(colony, i)
        for _ in range(self.num_bees):
            selected = roulette_wheel_selection(pop.fitness_values, self.rng)
            self._search(colony, selected)
        if np.max(pop.trials) >= self.limit:
            self._check_budget()
            pop.scout_search(self.limit)
            self._refresh_best()
        self._queen_phase(colony)
        self._stagnation_phase(colony, cycle)
        colony.queen_history.append(pop.best_objective)

    def _migrate(self, cycle: int):
        if self.num_colonies == 1 or cycle % self.T_exchange:
            return
        elites = []
        for source, colony in enumerate(self.colonies):
            values = colony.population.objective_values
            order = np.argsort(values)
            if not self.is_minimize:
                order = order[::-1]
            for index in order[:self.elite_size]:
                elites.append((source, colony.population.solutions[index].copy(),
                               float(values[index])))
        weights = self._migration_weights()
        migrants = np.maximum(np.round(self.M_max * weights).astype(int), 1)
        accepted = 0
        for destination, colony in enumerate(self.colonies):
            candidates = [e for e in elites if e[0] != destination]
            count = min(int(migrants[destination]), len(candidates), self.num_bees)
            chosen = self.rng.choice(len(candidates), size=count, replace=False)
            pop = colony.population
            solutions = pop.get_population_copy()
            values = list(pop.objective_values)
            worst = np.argsort(values)
            if self.is_minimize:
                worst = worst[::-1]
            for index, candidate_index in zip(worst, chosen):
                _, solution, value = candidates[candidate_index]
                if is_better(value, values[index], self.is_minimize):
                    solutions[index] = solution.copy()
                    values[index] = value
                    accepted += 1
            pop.replace_population(solutions, values)
            pop.update_best()
        self._refresh_best()
        self.migration_events.append({"iteration": cycle, "accepted": accepted,
                                      "migrants_per_colony": migrants.tolist(),
                                      "weights": weights.tolist()})

    def _migration_weights(self) -> np.ndarray:
        """Normalized colony weights; the colony with the best queen weighs most.

        The notebook used w_c proportional to 1 / f_Q (minimization) or f_Q
        (maximization), which is undefined or negative when queen objectives
        are zero or negative. Rank weights C, C-1, ..., 1 keep its ordering
        and are valid for any objective values.
        """
        queens = np.array([colony.population.best_objective for colony in self.colonies])
        order = np.argsort(queens, kind="stable")
        if not self.is_minimize:
            order = order[::-1]
        weights = np.empty(self.num_colonies, dtype=float)
        weights[order] = np.arange(self.num_colonies, 0, -1, dtype=float)
        return weights / weights.sum()

    def _record(self):
        self._refresh_best()
        self.convergence_history.append(self.best_objective)
        self.evaluation_history.append(self.evaluations)
        for history, colony in zip(self.colony_best_history, self.colonies):
            history.append(colony.population.best_objective)

    def optimize(self) -> Tuple[np.ndarray, float]:
        """Return the best solution and objective seen within the budget."""
        cycle = 0
        while self.max_iterations is None or cycle < self.max_iterations:
            self.iteration = cycle
            try:
                for colony in self.colonies:
                    self._colony_step(colony, cycle + 1)
                self._migrate(cycle + 1)
            except BudgetExhausted:
                self._record()
                break
            self._record()
            cycle += 1
        return self.best_solution.copy(), float(self.best_objective)

    def get_statistics(self) -> dict:
        """Return evaluation, convergence and operator diagnostics."""
        return {
            "best_objective": self.best_objective,
            "evaluations": self.evaluations,
            "iterations_completed": len(self.convergence_history),
            "convergence_history": list(self.convergence_history),
            "evaluation_history": list(self.evaluation_history),
            "colony_best_history": [list(h) for h in self.colony_best_history],
            "migration_events": list(self.migration_events),
            "queen_offspring_evaluated": self.queen_offspring_evaluated,
            "queen_replacements": self.queen_replacements,
            "pollination_moves": self.pollination_moves,
        }


class QueenABC(_QueenIslands):
    """One queen-guided ABC colony, without migration or FPA moves.

    ``sigma0`` and ``M0`` default to the notebook's ``QueenBeeColony`` values.
    """

    def __init__(self, num_bees, bounds, objective_function, *, sigma0=0.1, M0=2,
                 **kwargs):
        super().__init__(num_bees, bounds, objective_function, num_colonies=1,
                         p=0.0, sigma0_range=(sigma0, sigma0), M0_range=(M0, M0),
                         **kwargs)


class MultiColonyQueenABC(_QueenIslands):
    """Queen-guided ABC islands with rank-weighted elite migration."""

    def __init__(self, num_bees, bounds, objective_function, *, num_colonies=4, **kwargs):
        if num_colonies < 2:
            raise ValueError("MultiColonyQueenABC requires at least two colonies")
        super().__init__(num_bees, bounds, objective_function, num_colonies=num_colonies,
                         p=0.0, **kwargs)


class HybridQueenMultiColonyABCFPA(_QueenIslands):
    """Multi-colony queen ABC with the notebook's Lévy-flight FPA operator."""

    def __init__(self, num_bees, bounds, objective_function, *, num_colonies=4,
                 p=0.2, **kwargs):
        if num_colonies < 2:
            raise ValueError("the hybrid requires at least two colonies")
        super().__init__(num_bees, bounds, objective_function, num_colonies=num_colonies,
                         p=p, **kwargs)
