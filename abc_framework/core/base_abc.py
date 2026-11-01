"""
Base ABC algorithm implementation
"""
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple
from .population import BudgetExhausted, Population
from .utils import (as_generator, infer_minimize, roulette_wheel_selection,
                    validate_run_settings)


class BaseABC(ABC):
    """
    Abstract base class for ABC algorithms.

    The run stops after ``max_iterations`` cycles or, when ``max_evaluations``
    is set, as soon as that many objective evaluations have been spent,
    whichever comes first. Comparisons between variants should fix
    ``max_evaluations``: variants with local search spend more evaluations
    per cycle, so equal iteration counts are not equal budgets.
    """

    def __init__(self,
                 num_bees: int,
                 bounds: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 max_iterations: Optional[int] = 100,
                 limit: int = 20,
                 is_minimize: Optional[bool] = None,
                 seed=None,
                 max_evaluations: Optional[int] = None):
        """
        Initialize the ABC algorithm.

        Args:
            num_bees: Number of food sources (employed bees = onlooker bees)
            bounds: Parameter bounds for each dimension
            objective_function: Function to optimize
            max_iterations: Maximum number of cycles (None: run to the budget)
            limit: Trial limit for scout phase
            is_minimize: Direction; None reads ``objective_function.is_minimize``
                and otherwise minimizes
            seed: Integer seed or numpy Generator for reproducible runs
            max_evaluations: Hard budget of objective evaluations
        """
        bounds = validate_run_settings(num_bees, bounds, objective_function, max_iterations,
                                       max_evaluations, limit)
        self.num_bees = num_bees
        self.bounds = bounds
        self.objective_function = objective_function
        self.max_iterations = max_iterations
        self.max_evaluations = max_evaluations
        self.limit = limit
        self.is_minimize = infer_minimize(objective_function, is_minimize)
        self.dimensions = len(bounds)
        self.rng = as_generator(seed)

        self.population = Population(num_bees, bounds, objective_function, self.is_minimize,
                                     rng=self.rng, max_evaluations=max_evaluations)

        self.convergence_history = []
        self.best_fitness_history = []
        self.evaluation_history = []
        self.iteration = 0

    @property
    def evaluations(self) -> int:
        """Objective evaluations spent so far, including initialization."""
        return self.population.evaluations

    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Run the optimization algorithm.

        Returns:
            Tuple of (best_solution, best_objective_value): a copy of the best
            solution ever evaluated, and its objective as a Python float
        """
        self.convergence_history = []
        self.best_fitness_history = []
        self.evaluation_history = []
        cycle = 0
        while self.max_iterations is None or cycle < self.max_iterations:
            self.iteration = cycle
            try:
                self._employed_bee_phase()
                self._onlooker_bee_phase()
                self._scout_bee_phase()
                self._post_iteration_processing()
            except BudgetExhausted:
                self._record_history()
                break
            self._record_history()
            cycle += 1
        return self.population.best_solution.copy(), float(self.population.best_objective)

    def _record_history(self):
        self.convergence_history.append(self.population.best_objective)
        self.best_fitness_history.append(self.population.best_fitness)
        self.evaluation_history.append(self.population.evaluations)

    def _search(self, index: int):
        """Neighbour move, optional refinement, greedy replacement."""
        candidate = self.population.get_neighbor_solution(index)
        objective, _ = self.population.evaluate_solution(candidate)
        candidate, objective = self._enhance_solution(candidate, objective, index)
        self.population.update_solution(index, candidate, objective)

    def _employed_bee_phase(self):
        """Employed bee phase - explore the neighbourhood of each source."""
        for i in range(self.num_bees):
            self._search(i)

    def _onlooker_bee_phase(self):
        """Onlooker bee phase - fitness-proportional selection, then search."""
        for _ in range(self.num_bees):
            selected = roulette_wheel_selection(self.population.fitness_values, self.rng)
            self._search(selected)

    def _scout_bee_phase(self):
        """Scout bee phase - replace an exhausted source."""
        self.population.scout_search(self.limit)

    @abstractmethod
    def _enhance_solution(self, solution: np.ndarray, objective: float,
                          index: int) -> Tuple[np.ndarray, float]:
        """
        Optional refinement of an evaluated candidate.

        Args:
            solution: Candidate solution
            objective: Its objective value
            index: Index of the food source it was generated from

        Returns:
            Tuple of (solution, objective_value)
        """

    def _post_iteration_processing(self):
        """Hook run at the end of each cycle."""

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get optimization statistics.

        Returns:
            Dictionary with optimization statistics
        """
        stats = self.population.get_statistics()
        stats.update({
            'iterations_completed': len(self.convergence_history),
            'convergence_history': list(self.convergence_history),
            'best_fitness_history': list(self.best_fitness_history),
            'evaluation_history': list(self.evaluation_history),
        })
        return stats


class StandardABC(BaseABC):
    """
    Standard ABC algorithm (Karaboga, 2005) without enhancements.
    """

    def _enhance_solution(self, solution: np.ndarray, objective: float,
                          index: int) -> Tuple[np.ndarray, float]:
        """No enhancement for standard ABC."""
        return solution, objective
