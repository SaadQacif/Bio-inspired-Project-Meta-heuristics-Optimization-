"""
Population management for ABC optimization
"""
import numpy as np
from typing import Callable, List, Optional, Sequence, Tuple
from .utils import as_generator, calculate_fitness, generate_random_solution, is_better


class BudgetExhausted(Exception):
    """Raised when the objective-evaluation budget is used up."""


class Population:
    """
    Manages the bee population for ABC optimization.

    Every call to the objective goes through :meth:`evaluate_solution`, which
    counts evaluations and enforces ``max_evaluations`` exactly. The best
    solution is the best ever evaluated, so it can never be lost.
    """

    def __init__(self,
                 size: int,
                 bounds: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 is_minimize: bool = True,
                 rng=None,
                 max_evaluations: Optional[int] = None):
        """
        Initialize the population.

        Args:
            size: Population size (at least 2, so every bee has a partner)
            bounds: Parameter bounds for each dimension
            objective_function: Function to optimize
            is_minimize: Whether this is a minimization problem
            rng: Seed or numpy Generator
            max_evaluations: Optional hard budget of objective evaluations
        """
        if size < 2:
            raise ValueError("population size must be at least 2")
        if max_evaluations is not None and max_evaluations < size:
            raise ValueError("max_evaluations must cover the initial population")
        self.size = size
        self.bounds = bounds
        self.dimensions = len(bounds)
        self.objective_function = objective_function
        self.is_minimize = is_minimize
        self.rng = as_generator(rng)
        self.max_evaluations = max_evaluations
        self.evaluations = 0

        self.solutions = np.zeros((size, self.dimensions))
        self.objective_values = np.zeros(size)
        self.fitness_values = np.zeros(size)
        self.trials = np.zeros(size)

        self.best_solution = None
        self.best_objective = np.inf if is_minimize else -np.inf
        self.best_fitness = calculate_fitness(self.best_objective, is_minimize)

        for i in range(size):
            solution = generate_random_solution(bounds, self.rng)
            objective_value, _ = self.evaluate_solution(solution)
            self._set(i, solution, objective_value)

    def _set(self, index: int, solution: np.ndarray, objective_value: float):
        self.solutions[index] = solution
        self.objective_values[index] = objective_value
        self.fitness_values[index] = calculate_fitness(objective_value, self.is_minimize)
        self.trials[index] = 0

    def _record(self, solution: np.ndarray, objective_value: float):
        if self.best_solution is None or is_better(objective_value, self.best_objective, self.is_minimize):
            self.best_solution = np.array(solution, dtype=float, copy=True)
            self.best_objective = objective_value
            self.best_fitness = calculate_fitness(objective_value, self.is_minimize)

    def remaining_evaluations(self) -> float:
        """Evaluations left in the budget (infinity when unbounded)."""
        if self.max_evaluations is None:
            return np.inf
        return self.max_evaluations - self.evaluations

    def update_best(self):
        """Fold the current population into the best-so-far record."""
        for i in range(self.size):
            self._record(self.solutions[i], self.objective_values[i])

    def evaluate_solution(self, solution: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate a solution, counting it against the budget.

        Args:
            solution: Solution to evaluate

        Returns:
            Tuple of (objective_value, fitness_value)

        Raises:
            BudgetExhausted: if the evaluation budget is already used up
        """
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        self.evaluations += 1
        objective_value = float(self.objective_function(solution))
        if np.isnan(objective_value):
            objective_value = np.inf if self.is_minimize else -np.inf
        self._record(solution, objective_value)
        return objective_value, calculate_fitness(objective_value, self.is_minimize)

    def update_solution(self, index: int, new_solution: np.ndarray, objective_value: Optional[float] = None):
        """
        Greedy replacement of one food source.

        Args:
            index: Index of solution to update
            new_solution: Candidate solution vector
            objective_value: Candidate objective if already evaluated
        """
        if objective_value is None:
            objective_value, _ = self.evaluate_solution(new_solution)
        if is_better(objective_value, self.objective_values[index], self.is_minimize):
            self._set(index, new_solution, objective_value)
        else:
            self.trials[index] += 1

    def scout_search(self, limit: int):
        """
        Replace the most exhausted source once it reaches the trial limit.

        Args:
            limit: Maximum number of trials before abandoning a source
        """
        index = int(np.argmax(self.trials))
        if self.trials[index] >= limit:
            solution = generate_random_solution(self.bounds, self.rng)
            objective_value, _ = self.evaluate_solution(solution)
            self._set(index, solution, objective_value)

    def get_neighbor_solution(self, index: int, phi_scale: float = 1.0,
                              partner_index: Optional[int] = None) -> np.ndarray:
        """
        Standard ABC move: v_ij = x_ij + phi (x_ij - x_kj) in one random dimension.

        Args:
            index: Index of the current solution
            phi_scale: Multiplier on phi ~ U(-1, 1)
            partner_index: Partner k (random, different from index, if None)

        Returns:
            Neighbor solution
        """
        dimension = int(self.rng.integers(self.dimensions))
        if partner_index is None:
            partner_index = int(self.rng.integers(self.size - 1))
            if partner_index >= index:
                partner_index += 1
        phi = phi_scale * self.rng.uniform(-1.0, 1.0)
        new_solution = np.copy(self.solutions[index])
        new_solution[dimension] += phi * (new_solution[dimension] - self.solutions[partner_index, dimension])
        low, high = self.bounds[dimension]
        new_solution[dimension] = min(max(new_solution[dimension], low), high)
        return new_solution

    def get_population_copy(self) -> List[np.ndarray]:
        """Return a copy of the current solutions as a list."""
        return [np.copy(solution) for solution in self.solutions]

    def replace_population(self, new_population: Sequence[np.ndarray],
                           objective_values: Optional[Sequence[float]] = None):
        """
        Overwrite solutions; evaluates only when objective values are not given.

        Args:
            new_population: New solution vectors
            objective_values: Their objective values, if already known
        """
        for i, solution in enumerate(new_population[:self.size]):
            if objective_values is None:
                objective_value, _ = self.evaluate_solution(solution)
            else:
                objective_value = objective_values[i]
            if not np.array_equal(solution, self.solutions[i]):
                self._set(i, solution, objective_value)

    def get_statistics(self) -> dict:
        """Return population statistics."""
        worst = np.argmax(self.objective_values) if self.is_minimize else np.argmin(self.objective_values)
        return {
            'best_objective': self.best_objective,
            'best_fitness': self.best_fitness,
            'mean_objective': float(np.mean(self.objective_values)),
            'std_objective': float(np.std(self.objective_values)),
            'mean_fitness': float(np.mean(self.fitness_values)),
            'worst_objective': float(self.objective_values[worst]),
            'evaluations': self.evaluations,
        }
