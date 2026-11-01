"""
Enhanced ABC algorithm with SA and PBSA
"""
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple
from .base_abc import BaseABC
from .local_search import LocalSearchManager


class EnhancedABC(BaseABC):
    """
    ABC with Simulated Annealing refinement of improving moves and periodic
    Population-Based SA (PBSA) refinement of the elite sources.

    Every SA step is an objective evaluation and counts against
    ``max_evaluations``, so this variant runs fewer cycles than standard ABC
    under the same budget.
    """

    def __init__(self,
                 num_bees: int,
                 bounds: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 max_iterations: Optional[int] = 100,
                 limit: int = 20,
                 is_minimize: Optional[bool] = None,
                 use_sa: bool = True,
                 sa_params: Optional[Dict[str, Any]] = None,
                 use_pbsa: bool = True,
                 pbsa_interval: int = 10,
                 pbsa_params: Optional[Dict[str, Any]] = None,
                 seed=None,
                 max_evaluations: Optional[int] = None):
        """
        Initialize the Enhanced ABC algorithm.

        Args:
            num_bees: Number of food sources
            bounds: Parameter bounds for each dimension
            objective_function: Function to optimize
            max_iterations: Maximum number of cycles
            limit: Trial limit for scout phase
            is_minimize: Direction (None: infer from the objective, else minimize)
            use_sa: Refine improving candidates with SA
            sa_params: Parameters for SA
            use_pbsa: Apply PBSA every ``pbsa_interval`` cycles
            pbsa_interval: Interval for PBSA application
            pbsa_params: Parameters for PBSA
            seed: Integer seed or numpy Generator
            max_evaluations: Hard budget of objective evaluations
        """
        if use_pbsa and (isinstance(pbsa_interval, bool) or pbsa_interval < 1):
            raise ValueError("pbsa_interval must be a positive integer")
        super().__init__(num_bees, bounds, objective_function, max_iterations, limit,
                         is_minimize, seed=seed, max_evaluations=max_evaluations)

        self.use_sa = use_sa
        self.use_pbsa = use_pbsa
        self.pbsa_interval = pbsa_interval
        self.local_search = LocalSearchManager()

        if use_sa:
            default_sa_params = {
                'max_iters': 10,
                'initial_temperature': 0.5,
                'cooling_rate': 0.95,
                'perturbation_scale': 0.02
            }
            if sa_params:
                default_sa_params.update(sa_params)
            self.local_search.setup_sa(default_sa_params)

        if use_pbsa:
            default_pbsa_params = {
                'elite_percentage': 0.2,
                'sa_params': {
                    'max_iters': 15,
                    'initial_temperature': 0.3,
                    'cooling_rate': 0.9,
                    'perturbation_scale': 0.01
                }
            }
            if pbsa_params:
                default_pbsa_params.update(pbsa_params)
            self.local_search.setup_pbsa(default_pbsa_params)

    def _objective(self, solution: np.ndarray) -> float:
        return self.population.evaluate_solution(solution)[0]

    def _enhance_solution(self, solution: np.ndarray, objective: float,
                          index: int) -> Tuple[np.ndarray, float]:
        """Refine the candidate with SA only when it already beats its source."""
        if not self.use_sa:
            return solution, objective
        if not self._improves(objective, index):
            return solution, objective
        return self.local_search.apply_sa(solution, self._objective, self.bounds,
                                          initial_objective=objective,
                                          is_minimize=self.is_minimize, rng=self.rng)

    def _improves(self, objective: float, index: int) -> bool:
        current = self.population.objective_values[index]
        return objective < current if self.is_minimize else objective > current

    def _post_iteration_processing(self):
        """Apply PBSA refinement every ``pbsa_interval`` cycles."""
        if self.use_pbsa and (self.iteration + 1) % self.pbsa_interval == 0:
            refined, objectives = self.local_search.apply_pbsa(
                self.population.get_population_copy(),
                list(self.population.objective_values),
                self._objective, self.bounds,
                is_minimize=self.is_minimize, rng=self.rng)
            self.population.replace_population(refined, objectives)

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get optimization statistics including local search info.

        Returns:
            Dictionary with optimization statistics
        """
        stats = super().get_statistics()
        stats.update(self.local_search.get_statistics())
        stats.update({
            'use_sa': self.use_sa,
            'use_pbsa': self.use_pbsa,
            'pbsa_interval': self.pbsa_interval
        })
        return stats


class HybridABC_SA(EnhancedABC):
    """
    Backward-compatible interface matching the notebook implementation.
    """

    def __init__(self,
                 num_bees: int,
                 num_parameters: int,
                 parameter_ranges: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 max_iterations: Optional[int] = 100,
                 limit: int = 20,
                 is_minimize: Optional[bool] = None,
                 use_sa: bool = True,
                 sa_params: Optional[Dict[str, Any]] = None,
                 use_pbsa: bool = True,
                 pbsa_interval: int = 10,
                 pbsa_params: Optional[Dict[str, Any]] = None,
                 seed=None,
                 max_evaluations: Optional[int] = None):
        """Initialize with the notebook's argument names."""
        if num_parameters != len(parameter_ranges):
            raise ValueError("num_parameters must equal len(parameter_ranges)")
        super().__init__(
            num_bees=num_bees,
            bounds=parameter_ranges,
            objective_function=objective_function,
            max_iterations=max_iterations,
            limit=limit,
            is_minimize=is_minimize,
            use_sa=use_sa,
            sa_params=sa_params,
            use_pbsa=use_pbsa,
            pbsa_interval=pbsa_interval,
            pbsa_params=pbsa_params,
            seed=seed,
            max_evaluations=max_evaluations
        )
        self.num_parameters = num_parameters
        self.parameter_ranges = parameter_ranges

    # Live views of the population, not snapshots taken at construction.
    food_sources = property(lambda self: self.population.solutions)
    objective_values = property(lambda self: self.population.objective_values)
    fitness_values = property(lambda self: self.population.fitness_values)
    trials = property(lambda self: self.population.trials)
    best_source = property(lambda self: self.population.best_solution)
    best_objective = property(lambda self: self.population.best_objective)
    fitness_history = property(lambda self: list(self.convergence_history))
    sa_calls = property(lambda self: self.local_search.sa_calls)
    pbsa_calls = property(lambda self: self.local_search.pbsa_calls)

    def fitness(self, solution: np.ndarray) -> float:
        """Fitness of a solution (counts as one objective evaluation)."""
        return self.population.evaluate_solution(solution)[1]
