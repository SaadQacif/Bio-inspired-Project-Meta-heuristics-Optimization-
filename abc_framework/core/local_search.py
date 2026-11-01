"""
Local search methods for ABC optimization
"""
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from .utils import as_generator, clamp_solution_to_bounds, is_better


class SimulatedAnnealing:
    """
    Simulated Annealing local search for solution refinement.

    It works on the objective itself. A worsening move of size ``delta`` is
    accepted with probability ``exp(-delta / T)``, where the temperature is
    relative to the current objective magnitude:
    ``T = initial_temperature * cooling_rate**k * max(|f(x)|, 1e-12)``.
    Every SA step costs exactly one objective evaluation.
    """

    def __init__(self,
                 max_iters: int = 10,
                 initial_temperature: float = 0.5,
                 cooling_rate: float = 0.95,
                 perturbation_scale: float = 0.02):
        """
        Initialize SA parameters.

        Args:
            max_iters: Number of SA steps (objective evaluations) per call
            initial_temperature: Initial temperature, relative to |f(x)|
            cooling_rate: Geometric cooling factor per step
            perturbation_scale: Gaussian step size as a fraction of each range
        """
        self.max_iters = max_iters
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.perturbation_scale = perturbation_scale

    def optimize(self,
                 initial_solution: np.ndarray,
                 objective_function: Callable[[np.ndarray], float],
                 bounds: List[Tuple[float, float]],
                 initial_objective: Optional[float] = None,
                 is_minimize: bool = True,
                 rng=None) -> Tuple[np.ndarray, float]:
        """
        Perform simulated annealing.

        Args:
            initial_solution: Starting solution
            objective_function: Objective to optimize
            bounds: Parameter bounds
            initial_objective: Objective of the start point, if already known
            is_minimize: Optimization direction
            rng: Seed or Generator

        Returns:
            Tuple of (best_solution, best_objective); never worse than the start
        """
        rng = as_generator(rng)
        sign = 1.0 if is_minimize else -1.0
        current = np.copy(initial_solution)
        current_obj = objective_function(current) if initial_objective is None else initial_objective
        best, best_obj = np.copy(current), current_obj
        relative_temperature = self.initial_temperature

        for _ in range(self.max_iters):
            neighbor = self._generate_neighbor(current, bounds, rng)
            neighbor_obj = objective_function(neighbor)
            worsening = sign * (neighbor_obj - current_obj)
            temperature = relative_temperature * max(abs(current_obj), 1e-12)
            if worsening <= 0 or (np.isfinite(worsening) and temperature > 0
                                  and rng.random() < np.exp(-worsening / temperature)):
                current, current_obj = neighbor, neighbor_obj
                if is_better(current_obj, best_obj, is_minimize):
                    best, best_obj = np.copy(current), current_obj
            relative_temperature *= self.cooling_rate

        return best, best_obj

    def _generate_neighbor(self, solution: np.ndarray, bounds: List[Tuple[float, float]],
                           rng: np.random.Generator) -> np.ndarray:
        """Gaussian perturbation of 1-3 random dimensions, clamped to bounds."""
        neighbor = np.copy(solution)
        num_perturb = int(rng.integers(1, min(3, len(solution)) + 1))
        for dim in rng.choice(len(solution), size=num_perturb, replace=False):
            low, high = bounds[dim]
            neighbor[dim] += rng.normal(0.0, self.perturbation_scale * (high - low))
        return clamp_solution_to_bounds(neighbor, bounds)


class PopulationBasedSA:
    """
    Population-Based Simulated Annealing (PBSA) refinement.

    The top ``elite_percentage`` of sources are refined in place with SA. The
    result is never worse than the elite it started from, and no duplicate
    sources are created.
    """

    def __init__(self,
                 elite_percentage: float = 0.2,
                 sa_params: Optional[Dict[str, Any]] = None):
        """
        Initialize PBSA parameters.

        Args:
            elite_percentage: Fraction of the population to refine
            sa_params: Parameters for SA refinement
        """
        self.elite_percentage = elite_percentage
        default_sa_params = {
            'max_iters': 15,
            'initial_temperature': 0.3,
            'cooling_rate': 0.9,
            'perturbation_scale': 0.01
        }
        if sa_params:
            default_sa_params.update(sa_params)
        self.sa = SimulatedAnnealing(**default_sa_params)

    def refine_population(self,
                          population: Sequence[np.ndarray],
                          objective_values: Sequence[float],
                          objective_function: Callable[[np.ndarray], float],
                          bounds: List[Tuple[float, float]],
                          is_minimize: bool = True,
                          rng=None) -> Tuple[List[np.ndarray], List[float]]:
        """
        Refine the elite sources.

        Args:
            population: Solution vectors
            objective_values: Their (already known) objective values
            objective_function: Objective to optimize
            bounds: Parameter bounds
            is_minimize: Optimization direction
            rng: Seed or Generator

        Returns:
            Tuple of (new_population, new_objective_values)
        """
        rng = as_generator(rng)
        new_population = [np.copy(solution) for solution in population]
        new_objectives = list(objective_values)
        elite_size = max(1, int(self.elite_percentage * len(population)))
        order = np.argsort(new_objectives)
        elites = order[:elite_size] if is_minimize else order[::-1][:elite_size]
        for idx in elites:
            new_population[idx], new_objectives[idx] = self.sa.optimize(
                new_population[idx], objective_function, bounds,
                initial_objective=new_objectives[idx], is_minimize=is_minimize, rng=rng)
        return new_population, new_objectives


class LocalSearchManager:
    """
    Manager for coordinating different local search methods.
    """

    def __init__(self):
        self.sa = None
        self.pbsa = None
        self.sa_calls = 0
        self.pbsa_calls = 0

    def setup_sa(self, sa_params: Dict[str, Any]):
        """Setup Simulated Annealing."""
        self.sa = SimulatedAnnealing(**sa_params)

    def setup_pbsa(self, pbsa_params: Dict[str, Any]):
        """Setup Population-Based SA."""
        self.pbsa = PopulationBasedSA(**pbsa_params)

    def apply_sa(self, solution, objective_function, bounds, initial_objective=None,
                 is_minimize=True, rng=None) -> Tuple[np.ndarray, float]:
        """Apply SA to a single solution."""
        if self.sa is None:
            return solution, initial_objective
        self.sa_calls += 1
        return self.sa.optimize(solution, objective_function, bounds,
                                initial_objective=initial_objective, is_minimize=is_minimize, rng=rng)

    def apply_pbsa(self, population, objective_values, objective_function, bounds,
                   is_minimize=True, rng=None) -> Tuple[List[np.ndarray], List[float]]:
        """Apply PBSA to a population."""
        if self.pbsa is None:
            return list(population), list(objective_values)
        self.pbsa_calls += 1
        return self.pbsa.refine_population(population, objective_values, objective_function,
                                           bounds, is_minimize=is_minimize, rng=rng)

    def get_statistics(self) -> Dict[str, int]:
        """Get local search statistics."""
        return {
            'sa_calls': self.sa_calls,
            'pbsa_calls': self.pbsa_calls
        }
