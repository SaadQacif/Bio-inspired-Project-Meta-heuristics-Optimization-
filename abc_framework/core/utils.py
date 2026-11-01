"""
Utility functions for ABC optimization framework
"""
import numpy as np
from typing import List, Optional, Tuple


def as_generator(rng=None) -> np.random.Generator:
    """
    Return a NumPy Generator.

    Args:
        rng: None, an integer seed, or an existing Generator

    Returns:
        A numpy.random.Generator
    """
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def clamp_to_bounds(value: float, bounds: Tuple[float, float]) -> float:
    """
    Clamp a value to the specified bounds.

    Args:
        value: The value to clamp
        bounds: Tuple of (min_val, max_val)

    Returns:
        Clamped value within bounds
    """
    min_val, max_val = bounds
    return max(min(value, max_val), min_val)


def clamp_solution_to_bounds(solution: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    """
    Clamp all parameters of a solution to their respective bounds.

    Args:
        solution: Solution vector to clamp
        bounds: List of (min, max) tuples for each parameter

    Returns:
        Clamped solution vector
    """
    lower, upper = np.asarray(bounds, dtype=float).T
    return np.clip(np.asarray(solution, dtype=float), lower, upper)


def generate_random_solution(bounds: List[Tuple[float, float]], rng=None) -> np.ndarray:
    """
    Generate a random solution within the specified bounds.

    Args:
        bounds: List of (min, max) tuples for each parameter
        rng: Seed or Generator

    Returns:
        Random solution vector
    """
    lower, upper = np.asarray(bounds, dtype=float).T
    return lower + as_generator(rng).random(len(bounds)) * (upper - lower)


def calculate_fitness(objective_value: float, is_minimize: bool = True) -> float:
    """
    Convert objective value to fitness (higher is better).

    The transform is monotone in the objective. It is used only for the
    onlooker roulette wheel; selection decisions compare objective values,
    because the transform loses precision as the objective approaches zero.

    Args:
        objective_value: The objective function value
        is_minimize: Whether this is a minimization problem

    Returns:
        Fitness value (higher is better)
    """
    if is_minimize:
        if objective_value >= 0:
            return 1 / (1 + objective_value)
        else:
            return 1 + abs(objective_value)
    else:
        if objective_value >= 0:
            return 1 + objective_value
        else:
            return 1 / (1 + abs(objective_value))


def is_better(candidate: float, incumbent: float, is_minimize: bool = True) -> bool:
    """Strict improvement test in the problem's own direction."""
    return candidate < incumbent if is_minimize else candidate > incumbent


def roulette_wheel_selection(fitness_values: np.ndarray, rng=None) -> int:
    """
    Perform roulette wheel selection based on fitness values.

    Args:
        fitness_values: Array of nonnegative fitness values
        rng: Seed or Generator

    Returns:
        Selected index
    """
    rng = as_generator(rng)
    fitness_values = np.asarray(fitness_values, dtype=float)
    total = fitness_values.sum()
    if not np.isfinite(total) or total <= 0:
        return int(rng.integers(len(fitness_values)))
    return int(rng.choice(len(fitness_values), p=fitness_values / total))


def calculate_improvement_percentage(baseline: float, improved: float) -> float:
    """
    Calculate percentage improvement for a minimization objective.

    Args:
        baseline: Original value
        improved: Improved value

    Returns:
        Improvement percentage
    """
    if baseline == 0:
        return 0.0
    return ((baseline - improved) / abs(baseline)) * 100


def validate_run_settings(num_bees, bounds, objective_function, max_iterations,
                          max_evaluations, limit, num_colonies: int = 1) -> List[Tuple[float, float]]:
    """
    Check the settings shared by every algorithm and return the bounds as floats.

    Raises:
        ValueError or TypeError with a message naming the bad setting
    """
    if not callable(objective_function):
        raise TypeError("objective_function must be callable")
    if isinstance(num_bees, bool) or not isinstance(num_bees, (int, np.integer)) or num_bees < 2:
        raise ValueError("num_bees must be an integer >= 2")
    try:
        checked = [(float(low), float(high)) for low, high in bounds]
    except (TypeError, ValueError):
        raise ValueError("bounds must be a sequence of (lower, upper) pairs") from None
    if not checked or any(not (np.isfinite(low) and np.isfinite(high)) or low >= high
                          for low, high in checked):
        raise ValueError("bounds must be non-empty, finite (lower, upper) pairs with lower < upper")
    if max_iterations is None and max_evaluations is None:
        raise ValueError("set max_iterations, max_evaluations, or both")
    if max_iterations is not None and (isinstance(max_iterations, bool) or max_iterations < 0):
        raise ValueError("max_iterations must be a nonnegative integer or None")
    if max_evaluations is not None and max_evaluations < num_colonies * num_bees:
        raise ValueError("the max_evaluations budget must cover the initial population "
                         f"({num_colonies * num_bees} evaluations)")
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    return checked


def infer_minimize(objective_function, is_minimize: Optional[bool]) -> bool:
    """
    Resolve the optimization direction.

    An explicit ``is_minimize`` wins. Otherwise a problem object may declare
    its own direction through an ``is_minimize`` attribute (the graph
    problems are maximization problems); plain functions default to
    minimization.
    """
    if is_minimize is not None:
        return bool(is_minimize)
    return bool(getattr(objective_function, "is_minimize", True))
