"""
ABC Framework - Advanced Artificial Bee Colony Optimization
===========================================================

A comprehensive framework for Artificial Bee Colony optimization with 
advanced features including Simulated Annealing local search, 
Population-Based Simulated Annealing (PBSA) refinement, and 
graph-based optimization for recommender systems and graph cuts.

Author: Bio-inspired Algorithms Course
Date: October 2025
Version: 1.1.0 - Added Graph Optimization Support
"""

# Core ABC algorithms
from .core.base_abc import BaseABC
from .core.enhanced_abc import EnhancedABC
from .core.rl_abc import RLABC
from .core.population import Population
from .core.local_search import SimulatedAnnealing, PopulationBasedSA
from .core.utils import clamp_to_bounds, generate_random_solution

# Graph-based ABC algorithms (optional)
try:
    from .core.graph_abc import GraphEnhancedABC, GraphRLABC, GraphAwarePopulation
    GRAPH_OPTIMIZATION_AVAILABLE = True
except ImportError:
    GRAPH_OPTIMIZATION_AVAILABLE = False
    GraphEnhancedABC = None
    GraphRLABC = None
    GraphAwarePopulation = None

# Problem definitions
from .problems.benchmark_functions import (
    sphere_function, 
    rastrigin_function, 
    ackley_function,
    rosenbrock_function
)

from .problems.svm_optimization import (
    SVMOptimizationProblem,
    SVMDatasetLoader,
    create_svm_problem
)

from .problems.custom_problem import OptimizationProblem

# Graph optimization problems (optional)
if GRAPH_OPTIMIZATION_AVAILABLE:
    try:
        from .problems.graph_problems import (
            GraphOptimizationProblem,
            GraphCutProblem,
            MaxFlowMinCutProblem
        )
        from .problems.graph_recommender import GraphRecommenderProblem
    except ImportError:
        GraphOptimizationProblem = None
        GraphCutProblem = None
        MaxFlowMinCutProblem = None
        GraphRecommenderProblem = None

# Experimental and visualization features
try:
    from .experiments.run_experiment import ExperimentRunner
    from .experiments.visualize_results import ResultsVisualizer
except ImportError:
    ExperimentRunner = None
    ResultsVisualizer = None

# Graph visualization (optional)
if GRAPH_OPTIMIZATION_AVAILABLE:
    try:
        from .experiments.graph_visualization import GraphOptimizationVisualizer
    except ImportError:
        GraphOptimizationVisualizer = None

__version__ = "1.1.0"

# Core exports
__all__ = [
    # Core algorithms
    'BaseABC', 'EnhancedABC', 'RLABC', 'Population', 
    'SimulatedAnnealing', 'PopulationBasedSA',
    
    # Utilities
    'clamp_to_bounds', 'generate_random_solution',
    
    # Core problems
    'sphere_function', 'rastrigin_function', 'ackley_function', 'rosenbrock_function',
    'SVMOptimizationProblem', 'SVMDatasetLoader', 'create_svm_problem',
    'OptimizationProblem'
]

# Add experimental features if available
if ExperimentRunner is not None:
    __all__.extend(['ExperimentRunner', 'ResultsVisualizer'])

# Add graph optimization exports if available
if GRAPH_OPTIMIZATION_AVAILABLE:
    graph_exports = [
        # Graph algorithms
        'GraphEnhancedABC', 'GraphRLABC', 'GraphAwarePopulation'
    ]
    
    # Add graph problems if available
    if GraphOptimizationProblem is not None:
        graph_exports.extend([
            'GraphOptimizationProblem',
            'GraphCutProblem', 
            'MaxFlowMinCutProblem',
            'GraphRecommenderProblem'
        ])
    
    # Add graph visualization if available
    if GraphOptimizationVisualizer is not None:
        graph_exports.append('GraphOptimizationVisualizer')
    
    __all__.extend(graph_exports)

# Convenience functions
def is_graph_optimization_available():
    """
    Check if graph optimization features are available.
    
    Returns:
        bool: True if graph optimization is available, False otherwise
    """
    return GRAPH_OPTIMIZATION_AVAILABLE

def get_available_algorithms():
    """
    Get list of available ABC algorithm variants.
    
    Returns:
        dict: Dictionary of available algorithm classes
    """
    algorithms = {
        'BaseABC': BaseABC,
        'EnhancedABC': EnhancedABC,
        'RLABC': RLABC
    }
    
    if GRAPH_OPTIMIZATION_AVAILABLE:
        algorithms.update({
            'GraphEnhancedABC': GraphEnhancedABC,
            'GraphRLABC': GraphRLABC
        })
    
    return algorithms

def get_available_problems():
    """
    Get list of available optimization problem types.
    
    Returns:
        dict: Dictionary of available problem classes
    """
    problems = {
        'OptimizationProblem': OptimizationProblem,
        'SVMOptimizationProblem': SVMOptimizationProblem
    }
    
    if GRAPH_OPTIMIZATION_AVAILABLE and GraphOptimizationProblem is not None:
        problems.update({
            'GraphOptimizationProblem': GraphOptimizationProblem,
            'GraphCutProblem': GraphCutProblem,
            'MaxFlowMinCutProblem': MaxFlowMinCutProblem,
            'GraphRecommenderProblem': GraphRecommenderProblem
        })
    
    return problems