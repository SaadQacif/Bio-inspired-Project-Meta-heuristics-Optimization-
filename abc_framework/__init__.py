"""
ABC Framework - Artificial Bee Colony optimization
==================================================

Artificial Bee Colony (ABC) optimization with optional Simulated Annealing
(SA) refinement, Population-Based SA (PBSA), an experimental Q-learning
controller (RL-ABC), benchmark functions and SVM hyperparameter problems.

Every algorithm counts objective evaluations and accepts ``max_evaluations``,
so variants can be compared at equal evaluation budgets, and ``seed`` for
reproducible runs.

Supported API: the names in ``__all__`` except the graph problems. The six
algorithms (``StandardABC``, ``EnhancedABC`` for SA/PBSA, ``RLABC``,
``QueenABC``, ``MultiColonyQueenABC``, ``HybridQueenMultiColonyABCFPA``)
share one contract: ``optimize()`` returns ``(copy of best solution, float
objective)`` for the best point ever evaluated; ``evaluations`` counts every
objective call and never exceeds ``max_evaluations``; the same ``seed`` gives
the same run; ``is_minimize=None`` reads the objective's ``is_minimize``
attribute and otherwise minimizes.

Experimental, outside the supported API and needing optional extras:
``problems.graph_problems`` (exported here when networkx is installed),
``problems.graph_recommender`` (import it from its module; it scores on its
own test split), ``problems.graph_cut_cnn`` and ``core.graph_abc``.
"""

# Core ABC algorithms
from .core.base_abc import BaseABC, StandardABC
from .core.enhanced_abc import EnhancedABC, HybridABC_SA
from .core.rl_abc import RLABC
from .core.queen_abc import QueenABC, MultiColonyQueenABC, HybridQueenMultiColonyABCFPA
from .core.population import BudgetExhausted, Population
from .core.local_search import SimulatedAnnealing, PopulationBasedSA
from .core.utils import clamp_to_bounds, generate_random_solution

# Problem definitions
from .problems.benchmark_functions import (
    BenchmarkProblem,
    ackley_function,
    get_benchmark_bounds,
    get_benchmark_function,
    griewank_function,
    rastrigin_function,
    rosenbrock_function,
    schwefel_function,
    sphere_function,
)
from .problems.custom_problem import OptimizationProblem
from .problems.svm_optimization import (
    SVMDatasetLoader,
    SVMOptimizationProblem,
    create_svm_problem,
)

# Experimental graph problems (need networkx)
try:
    from .problems.graph_problems import (
        GraphCutProblem,
        GraphOptimizationProblem,
        MaxFlowMinCutProblem,
    )
    GRAPH_OPTIMIZATION_AVAILABLE = True
except ImportError:
    GraphOptimizationProblem = GraphCutProblem = MaxFlowMinCutProblem = None
    GRAPH_OPTIMIZATION_AVAILABLE = False

__version__ = "0.1.0"

__all__ = [
    'BaseABC', 'StandardABC', 'EnhancedABC', 'HybridABC_SA', 'RLABC',
    'QueenABC', 'MultiColonyQueenABC', 'HybridQueenMultiColonyABCFPA',
    'Population', 'BudgetExhausted', 'SimulatedAnnealing', 'PopulationBasedSA',
    'clamp_to_bounds', 'generate_random_solution',
    'BenchmarkProblem', 'get_benchmark_function', 'get_benchmark_bounds',
    'sphere_function', 'rastrigin_function', 'ackley_function', 'rosenbrock_function',
    'griewank_function', 'schwefel_function',
    'OptimizationProblem', 'SVMOptimizationProblem', 'SVMDatasetLoader', 'create_svm_problem',
]
if GRAPH_OPTIMIZATION_AVAILABLE:
    __all__ += ['GraphOptimizationProblem', 'GraphCutProblem', 'MaxFlowMinCutProblem']


def is_graph_optimization_available():
    """Whether the experimental graph problems can be imported."""
    return GRAPH_OPTIMIZATION_AVAILABLE


def get_available_algorithms():
    """Algorithm classes that can be constructed and run."""
    return {
        'StandardABC': StandardABC,
        'EnhancedABC': EnhancedABC,
        'RLABC': RLABC,
        'QueenABC': QueenABC,
        'MultiColonyQueenABC': MultiColonyQueenABC,
        'HybridQueenMultiColonyABCFPA': HybridQueenMultiColonyABCFPA,
    }


def get_available_problems():
    """Problem classes that can be constructed."""
    problems = {
        'BenchmarkProblem': BenchmarkProblem,
        'OptimizationProblem': OptimizationProblem,
        'SVMOptimizationProblem': SVMOptimizationProblem,
    }
    if GRAPH_OPTIMIZATION_AVAILABLE:
        problems.update({
            'GraphCutProblem': GraphCutProblem,
            'MaxFlowMinCutProblem': MaxFlowMinCutProblem,
        })
    return problems
