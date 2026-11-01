"""
Graph-aware ABC algorithm variants for graph optimization problems
"""
import numpy as np
import networkx as nx
from typing import List, Tuple, Callable, Dict, Any, Optional, Set
from .enhanced_abc import EnhancedABC
from .rl_abc import RLABC
from .population import Population
from ..problems.graph_problems import GraphOptimizationProblem


class GraphAwarePopulation(Population):
    """
    Enhanced population class for graph optimization problems.
    
    Includes graph-specific solution generation and validation.
    """
    
    def __init__(self, 
                 num_bees: int,
                 bounds: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 is_minimize: bool = True,
                 graph_problem: Optional[GraphOptimizationProblem] = None):
        """
        Initialize graph-aware population.
        
        Args:
            num_bees: Population size
            bounds: Parameter bounds
            objective_function: Fitness evaluation function
            is_minimize: Whether this is a minimization problem
            graph_problem: Graph optimization problem instance
        """
        super().__init__(num_bees, bounds, objective_function, is_minimize)
        self.graph_problem = graph_problem
        
        # Graph-specific tracking
        self.graph_metrics_history = []
        self.constraint_violations = np.zeros(num_bees)
    
    def initialize_population(self):
        """Initialize population with graph-aware solution generation."""
        super().initialize_population()
        
        # Apply graph-specific initialization if available
        if self.graph_problem:
            self._apply_graph_initialization()
    
    def _apply_graph_initialization(self):
        """Apply graph-specific initialization strategies."""
        for i in range(self.num_bees):
            # Try to generate valid solution multiple times
            for attempt in range(10):
                candidate = self._generate_graph_aware_solution()
                
                if self.graph_problem.validate_solution(candidate):
                    self.solutions[i] = candidate
                    # Re-evaluate fitness for the new solution
                    objective_value, fitness_value = self.evaluate_solution(candidate)
                    self.objective_values[i] = objective_value
                    self.fitness_values[i] = fitness_value
                    break
    
    def _generate_graph_aware_solution(self) -> np.ndarray:
        """Generate a solution that respects graph structure."""
        solution = np.random.uniform(
            [bound[0] for bound in self.bounds],
            [bound[1] for bound in self.bounds]
        )
        
        # Apply graph-specific constraints
        if hasattr(self.graph_problem, 'optimization_type'):
            if self.graph_problem.optimization_type == "node_selection":
                # For node selection, ensure balanced clusters
                num_clusters = getattr(self.graph_problem, 'num_clusters', 2)
                cluster_size = len(solution) // num_clusters
                
                for i in range(num_clusters):
                    start_idx = i * cluster_size
                    end_idx = min((i + 1) * cluster_size, len(solution))
                    solution[start_idx:end_idx] = i + np.random.normal(0, 0.1, end_idx - start_idx)
                    solution[start_idx:end_idx] = np.clip(solution[start_idx:end_idx], 
                                                        i - 0.5, i + 0.5)
            
            elif self.graph_problem.optimization_type == "edge_weights":
                # For edge weights, encourage sparse solutions
                sparsity_prob = 0.3
                mask = np.random.random(len(solution)) < sparsity_prob
                solution[~mask] = 0
        
        return solution
    
    def validate_and_repair(self, solution: np.ndarray) -> np.ndarray:
        """
        Validate solution and apply repair if needed.
        
        Args:
            solution: Solution to validate and repair
            
        Returns:
            Valid solution
        """
        if not self.graph_problem:
            return solution
        
        # Check if solution is already valid
        if self.graph_problem.validate_solution(solution):
            return solution
        
        # Apply repair strategies
        repaired_solution = solution.copy()
        
        # Graph-specific repair strategies
        if hasattr(self.graph_problem, 'optimization_type'):
            if self.graph_problem.optimization_type == "node_selection":
                repaired_solution = self._repair_node_selection(repaired_solution)
            elif self.graph_problem.optimization_type == "edge_weights":
                repaired_solution = self._repair_edge_weights(repaired_solution)
        
        return repaired_solution
    
    def _repair_node_selection(self, solution: np.ndarray) -> np.ndarray:
        """Repair node selection solution."""
        if hasattr(self.graph_problem, 'num_clusters'):
            num_clusters = self.graph_problem.num_clusters
            # Ensure each cluster has at least one node
            cluster_assignments = np.round(np.clip(solution, 0, num_clusters - 1)).astype(int)
            
            for cluster_id in range(num_clusters):
                if not np.any(cluster_assignments == cluster_id):
                    # Assign a random node to this cluster
                    random_node = np.random.randint(len(solution))
                    cluster_assignments[random_node] = cluster_id
            
            return cluster_assignments.astype(float)
        
        return solution
    
    def _repair_edge_weights(self, solution: np.ndarray) -> np.ndarray:
        """Repair edge weights solution."""
        # Ensure non-negative weights
        solution = np.maximum(solution, 0)
        
        # Apply connectivity constraints if needed
        if hasattr(self.graph_problem, 'constraints'):
            constraints = self.graph_problem.constraints
            
            if constraints.get('connected', False):
                # Ensure minimum connectivity by setting some edges to positive values
                min_edges = max(len(solution) // 4, 1)
                if np.sum(solution > 0) < min_edges:
                    zero_indices = np.where(solution == 0)[0]
                    edges_to_activate = np.random.choice(
                        zero_indices, 
                        min(min_edges - np.sum(solution > 0), len(zero_indices)), 
                        replace=False
                    )
                    solution[edges_to_activate] = np.random.uniform(0.1, 1.0, len(edges_to_activate))
        
        return solution
    
    def update_graph_metrics(self):
        """Update graph-specific metrics for population."""
        if not self.graph_problem:
            return
        
        metrics = {}
        valid_solutions = 0
        total_violations = 0
        
        for i in range(self.num_bees):
            is_valid = self.graph_problem.validate_solution(self.solutions[i])
            if is_valid:
                valid_solutions += 1
            else:
                total_violations += 1
                self.constraint_violations[i] = 1
            
            # Get solution-specific metrics
            try:
                solution_info = self.graph_problem.get_solution_info(self.solutions[i])
                graph_metrics = solution_info.get('graph_metrics', {})
                
                for key, value in graph_metrics.items():
                    if key not in metrics:
                        metrics[key] = []
                    metrics[key].append(value)
            except:
                continue
        
        # Calculate population-level statistics
        population_metrics = {
            'valid_solutions_ratio': valid_solutions / self.num_bees,
            'total_violations': total_violations
        }
        
        for key, values in metrics.items():
            if values and all(isinstance(v, (int, float)) for v in values):
                population_metrics[f'avg_{key}'] = np.mean(values)
                population_metrics[f'std_{key}'] = np.std(values)
        
        self.graph_metrics_history.append(population_metrics)


class GraphEnhancedABC(EnhancedABC):
    """
    Enhanced ABC algorithm with graph-aware operators for graph optimization.
    """
    
    def __init__(self, 
                 num_bees: int,
                 bounds: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 graph_problem: GraphOptimizationProblem,
                 max_iterations: int = 100,
                 limit: int = 20,
                 is_minimize: bool = True,
                 use_sa: bool = True,
                 sa_params: Optional[Dict[str, Any]] = None,
                 use_pbsa: bool = True,
                 pbsa_interval: int = 10,
                 pbsa_params: Optional[Dict[str, Any]] = None,
                 graph_crossover_prob: float = 0.3,
                 graph_mutation_prob: float = 0.1):
        """
        Initialize Graph-Enhanced ABC.
        
        Args:
            graph_problem: Graph optimization problem instance
            graph_crossover_prob: Probability of applying graph-specific crossover
            graph_mutation_prob: Probability of applying graph-specific mutation
            ... (other parameters same as EnhancedABC)
        """
        super().__init__(num_bees, bounds, objective_function, max_iterations, 
                        limit, is_minimize, use_sa, sa_params, use_pbsa, 
                        pbsa_interval, pbsa_params)
        
        self.graph_problem = graph_problem
        self.graph_crossover_prob = graph_crossover_prob
        self.graph_mutation_prob = graph_mutation_prob
        
        # Replace population with graph-aware version
        self.population = GraphAwarePopulation(
            num_bees, bounds, objective_function, is_minimize, graph_problem
        )
        
        # Graph-specific tracking
        self.graph_operator_stats = {
            'crossover_applications': 0,
            'mutation_applications': 0,
            'repair_applications': 0
        }
    
    def _employed_bee_phase(self):
        """Enhanced employed bee phase with graph-aware operators."""
        for i in range(self.population.num_bees):
            # Standard ABC operator
            neighbor = self._generate_abc_neighbor(i)
            
            # Apply graph-specific operators with probability
            if np.random.random() < self.graph_crossover_prob:
                neighbor = self._apply_graph_crossover(i, neighbor)
                self.graph_operator_stats['crossover_applications'] += 1
            
            if np.random.random() < self.graph_mutation_prob:
                neighbor = self._apply_graph_mutation(neighbor)
                self.graph_operator_stats['mutation_applications'] += 1
            
            # Validate and repair solution
            neighbor = self.population.validate_and_repair(neighbor)
            self.graph_operator_stats['repair_applications'] += 1
            
            # Evaluate and update if better
            objective_value, fitness_value = self.population.evaluate_solution(neighbor)
            
            if self.population._is_better(fitness_value, self.population.fitness_values[i]):
                self.population.solutions[i] = neighbor
                self.population.objective_values[i] = objective_value
                self.population.fitness_values[i] = fitness_value
                self.population.trials[i] = 0
            else:
                self.population.trials[i] += 1
    
    def _generate_abc_neighbor(self, bee_index: int) -> np.ndarray:
        """Generate neighbor using standard ABC equation."""
        current_solution = self.population.solutions[bee_index].copy()
        
        # Select random bee and dimension
        k = np.random.choice([j for j in range(self.population.num_bees) if j != bee_index])
        j = np.random.randint(len(current_solution))
        
        # ABC update equation
        phi = np.random.uniform(-1, 1)
        neighbor = current_solution.copy()
        neighbor[j] = current_solution[j] + phi * (current_solution[j] - self.population.solutions[k][j])
        
        # Apply bounds
        min_bound, max_bound = self.bounds[j]
        neighbor[j] = np.clip(neighbor[j], min_bound, max_bound)
        
        return neighbor
    
    def _apply_graph_crossover(self, bee_index: int, neighbor: np.ndarray) -> np.ndarray:
        """Apply graph-specific crossover operators."""
        current_solution = self.population.solutions[bee_index]
        
        if hasattr(self.graph_problem, 'optimization_type'):
            if self.graph_problem.optimization_type == "node_selection":
                return self._node_selection_crossover(current_solution, neighbor)
            elif self.graph_problem.optimization_type == "edge_weights":
                return self._edge_weights_crossover(current_solution, neighbor)
        
        return neighbor
    
    def _node_selection_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """Crossover for node selection problems."""
        # Cluster-aware crossover
        if hasattr(self.graph_problem, 'num_clusters'):
            num_clusters = self.graph_problem.num_clusters
            cluster_size = len(parent1) // num_clusters
            
            offspring = parent1.copy()
            
            # Randomly select clusters to inherit from parent2
            for cluster_id in range(num_clusters):
                if np.random.random() < 0.5:
                    start_idx = cluster_id * cluster_size
                    end_idx = min((cluster_id + 1) * cluster_size, len(parent1))
                    offspring[start_idx:end_idx] = parent2[start_idx:end_idx]
            
            return offspring
        
        # Standard uniform crossover
        mask = np.random.random(len(parent1)) < 0.5
        offspring = parent1.copy()
        offspring[mask] = parent2[mask]
        
        return offspring
    
    def _edge_weights_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """Crossover for edge weights problems."""
        # Blend crossover for continuous edge weights
        alpha = 0.3
        offspring = np.zeros_like(parent1)
        
        for i in range(len(parent1)):
            min_val = min(parent1[i], parent2[i])
            max_val = max(parent1[i], parent2[i])
            range_val = max_val - min_val
            
            # Extend range by alpha
            lower = min_val - alpha * range_val
            upper = max_val + alpha * range_val
            
            # Apply bounds
            min_bound, max_bound = self.bounds[i]
            lower = max(lower, min_bound)
            upper = min(upper, max_bound)
            
            offspring[i] = np.random.uniform(lower, upper)
        
        return offspring
    
    def _apply_graph_mutation(self, solution: np.ndarray) -> np.ndarray:
        """Apply graph-specific mutation operators."""
        if hasattr(self.graph_problem, 'optimization_type'):
            if self.graph_problem.optimization_type == "node_selection":
                return self._node_selection_mutation(solution)
            elif self.graph_problem.optimization_type == "edge_weights":
                return self._edge_weights_mutation(solution)
        
        return solution
    
    def _node_selection_mutation(self, solution: np.ndarray) -> np.ndarray:
        """Mutation for node selection problems."""
        mutated = solution.copy()
        
        # Swap mutation: randomly change cluster assignment of a few nodes
        num_mutations = max(1, int(0.05 * len(solution)))  # 5% mutation rate
        mutation_indices = np.random.choice(len(solution), num_mutations, replace=False)
        
        if hasattr(self.graph_problem, 'num_clusters'):
            num_clusters = self.graph_problem.num_clusters
            for idx in mutation_indices:
                # Assign to random different cluster
                current_cluster = int(np.round(mutated[idx]))
                available_clusters = [c for c in range(num_clusters) if c != current_cluster]
                if available_clusters:
                    mutated[idx] = np.random.choice(available_clusters)
        
        return mutated
    
    def _edge_weights_mutation(self, solution: np.ndarray) -> np.ndarray:
        """Mutation for edge weights problems."""
        mutated = solution.copy()
        
        # Gaussian mutation with adaptive step size
        mutation_rate = 0.1
        mutation_mask = np.random.random(len(solution)) < mutation_rate
        
        if np.any(mutation_mask):
            # Adaptive step size based on current values
            step_sizes = np.maximum(0.01, 0.1 * np.abs(solution[mutation_mask]))
            mutations = np.random.normal(0, step_sizes)
            mutated[mutation_mask] += mutations
            
            # Apply bounds
            for i, is_mutated in enumerate(mutation_mask):
                if is_mutated:
                    min_bound, max_bound = self.bounds[i]
                    mutated[i] = np.clip(mutated[i], min_bound, max_bound)
        
        return mutated
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Run graph-enhanced ABC optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self.convergence_history = []
        self.best_fitness_history = []
        
        for iteration in range(self.max_iterations):
            self.iteration = iteration
            
            # Standard ABC phases with graph enhancements
            self._employed_bee_phase()
            self._onlooker_bee_phase()
            self._scout_bee_phase()
            
            # Apply enhancements if enabled
            if self.use_sa:
                self._apply_sa_enhancement()
            
            if self.use_pbsa and iteration % self.pbsa_interval == 0:
                self._apply_pbsa_enhancement()
            
            # Update population best and graph metrics
            self.population.update_best()
            self.population.update_graph_metrics()
            
            # Update history
            best_fitness = self.population.best_fitness
            self.convergence_history.append(best_fitness)
            self.best_fitness_history.append(best_fitness)
        
        return self.population.best_solution, self.population.best_fitness
    
    def get_graph_optimization_stats(self) -> Dict[str, Any]:
        """Get comprehensive graph optimization statistics."""
        stats = {
            'graph_operator_stats': self.graph_operator_stats.copy(),
            'constraint_violations': self.population.constraint_violations.copy(),
            'graph_metrics_history': self.population.graph_metrics_history.copy()
        }
        
        # Calculate final graph metrics
        if self.population.best_solution is not None:
            try:
                best_info = self.graph_problem.get_solution_info(self.population.best_solution)
                stats['best_solution_metrics'] = best_info
            except:
                stats['best_solution_metrics'] = {"error": "evaluation_failed"}
        
        return stats


class GraphRLABC(RLABC):
    """
    Reinforcement Learning enhanced ABC with graph-aware adaptations.
    """
    
    def __init__(self,
                 num_bees: int,
                 bounds: List[Tuple[float, float]],
                 objective_function: Callable[[np.ndarray], float],
                 graph_problem: GraphOptimizationProblem,
                 max_iterations: int = 100,
                 limit: int = 20,
                 is_minimize: bool = True,
                 use_sa: bool = True,
                 sa_params: Optional[Dict[str, Any]] = None,
                 use_pbsa: bool = True,
                 pbsa_interval: int = 10,
                 pbsa_params: Optional[Dict[str, Any]] = None,
                 rl_learning_rate: float = 0.1,
                 rl_epsilon: float = 0.3):
        """
        Initialize Graph RL-ABC.
        
        Args:
            graph_problem: Graph optimization problem instance
            ... (other parameters same as RLABC)
        """
        super().__init__(num_bees, bounds, objective_function, max_iterations, 
                        limit, is_minimize, use_sa, sa_params, use_pbsa, 
                        pbsa_interval, pbsa_params, rl_learning_rate, rl_epsilon)
        
        self.graph_problem = graph_problem
        
        # Replace population with graph-aware version
        self.population = GraphAwarePopulation(
            num_bees, bounds, objective_function, is_minimize, graph_problem
        )
        
        # Extend RL state representation for graph problems
        self.graph_state_features = 4  # Additional graph-specific state features
    
    def _get_state(self) -> np.ndarray:
        """Get extended state representation including graph features."""
        # Get base state from parent class
        base_state = super()._get_state()
        
        # Add graph-specific state features
        graph_features = self._get_graph_state_features()
        
        # Combine states
        extended_state = np.concatenate([base_state, graph_features])
        
        return extended_state
    
    def _get_graph_state_features(self) -> np.ndarray:
        """Extract graph-specific state features."""
        features = np.zeros(self.graph_state_features)
        
        try:
            # Feature 1: Average constraint violation rate
            if hasattr(self.population, 'constraint_violations'):
                features[0] = np.mean(self.population.constraint_violations)
            
            # Feature 2: Graph connectivity measure
            if self.population.best_solution is not None:
                try:
                    best_graph = self.graph_problem.solution_to_graph(self.population.best_solution)
                    if best_graph.number_of_nodes() > 0:
                        features[1] = nx.density(best_graph)
                except:
                    features[1] = 0.0
            
            # Feature 3: Solution diversity in graph space
            if hasattr(self.graph_problem, 'optimization_type'):
                features[2] = self._calculate_graph_diversity()
            
            # Feature 4: Graph quality trend
            if hasattr(self.population, 'graph_metrics_history') and self.population.graph_metrics_history:
                recent_metrics = self.population.graph_metrics_history[-5:]  # Last 5 iterations
                if recent_metrics and 'avg_density' in recent_metrics[-1]:
                    densities = [m.get('avg_density', 0) for m in recent_metrics]
                    features[3] = np.mean(densities)
        
        except Exception:
            pass  # Use zero features if computation fails
        
        return features
    
    def _calculate_graph_diversity(self) -> float:
        """Calculate diversity of solutions in graph space."""
        try:
            if self.graph_problem.optimization_type == "node_selection":
                # Calculate diversity in cluster assignments
                cluster_diversities = []
                for i in range(self.population.num_bees):
                    for j in range(i + 1, self.population.num_bees):
                        sol1 = self.population.solutions[i]
                        sol2 = self.population.solutions[j]
                        # Hamming distance for discrete assignments
                        diversity = np.mean(np.round(sol1) != np.round(sol2))
                        cluster_diversities.append(diversity)
                
                return np.mean(cluster_diversities) if cluster_diversities else 0.0
            
            elif self.graph_problem.optimization_type == "edge_weights":
                # Calculate diversity in edge weights
                weight_diversities = []
                for i in range(self.population.num_bees):
                    for j in range(i + 1, self.population.num_bees):
                        sol1 = self.population.solutions[i]
                        sol2 = self.population.solutions[j]
                        # Euclidean distance normalized
                        diversity = np.linalg.norm(sol1 - sol2) / len(sol1)
                        weight_diversities.append(diversity)
                
                return np.mean(weight_diversities) if weight_diversities else 0.0
        
        except Exception:
            pass
        
        return 0.0
    
    def _apply_rl_strategy(self, action: int):
        """Apply RL-selected strategy with graph-aware adaptations."""
        if action == 0:  # Standard search
            self.current_phi_range = 1.0
        elif action == 1:  # Enhanced exploration with graph awareness
            self.current_phi_range = 2.0
            # Additional graph exploration: increase mutation in next iteration
            if hasattr(self, '_next_mutation_boost'):
                self._next_mutation_boost = True
        elif action == 2:  # Enhanced exploitation with graph refinement
            self.current_phi_range = 0.5
            # Additional graph exploitation: focus on constraint satisfaction
            if hasattr(self, '_next_repair_boost'):
                self._next_repair_boost = True

# ---------------------------------------------------------------------------
# EXPERIMENTAL / UNFINISHED. The classes above are a prototype: they call
# methods that do not exist in this package (Population.initialize_population,
# Population._is_better, EnhancedABC._apply_sa_enhancement, RLABC._get_state)
# and assume a population API that was never implemented. Their code is kept
# for reference, but constructing them raises NotImplementedError. To optimize
# a graph problem, pass it to EnhancedABC or StandardABC directly; the graph
# problems declare is_minimize = False, which the algorithms pick up.
# ---------------------------------------------------------------------------
_UNFINISHED = ("unfinished prototype; optimize graph problems with "
               "abc_framework.EnhancedABC or StandardABC instead")


def _mark_unfinished(cls):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(f"{cls.__name__} is an {_UNFINISHED}")
    cls.__init__ = __init__
    return cls


for _cls in (GraphAwarePopulation, GraphEnhancedABC, GraphRLABC):
    _mark_unfinished(_cls)
