"""
Graph-based optimization problems for ABC framework
"""
import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Any, Optional, Union, Set
from abc import ABC, abstractmethod
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from .custom_problem import OptimizationProblem


class GraphOptimizationProblem(OptimizationProblem):
    """
    Base class for graph-based optimization problems.
    
    This class provides the foundation for optimizing problems where
    solutions are represented as graphs or graph properties.

    EXPERIMENTAL. Graph problems follow a higher-is-better convention: an
    invalid solution scores -inf and cut objectives are returned negated.
    ``is_minimize = False`` declares that direction, and the ABC algorithms
    read it when ``is_minimize`` is not passed explicitly.
    """

    is_minimize = False

    def __init__(self,
                 graph: nx.Graph,
                 dimensions: int,
                 bounds: List[Tuple[float, float]],
                 optimization_type: str = "edge_weights",
                 constraints: Optional[Dict[str, Any]] = None):
        """
        Initialize graph optimization problem.
        
        Args:
            graph: NetworkX graph object
            dimensions: Number of optimization dimensions
            bounds: Parameter bounds for optimization
            optimization_type: Type of optimization ("edge_weights", "node_selection", "subgraph")
            constraints: Additional constraints for the optimization
        """
        super().__init__(dimensions, bounds)
        self.graph = graph.copy()
        self.optimization_type = optimization_type
        self.constraints = constraints or {}
        
        # Graph properties
        self.num_nodes = graph.number_of_nodes()
        self.num_edges = graph.number_of_edges()
        self.adjacency_matrix = nx.adjacency_matrix(graph).toarray()
        
        # Optimization tracking
        self.best_graph = None
        self.optimization_history = []
    
    def solution_to_graph(self, solution: np.ndarray) -> nx.Graph:
        """
        Convert optimization solution to graph representation.
        
        Args:
            solution: Optimization solution vector
            
        Returns:
            NetworkX graph representing the solution
        """
        if self.optimization_type == "edge_weights":
            return self._solution_to_weighted_graph(solution)
        elif self.optimization_type == "node_selection":
            return self._solution_to_node_subgraph(solution)
        elif self.optimization_type == "subgraph":
            return self._solution_to_subgraph(solution)
        else:
            raise ValueError(f"Unknown optimization type: {self.optimization_type}")
    
    def _solution_to_weighted_graph(self, solution: np.ndarray) -> nx.Graph:
        """Convert solution to weighted graph."""
        G = self.graph.copy()
        edge_list = list(G.edges())
        
        if len(solution) != len(edge_list):
            raise ValueError(f"Solution length {len(solution)} doesn't match edges {len(edge_list)}")
        
        for i, (u, v) in enumerate(edge_list):
            G[u][v]['weight'] = solution[i]
            
        return G
    
    def _solution_to_node_subgraph(self, solution: np.ndarray) -> nx.Graph:
        """Convert solution to node selection subgraph."""
        threshold = 0.5  # Threshold for node selection
        selected_nodes = [i for i, val in enumerate(solution[:self.num_nodes]) if val > threshold]
        return self.graph.subgraph(selected_nodes).copy()
    
    def _solution_to_subgraph(self, solution: np.ndarray) -> nx.Graph:
        """Convert solution to edge selection subgraph."""
        G = nx.Graph()
        G.add_nodes_from(self.graph.nodes())
        
        edge_list = list(self.graph.edges())
        threshold = 0.5
        
        for i, (u, v) in enumerate(edge_list):
            if i < len(solution) and solution[i] > threshold:
                G.add_edge(u, v, **self.graph[u][v])
                
        return G
    
    def validate_solution(self, solution: np.ndarray) -> bool:
        """
        Validate if solution meets graph constraints.
        
        Args:
            solution: Solution to validate
            
        Returns:
            True if solution is valid
        """
        try:
            graph = self.solution_to_graph(solution)
            
            # Check connectivity constraints
            if self.constraints.get("connected", False):
                if not nx.is_connected(graph):
                    return False
            
            # Check minimum/maximum nodes
            if "min_nodes" in self.constraints:
                if graph.number_of_nodes() < self.constraints["min_nodes"]:
                    return False
                    
            if "max_nodes" in self.constraints:
                if graph.number_of_nodes() > self.constraints["max_nodes"]:
                    return False
            
            # Check minimum/maximum edges
            if "min_edges" in self.constraints:
                if graph.number_of_edges() < self.constraints["min_edges"]:
                    return False
                    
            if "max_edges" in self.constraints:
                if graph.number_of_edges() > self.constraints["max_edges"]:
                    return False
            
            return True
            
        except Exception:
            return False
    
    def get_graph_metrics(self, graph: nx.Graph) -> Dict[str, float]:
        """
        Calculate various graph metrics.
        
        Args:
            graph: Graph to analyze
            
        Returns:
            Dictionary of graph metrics
        """
        metrics = {}
        
        if graph.number_of_nodes() == 0:
            return {"error": "empty_graph"}
        
        try:
            # Basic metrics
            metrics["num_nodes"] = graph.number_of_nodes()
            metrics["num_edges"] = graph.number_of_edges()
            metrics["density"] = nx.density(graph)
            
            # Connectivity metrics
            if nx.is_connected(graph):
                metrics["is_connected"] = 1.0
                metrics["diameter"] = nx.diameter(graph)
                metrics["average_clustering"] = nx.average_clustering(graph)
                metrics["average_shortest_path"] = nx.average_shortest_path_length(graph)
            else:
                metrics["is_connected"] = 0.0
                metrics["num_components"] = nx.number_connected_components(graph)
                
                # Largest component metrics
                largest_cc = max(nx.connected_components(graph), key=len)
                largest_subgraph = graph.subgraph(largest_cc)
                metrics["largest_component_size"] = len(largest_cc)
                metrics["largest_component_density"] = nx.density(largest_subgraph)
            
            # Degree metrics
            degrees = dict(graph.degree())
            if degrees:
                metrics["average_degree"] = np.mean(list(degrees.values()))
                metrics["max_degree"] = np.max(list(degrees.values()))
                metrics["min_degree"] = np.min(list(degrees.values()))
            
            # Weight metrics (if weighted)
            if nx.is_weighted(graph):
                weights = [d['weight'] for u, v, d in graph.edges(data=True)]
                if weights:
                    metrics["total_weight"] = np.sum(weights)
                    metrics["average_weight"] = np.mean(weights)
                    metrics["weight_std"] = np.std(weights)
            
        except Exception as e:
            metrics["error"] = str(e)
        
        return metrics
    
    @abstractmethod
    def evaluate(self, solution: np.ndarray) -> float:
        """
        Evaluate solution quality for graph optimization.
        
        Args:
            solution: Solution vector to evaluate
            
        Returns:
            Fitness value (higher is better)
        """
        pass
    
    def get_solution_info(self, solution: np.ndarray) -> Dict[str, Any]:
        """
        Get detailed information about a solution.
        
        Args:
            solution: Solution to analyze
            
        Returns:
            Dictionary with solution information
        """
        try:
            graph = self.solution_to_graph(solution)
            metrics = self.get_graph_metrics(graph)
            fitness = self.evaluate(solution)
            
            return {
                "fitness": fitness,
                "valid": self.validate_solution(solution),
                "graph_metrics": metrics,
                "solution_vector": solution.copy()
            }
        except Exception as e:
            return {
                "fitness": -np.inf,
                "valid": False,
                "error": str(e),
                "solution_vector": solution.copy()
            }


class GraphCutProblem(GraphOptimizationProblem):
    """
    Graph cut optimization problem for segmentation and clustering.
    
    Implements normalized cut, ratio cut, and min-cut objectives.
    """
    
    def __init__(self, 
                 graph: nx.Graph,
                 cut_type: str = "normalized_cut",
                 num_clusters: int = 2,
                 constraints: Optional[Dict[str, Any]] = None):
        """
        Initialize graph cut problem.
        
        Args:
            graph: Input graph to partition
            cut_type: Type of cut ("normalized_cut", "ratio_cut", "min_cut")
            num_clusters: Number of clusters/partitions
            constraints: Additional constraints
        """
        # For node assignment, dimensions = number of nodes
        dimensions = graph.number_of_nodes()
        bounds = [(0.0, float(num_clusters - 1))] * dimensions
        
        super().__init__(graph, dimensions, bounds, "node_selection", constraints)
        
        self.cut_type = cut_type
        self.num_clusters = num_clusters
        
        # Precompute adjacency and degree matrices
        self.adjacency = nx.adjacency_matrix(graph).toarray()
        self.degrees = np.array([graph.degree(node) for node in graph.nodes()])
        self.degree_matrix = np.diag(self.degrees)
        
        # Laplacian matrices
        self.laplacian = self.degree_matrix - self.adjacency
        if self.degrees.sum() > 0:
            self.normalized_laplacian = np.linalg.pinv(np.sqrt(self.degree_matrix)) @ self.laplacian @ np.linalg.pinv(np.sqrt(self.degree_matrix))
        else:
            self.normalized_laplacian = self.laplacian
    
    def solution_to_clusters(self, solution: np.ndarray) -> List[Set[int]]:
        """
        Convert solution vector to cluster assignments.
        
        Args:
            solution: Solution vector with cluster assignments
            
        Returns:
            List of sets, each containing nodes in a cluster
        """
        # Round to nearest integer cluster ID
        cluster_assignments = np.round(np.clip(solution, 0, self.num_clusters - 1)).astype(int)
        
        clusters = [set() for _ in range(self.num_clusters)]
        for node_id, cluster_id in enumerate(cluster_assignments):
            clusters[cluster_id].add(node_id)
        
        # Remove empty clusters and ensure all nodes are assigned
        clusters = [cluster for cluster in clusters if cluster]
        
        return clusters
    
    def evaluate(self, solution: np.ndarray) -> float:
        """
        Evaluate graph cut quality.
        
        Args:
            solution: Solution representing cluster assignments
            
        Returns:
            Negative cut value (since we want to minimize cut)
        """
        try:
            clusters = self.solution_to_clusters(solution)
            
            # Ensure we have valid clusters
            if len(clusters) < 2:
                return -np.inf
            
            if self.cut_type == "min_cut":
                return -self._calculate_min_cut(clusters)
            elif self.cut_type == "ratio_cut":
                return -self._calculate_ratio_cut(clusters)
            elif self.cut_type == "normalized_cut":
                return -self._calculate_normalized_cut(clusters)
            else:
                raise ValueError(f"Unknown cut type: {self.cut_type}")
                
        except Exception:
            return -np.inf
    
    def _calculate_min_cut(self, clusters: List[Set[int]]) -> float:
        """Calculate minimum cut value."""
        total_cut = 0.0
        
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                cut_value = 0.0
                for node1 in clusters[i]:
                    for node2 in clusters[j]:
                        if node1 < len(self.adjacency) and node2 < len(self.adjacency):
                            cut_value += self.adjacency[node1, node2]
                total_cut += cut_value
        
        return total_cut
    
    def _calculate_ratio_cut(self, clusters: List[Set[int]]) -> float:
        """Calculate ratio cut value."""
        total_ratio_cut = 0.0
        
        for cluster in clusters:
            if len(cluster) == 0:
                continue
                
            # Cut edges from this cluster to others
            cut_edges = 0.0
            for node1 in cluster:
                for node2 in range(self.num_nodes):
                    if node2 not in cluster and node1 < len(self.adjacency):
                        cut_edges += self.adjacency[node1, node2]
            
            # Normalize by cluster size
            total_ratio_cut += cut_edges / len(cluster)
        
        return total_ratio_cut
    
    def _calculate_normalized_cut(self, clusters: List[Set[int]]) -> float:
        """Calculate normalized cut value."""
        total_ncut = 0.0
        
        for cluster in clusters:
            if len(cluster) == 0:
                continue
                
            # Cut edges from this cluster
            cut_edges = 0.0
            cluster_volume = 0.0
            
            for node1 in cluster:
                if node1 < len(self.degrees):
                    cluster_volume += self.degrees[node1]
                    for node2 in range(self.num_nodes):
                        if node2 not in cluster and node1 < len(self.adjacency):
                            cut_edges += self.adjacency[node1, node2]
            
            # Normalize by cluster volume (sum of degrees)
            if cluster_volume > 0:
                total_ncut += cut_edges / cluster_volume
        
        return total_ncut
    
    def get_cut_metrics(self, solution: np.ndarray) -> Dict[str, float]:
        """Get comprehensive cut quality metrics."""
        clusters = self.solution_to_clusters(solution)
        
        metrics = {
            "num_clusters": len(clusters),
            "min_cut": self._calculate_min_cut(clusters),
            "ratio_cut": self._calculate_ratio_cut(clusters),
            "normalized_cut": self._calculate_normalized_cut(clusters),
        }
        
        # Cluster size statistics
        cluster_sizes = [len(cluster) for cluster in clusters if cluster]
        if cluster_sizes:
            metrics["average_cluster_size"] = np.mean(cluster_sizes)
            metrics["cluster_size_std"] = np.std(cluster_sizes)
            metrics["min_cluster_size"] = np.min(cluster_sizes)
            metrics["max_cluster_size"] = np.max(cluster_sizes)
        
        return metrics


class MaxFlowMinCutProblem(GraphOptimizationProblem):
    """
    Maximum flow / minimum cut problem optimization.
    
    Optimizes edge capacities to achieve desired flow characteristics.
    """
    
    def __init__(self, 
                 graph: nx.Graph,
                 source: int,
                 sink: int,
                 target_flow: Optional[float] = None,
                 constraints: Optional[Dict[str, Any]] = None):
        """
        Initialize max flow problem.
        
        Args:
            graph: Flow network graph
            source: Source node
            sink: Sink node  
            target_flow: Target flow value (if None, maximize flow)
            constraints: Additional constraints
        """
        dimensions = graph.number_of_edges()
        # Bounds for edge capacities
        bounds = [(0.1, 10.0)] * dimensions
        
        super().__init__(graph, dimensions, bounds, "edge_weights", constraints)
        
        self.source = source
        self.sink = sink
        self.target_flow = target_flow
        
        # Store edge list for consistent ordering
        self.edge_list = list(graph.edges())
    
    def evaluate(self, solution: np.ndarray) -> float:
        """
        Evaluate max flow solution.
        
        Args:
            solution: Edge capacity values
            
        Returns:
            Flow-based fitness value
        """
        try:
            # Create flow network with solution capacities
            flow_graph = self.solution_to_graph(solution)
            
            # Calculate maximum flow
            flow_value, _ = nx.maximum_flow(flow_graph, self.source, self.sink, capacity='weight')
            
            if self.target_flow is not None:
                # Minimize difference from target flow
                return -abs(flow_value - self.target_flow)
            else:
                # Maximize flow
                return flow_value
                
        except Exception:
            return -np.inf
    
    def get_flow_metrics(self, solution: np.ndarray) -> Dict[str, Any]:
        """Get flow network metrics."""
        try:
            flow_graph = self.solution_to_graph(solution)
            
            # Calculate max flow
            flow_value, flow_dict = nx.maximum_flow(flow_graph, self.source, self.sink, capacity='weight')
            
            # Calculate min cut
            cut_value, (reachable, non_reachable) = nx.minimum_cut(flow_graph, self.source, self.sink, capacity='weight')
            
            metrics = {
                "max_flow": flow_value,
                "min_cut": cut_value,
                "source_partition_size": len(reachable),
                "sink_partition_size": len(non_reachable),
                "total_capacity": sum(solution),
                "average_capacity": np.mean(solution),
                "capacity_utilization": flow_value / sum(solution) if sum(solution) > 0 else 0
            }
            
            return metrics
            
        except Exception as e:
            return {"error": str(e)}