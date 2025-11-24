"""
Graph optimization visualization tools for ABC framework
"""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
from typing import List, Dict, Any, Optional, Tuple, Union
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from ..experiments.visualize_results import ResultsVisualizer


class GraphOptimizationVisualizer(ResultsVisualizer):
    """
    Specialized visualizer for graph optimization results.
    
    Extends the base visualizer with graph-specific plotting capabilities.
    """
    
    def __init__(self):
        super().__init__()
        self.graph_color_palettes = {
            'clusters': plt.cm.Set3,
            'weights': plt.cm.viridis,
            'flow': plt.cm.coolwarm,
            'communities': plt.cm.tab10
        }
    
    def plot_graph_optimization_progress(self, 
                                       optimization_results: List[Dict[str, Any]], 
                                       save_path: Optional[str] = None):
        """
        Plot comprehensive graph optimization progress.
        
        Args:
            optimization_results: List of optimization result dictionaries
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Graph Optimization Progress Analysis', fontsize=16, fontweight='bold')
        
        # Extract data from results
        algorithms = []
        convergence_data = []
        graph_metrics_data = []
        
        for result in optimization_results:
            algorithms.append(result.get('algorithm', 'Unknown'))
            convergence_data.append(result.get('convergence_history', []))
            
            # Extract graph metrics if available
            if 'graph_stats' in result and 'graph_metrics_history' in result['graph_stats']:
                graph_metrics_data.append(result['graph_stats']['graph_metrics_history'])
            else:
                graph_metrics_data.append([])
        
        # Plot 1: Convergence comparison
        ax1 = axes[0, 0]
        for i, (alg, conv) in enumerate(zip(algorithms, convergence_data)):
            if conv:
                ax1.plot(conv, label=alg, linewidth=2, alpha=0.8)
        ax1.set_title('Fitness Convergence')
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Fitness Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Graph density evolution
        ax2 = axes[0, 1]
        for i, (alg, metrics) in enumerate(zip(algorithms, graph_metrics_data)):
            if metrics and any('avg_density' in m for m in metrics):
                densities = [m.get('avg_density', 0) for m in metrics]
                ax2.plot(densities, label=alg, linewidth=2, alpha=0.8)
        ax2.set_title('Graph Density Evolution')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Average Density')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Constraint violations
        ax3 = axes[0, 2]
        for i, (alg, metrics) in enumerate(zip(algorithms, graph_metrics_data)):
            if metrics and any('valid_solutions_ratio' in m for m in metrics):
                violation_rates = [1 - m.get('valid_solutions_ratio', 1) for m in metrics]
                ax3.plot(violation_rates, label=alg, linewidth=2, alpha=0.8)
        ax3.set_title('Constraint Violation Rate')
        ax3.set_xlabel('Iteration')
        ax3.set_ylabel('Violation Rate')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Final fitness comparison
        ax4 = axes[1, 0]
        final_fitness = [conv[-1] if conv else 0 for conv in convergence_data]
        bars = ax4.bar(algorithms, final_fitness, alpha=0.7, 
                      color=plt.cm.Set2(np.linspace(0, 1, len(algorithms))))
        ax4.set_title('Final Fitness Comparison')
        ax4.set_ylabel('Final Fitness')
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, final_fitness):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Plot 5: Graph metrics heatmap
        ax5 = axes[1, 1]
        if graph_metrics_data and any(metrics for metrics in graph_metrics_data):
            # Create heatmap of final graph metrics
            metric_names = []
            metric_values = []
            
            for metrics in graph_metrics_data:
                if metrics:
                    final_metrics = metrics[-1]
                    for key, value in final_metrics.items():
                        if isinstance(value, (int, float)) and key.startswith('avg_'):
                            if key not in metric_names:
                                metric_names.append(key)
            
            # Build matrix
            heatmap_data = []
            for metrics in graph_metrics_data:
                row = []
                if metrics:
                    final_metrics = metrics[-1]
                    for metric in metric_names:
                        row.append(final_metrics.get(metric, 0))
                else:
                    row = [0] * len(metric_names)
                heatmap_data.append(row)
            
            if heatmap_data and metric_names:
                sns.heatmap(heatmap_data, annot=True, cmap='viridis',
                           xticklabels=[m.replace('avg_', '') for m in metric_names],
                           yticklabels=algorithms, ax=ax5, fmt='.3f')
                ax5.set_title('Final Graph Metrics')
            else:
                ax5.text(0.5, 0.5, 'No graph metrics available', 
                        transform=ax5.transAxes, ha='center', va='center')
                ax5.set_title('Graph Metrics (Unavailable)')
        else:
            ax5.text(0.5, 0.5, 'No graph metrics available', 
                    transform=ax5.transAxes, ha='center', va='center')
            ax5.set_title('Graph Metrics (Unavailable)')
        
        # Plot 6: Performance summary
        ax6 = axes[1, 2]
        # Calculate performance metrics
        performance_metrics = []
        for i, conv in enumerate(convergence_data):
            if conv:
                initial_fitness = conv[0]
                final_fitness = conv[-1]
                improvement = (final_fitness - initial_fitness) / abs(initial_fitness) if initial_fitness != 0 else 0
                convergence_speed = len(conv)  # Iterations to converge
                performance_metrics.append([improvement, 1/convergence_speed])
            else:
                performance_metrics.append([0, 0])
        
        if performance_metrics:
            scatter = ax6.scatter([p[0] for p in performance_metrics], 
                                [p[1] for p in performance_metrics],
                                c=range(len(algorithms)), 
                                s=100, alpha=0.7, cmap='Set1')
            
            # Add algorithm labels
            for i, alg in enumerate(algorithms):
                ax6.annotate(alg, (performance_metrics[i][0], performance_metrics[i][1]),
                           xytext=(5, 5), textcoords='offset points', fontsize=8)
            
            ax6.set_xlabel('Relative Improvement')
            ax6.set_ylabel('Convergence Speed (1/iterations)')
            ax6.set_title('Algorithm Performance Summary')
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Graph optimization progress plot saved to {save_path}")
        
        plt.show()
    
    def plot_graph_structure(self, 
                           graph: nx.Graph, 
                           solution: Optional[np.ndarray] = None,
                           optimization_type: str = "edge_weights",
                           title: str = "Graph Structure",
                           save_path: Optional[str] = None):
        """
        Visualize graph structure with optimization results.
        
        Args:
            graph: NetworkX graph to visualize
            solution: Optimization solution to highlight
            optimization_type: Type of optimization problem
            title: Plot title
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        # Determine layout
        if graph.number_of_nodes() < 100:
            if graph.number_of_nodes() < 20:
                pos = nx.spring_layout(graph, k=2, iterations=50)
            else:
                pos = nx.spring_layout(graph, k=1, iterations=30)
        else:
            # For large graphs, use faster layout
            pos = nx.spring_layout(graph, k=0.5, iterations=20)
        
        # Customize visualization based on optimization type
        if optimization_type == "edge_weights" and solution is not None:
            self._plot_weighted_edges(graph, pos, solution, ax)
        
        elif optimization_type == "node_selection" and solution is not None:
            self._plot_clustered_nodes(graph, pos, solution, ax)
        
        else:
            # Default visualization
            nx.draw(graph, pos, ax=ax, node_color='lightblue', 
                   node_size=300, edge_color='gray', alpha=0.7)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Graph structure plot saved to {save_path}")
        
        plt.show()
    
    def _plot_weighted_edges(self, graph: nx.Graph, pos: Dict, solution: np.ndarray, ax):
        """Plot graph with edge weights visualization."""
        # Draw nodes
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color='lightblue', 
                              node_size=300, alpha=0.8)
        
        # Draw node labels
        nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)
        
        # Draw edges with weights
        edges = list(graph.edges())
        if len(solution) == len(edges):
            # Normalize weights for color mapping
            weights = solution
            if np.max(weights) > np.min(weights):
                normalized_weights = (weights - np.min(weights)) / (np.max(weights) - np.min(weights))
            else:
                normalized_weights = np.ones_like(weights)
            
            # Draw edges with varying thickness and color
            for i, (u, v) in enumerate(edges):
                weight = weights[i]
                if weight > 0.01:  # Only draw edges with significant weight
                    color = plt.cm.viridis(normalized_weights[i])
                    width = 1 + 4 * normalized_weights[i]  # Width 1-5
                    ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], 
                           color=color, linewidth=width, alpha=0.7)
            
            # Add colorbar
            sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, 
                                     norm=plt.Normalize(vmin=np.min(weights), 
                                                       vmax=np.max(weights)))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
            cbar.set_label('Edge Weight', rotation=270, labelpad=15)
        else:
            # Default edge drawing
            nx.draw_networkx_edges(graph, pos, ax=ax, edge_color='gray', alpha=0.5)
    
    def _plot_clustered_nodes(self, graph: nx.Graph, pos: Dict, solution: np.ndarray, ax):
        """Plot graph with node clustering visualization."""
        # Determine cluster assignments
        if len(solution) == graph.number_of_nodes():
            cluster_assignments = np.round(solution).astype(int)
            num_clusters = len(np.unique(cluster_assignments))
            
            # Generate colors for clusters
            colors = plt.cm.Set3(np.linspace(0, 1, num_clusters))
            
            # Draw nodes colored by cluster
            node_list = list(graph.nodes())
            node_colors = [colors[cluster_assignments[i]] for i in range(len(node_list))]
            
            nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, 
                                  node_size=500, alpha=0.8)
            
            # Draw edges
            nx.draw_networkx_edges(graph, pos, ax=ax, edge_color='gray', 
                                  alpha=0.3, width=1)
            
            # Draw node labels
            nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_weight='bold')
            
            # Create legend
            legend_elements = [mpatches.Patch(color=colors[i], label=f'Cluster {i}') 
                             for i in range(num_clusters)]
            ax.legend(handles=legend_elements, loc='upper right')
        else:
            # Default visualization if solution doesn't match
            nx.draw(graph, pos, ax=ax, node_color='lightblue', 
                   node_size=300, edge_color='gray', alpha=0.7)
    
    def plot_recommender_analysis(self, 
                                recommender_results: Dict[str, Any],
                                save_path: Optional[str] = None):
        """
        Plot recommender system analysis results.
        
        Args:
            recommender_results: Dictionary containing recommender optimization results
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Graph-Based Recommender System Analysis', fontsize=16, fontweight='bold')
        
        # Extract metrics
        metrics = recommender_results.get('metrics', {})
        convergence = recommender_results.get('convergence_history', [])
        predictions = recommender_results.get('predictions', None)
        user_item_matrix = recommender_results.get('original_matrix', None)
        
        # Plot 1: Convergence
        ax1 = axes[0, 0]
        if convergence:
            ax1.plot(convergence, linewidth=2, color='blue', alpha=0.8)
            ax1.set_title('Recommendation Quality Convergence')
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Fitness (Negative Error)')
            ax1.grid(True, alpha=0.3)
        
        # Plot 2: Metrics comparison
        ax2 = axes[0, 1]
        metric_names = ['rmse', 'mae', 'precision', 'recall', 'f1']
        metric_values = [metrics.get(name, 0) for name in metric_names]
        
        bars = ax2.bar(metric_names, metric_values, alpha=0.7, 
                      color=plt.cm.Set2(np.linspace(0, 1, len(metric_names))))
        ax2.set_title('Recommendation Metrics')
        ax2.set_ylabel('Metric Value')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars, metric_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 3: Coverage analysis
        ax3 = axes[0, 2]
        coverage_metrics = ['prediction_coverage', 'user_coverage', 'item_coverage']
        coverage_values = [metrics.get(name, 0) for name in coverage_metrics]
        
        wedges, texts, autotexts = ax3.pie(coverage_values, labels=coverage_metrics, 
                                          autopct='%1.1f%%', startangle=90,
                                          colors=plt.cm.Pastel1(np.linspace(0, 1, 3)))
        ax3.set_title('Coverage Analysis')
        
        # Plot 4: Original rating matrix heatmap
        ax4 = axes[1, 0]
        if user_item_matrix is not None:
            # Sample for visualization if too large
            if user_item_matrix.shape[0] > 50 or user_item_matrix.shape[1] > 50:
                sample_users = min(50, user_item_matrix.shape[0])
                sample_items = min(50, user_item_matrix.shape[1])
                user_indices = np.random.choice(user_item_matrix.shape[0], sample_users, replace=False)
                item_indices = np.random.choice(user_item_matrix.shape[1], sample_items, replace=False)
                sample_matrix = user_item_matrix[np.ix_(user_indices, item_indices)]
            else:
                sample_matrix = user_item_matrix
            
            sns.heatmap(sample_matrix, ax=ax4, cmap='viridis', cbar=True,
                       xticklabels=False, yticklabels=False)
            ax4.set_title('Original Rating Matrix (Sample)')
            ax4.set_xlabel('Items')
            ax4.set_ylabel('Users')
        
        # Plot 5: Predicted rating matrix heatmap
        ax5 = axes[1, 1]
        if predictions is not None:
            # Sample for visualization if too large
            if predictions.shape[0] > 50 or predictions.shape[1] > 50:
                sample_users = min(50, predictions.shape[0])
                sample_items = min(50, predictions.shape[1])
                user_indices = np.random.choice(predictions.shape[0], sample_users, replace=False)
                item_indices = np.random.choice(predictions.shape[1], sample_items, replace=False)
                sample_predictions = predictions[np.ix_(user_indices, item_indices)]
            else:
                sample_predictions = predictions
            
            sns.heatmap(sample_predictions, ax=ax5, cmap='viridis', cbar=True,
                       xticklabels=False, yticklabels=False)
            ax5.set_title('Predicted Rating Matrix (Sample)')
            ax5.set_xlabel('Items')
            ax5.set_ylabel('Users')
        
        # Plot 6: Rating distribution comparison
        ax6 = axes[1, 2]
        if user_item_matrix is not None and predictions is not None:
            # Get non-zero ratings
            original_ratings = user_item_matrix[user_item_matrix > 0].flatten()
            predicted_ratings = predictions[predictions > 0].flatten()
            
            # Plot histograms
            ax6.hist(original_ratings, bins=20, alpha=0.6, label='Original', 
                    color='blue', density=True)
            ax6.hist(predicted_ratings, bins=20, alpha=0.6, label='Predicted', 
                    color='red', density=True)
            
            ax6.set_title('Rating Distribution Comparison')
            ax6.set_xlabel('Rating Value')
            ax6.set_ylabel('Density')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Recommender analysis plot saved to {save_path}")
        
        plt.show()
    
    def plot_graph_cut_analysis(self, 
                              cut_results: Dict[str, Any],
                              save_path: Optional[str] = None):
        """
        Plot graph cut optimization analysis.
        
        Args:
            cut_results: Dictionary containing graph cut optimization results
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Graph Cut Optimization Analysis', fontsize=16, fontweight='bold')
        
        # Extract data
        graph = cut_results.get('original_graph')
        best_solution = cut_results.get('best_solution')
        convergence = cut_results.get('convergence_history', [])
        cut_metrics = cut_results.get('cut_metrics', {})
        
        # Plot 1: Convergence
        ax1 = axes[0, 0]
        if convergence:
            ax1.plot(convergence, linewidth=2, color='blue', alpha=0.8)
            ax1.set_title('Cut Quality Convergence')
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Fitness (Negative Cut Value)')
            ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cut metrics comparison
        ax2 = axes[0, 1]
        if cut_metrics:
            metric_names = list(cut_metrics.keys())
            metric_values = list(cut_metrics.values())
            
            # Filter numeric metrics
            numeric_metrics = [(name, value) for name, value in zip(metric_names, metric_values) 
                             if isinstance(value, (int, float))]
            
            if numeric_metrics:
                names, values = zip(*numeric_metrics)
                bars = ax2.bar(names, values, alpha=0.7, 
                              color=plt.cm.Set1(np.linspace(0, 1, len(names))))
                ax2.set_title('Cut Quality Metrics')
                ax2.set_ylabel('Metric Value')
                ax2.tick_params(axis='x', rotation=45)
                
                # Add value labels
                for bar, value in zip(bars, values):
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 3: Original graph
        ax3 = axes[1, 0]
        if graph:
            pos = nx.spring_layout(graph, seed=42)
            nx.draw(graph, pos, ax=ax3, node_color='lightblue', 
                   node_size=300, edge_color='gray', alpha=0.7)
            ax3.set_title('Original Graph')
            ax3.axis('off')
        
        # Plot 4: Graph with cuts/clusters
        ax4 = axes[1, 1]
        if graph and best_solution is not None:
            pos = nx.spring_layout(graph, seed=42)
            
            # Determine clusters from solution
            cluster_assignments = np.round(best_solution).astype(int)
            num_clusters = len(np.unique(cluster_assignments))
            
            # Color nodes by cluster
            colors = plt.cm.Set3(np.linspace(0, 1, num_clusters))
            node_list = list(graph.nodes())
            node_colors = [colors[cluster_assignments[i] % len(colors)] for i in range(len(node_list))]
            
            nx.draw_networkx_nodes(graph, pos, ax=ax4, node_color=node_colors, 
                                  node_size=500, alpha=0.8)
            nx.draw_networkx_edges(graph, pos, ax=ax4, edge_color='gray', 
                                  alpha=0.3, width=1)
            
            ax4.set_title(f'Graph Cut Result ({num_clusters} clusters)')
            ax4.axis('off')
            
            # Add legend
            legend_elements = [mpatches.Patch(color=colors[i], label=f'Cluster {i}') 
                             for i in range(min(num_clusters, len(colors)))]
            ax4.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Graph cut analysis plot saved to {save_path}")
        
        plt.show()
    
    def create_graph_optimization_report(self, 
                                       results_data: Dict[str, Any],
                                       save_path: Optional[str] = None):
        """
        Create comprehensive graph optimization report with multiple visualizations.
        
        Args:
            results_data: Complete results data from graph optimization experiments
            save_path: Base path for saving plots (will add suffixes)
        """
        base_path = save_path.replace('.png', '') if save_path else None
        
        # Plot overall optimization progress
        if 'optimization_results' in results_data:
            progress_path = f"{base_path}_progress.png" if base_path else None
            self.plot_graph_optimization_progress(results_data['optimization_results'], progress_path)
        
        # Plot recommender analysis if available
        if 'recommender_results' in results_data:
            recommender_path = f"{base_path}_recommender.png" if base_path else None
            self.plot_recommender_analysis(results_data['recommender_results'], recommender_path)
        
        # Plot graph cut analysis if available
        if 'cut_results' in results_data:
            cut_path = f"{base_path}_cuts.png" if base_path else None
            self.plot_graph_cut_analysis(results_data['cut_results'], cut_path)
        
        # Plot individual graph structures if available
        if 'graph_structures' in results_data:
            for i, (graph_data, title) in enumerate(results_data['graph_structures']):
                graph_path = f"{base_path}_graph_{i}.png" if base_path else None
                self.plot_graph_structure(
                    graph_data['graph'], 
                    graph_data.get('solution'),
                    graph_data.get('optimization_type', 'edge_weights'),
                    title, 
                    graph_path
                )
        
        print("Graph optimization report generation completed!")


def create_example_graph_visualizations():
    """Create example visualizations for demonstration."""
    visualizer = GraphOptimizationVisualizer()
    
    # Example 1: Small graph with clusters
    G = nx.karate_club_graph()
    solution = np.random.randint(0, 3, G.number_of_nodes())
    
    visualizer.plot_graph_structure(
        G, solution, "node_selection", 
        "Example: Karate Club Graph Clustering"
    )
    
    # Example 2: Random graph with edge weights
    G2 = nx.erdos_renyi_graph(20, 0.3)
    edge_weights = np.random.uniform(0, 1, G2.number_of_edges())
    
    visualizer.plot_graph_structure(
        G2, edge_weights, "edge_weights",
        "Example: Random Graph with Edge Weights"
    )


if __name__ == "__main__":
    create_example_graph_visualizations()