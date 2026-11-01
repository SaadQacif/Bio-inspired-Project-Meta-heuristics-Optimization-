#!/usr/bin/env python3
"""
Comprehensive Graph Optimization Demo
=====================================

This script demonstrates the full graph optimization capabilities
of the ABC framework with real-world examples and detailed analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
import os
from typing import Dict, Any, List

# Try to import framework components
try:
    # Core ABC algorithms
    from abc_framework.core.enhanced_abc import EnhancedABC
    from abc_framework.core.base_abc import BaseABC
    
    # Graph optimization (if available)
    try:
        import networkx as nx
        from abc_framework.problems.graph_problems import GraphCutProblem, MaxFlowMinCutProblem
        from abc_framework.problems.graph_recommender import GraphRecommenderProblem
        from abc_framework.core.graph_abc import GraphEnhancedABC, GraphRLABC
        from abc_framework.experiments.graph_visualization import GraphOptimizationVisualizer
        GRAPH_OPTIMIZATION_AVAILABLE = True
    except ImportError:
        GRAPH_OPTIMIZATION_AVAILABLE = False
        nx = None
    
    FRAMEWORK_AVAILABLE = True
except ImportError as e:
    print(f"❌ Framework import error: {e}")
    FRAMEWORK_AVAILABLE = False
    GRAPH_OPTIMIZATION_AVAILABLE = False

class GraphOptimizationDemo:
    """Comprehensive demonstration of graph optimization capabilities"""
    
    def __init__(self):
        self.results = {}
        self.visualization_files = []
        
        # Create results directory
        os.makedirs('demo_results', exist_ok=True)
        
        if GRAPH_OPTIMIZATION_AVAILABLE:
            self.visualizer = GraphOptimizationVisualizer()
        else:
            self.visualizer = None
    
    def create_social_network(self, num_nodes: int = 30) -> nx.Graph:
        """Create a realistic social network graph"""
        if not GRAPH_OPTIMIZATION_AVAILABLE:
            return None
        
        # Create a graph with community structure (like a social network)
        G = nx.Graph()
        
        # Create 3 communities
        community_size = num_nodes // 3
        communities = [
            list(range(0, community_size)),
            list(range(community_size, 2 * community_size)),
            list(range(2 * community_size, num_nodes))
        ]
        
        # Add intra-community edges (high probability)
        for community in communities:
            for i in community:
                for j in community:
                    if i < j and np.random.random() < 0.6:
                        G.add_edge(i, j, weight=np.random.uniform(0.7, 1.0))
        
        # Add inter-community edges (low probability)
        for i in range(len(communities)):
            for j in range(i + 1, len(communities)):
                comm1, comm2 = communities[i], communities[j]
                for node1 in comm1:
                    for node2 in comm2:
                        if np.random.random() < 0.05:  # Low inter-community connectivity
                            G.add_edge(node1, node2, weight=np.random.uniform(0.1, 0.3))
        
        return G
    
    def demo_community_detection(self) -> Dict[str, Any]:
        """Demonstrate community detection using graph cuts"""
        if not GRAPH_OPTIMIZATION_AVAILABLE:
            print("⚠️  Graph optimization not available")
            return {}
        
        print("\n🏘️  Community Detection Demo")
        print("=" * 40)
        
        # Create social network
        G = self.create_social_network(30)
        print(f"Created social network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        # Test different algorithms
        algorithms = {
            "Enhanced ABC": EnhancedABC,
            "Graph Enhanced ABC": GraphEnhancedABC if GRAPH_OPTIMIZATION_AVAILABLE else EnhancedABC
        }
        
        results = {}
        
        for alg_name, AlgorithmClass in algorithms.items():
            print(f"\n🧠 Testing {alg_name}...")
            
            # Create graph cut problem for 3 communities
            cut_problem = GraphCutProblem(
                graph=G,
                cut_type="normalized_cut",
                num_clusters=3,
                constraints={"connected": False}
            )
            
            # Setup algorithm
            if "Graph" in alg_name and GRAPH_OPTIMIZATION_AVAILABLE:
                abc = AlgorithmClass(
                    num_bees=25,
                    bounds=cut_problem.bounds,
                    objective_function=cut_problem.evaluate,
                    graph_problem=cut_problem,
                    max_iterations=40,
                    is_minimize=False
                )
            else:
                abc = AlgorithmClass(
                    num_bees=25,
                    bounds=cut_problem.bounds,
                    objective_function=cut_problem.evaluate,
                    max_iterations=40,
                    is_minimize=False
                )
            
            # Run optimization
            start_time = time.time()
            best_solution, best_fitness = abc.optimize()
            optimization_time = time.time() - start_time
            
            # Get metrics
            cut_metrics = cut_problem.get_cut_metrics(best_solution)
            
            results[alg_name] = {
                "best_solution": best_solution,
                "best_fitness": best_fitness,
                "optimization_time": optimization_time,
                "cut_metrics": cut_metrics,
                "convergence_history": getattr(abc, 'convergence_history', [])
            }
            
            print(f"   ✅ Normalized cut: {cut_metrics.get('normalized_cut', 'N/A'):.4f}")
            print(f"   ⏱️  Time: {optimization_time:.2f}s")
        
        # Visualize results
        self._visualize_community_detection(G, results)
        
        return {
            "type": "community_detection",
            "graph": G,
            "results": results
        }
    
    def demo_recommendation_optimization(self) -> Dict[str, Any]:
        """Demonstrate recommender system optimization"""
        if not GRAPH_OPTIMIZATION_AVAILABLE:
            print("⚠️  Graph optimization not available")
            return {}
        
        print("\n🎬 Movie Recommendation Demo")
        print("=" * 35)
        
        # Create realistic movie rating data
        np.random.seed(42)
        num_users, num_movies = 40, 25
        
        # Create user preferences (genres)
        genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance']
        user_genre_prefs = np.random.dirichlet([1] * len(genres), num_users)
        movie_genres = np.random.dirichlet([1] * len(genres), num_movies)
        
        # Generate ratings based on genre preferences
        ratings = np.dot(user_genre_prefs, movie_genres.T) * 4 + 1
        ratings += np.random.normal(0, 0.3, ratings.shape)
        ratings = np.clip(ratings, 1, 5)
        
        # Apply sparsity (users haven't seen all movies)
        observed_mask = np.random.random((num_users, num_movies)) < 0.25
        ratings[~observed_mask] = 0
        
        # Ensure each user and movie has some ratings
        for i in range(num_users):
            if np.sum(ratings[i, :] > 0) == 0:
                j = np.random.randint(num_movies)
                ratings[i, j] = np.random.uniform(1, 5)
        
        for j in range(num_movies):
            if np.sum(ratings[:, j] > 0) == 0:
                i = np.random.randint(num_users)
                ratings[i, j] = np.random.uniform(1, 5)
        
        print(f"Created movie rating dataset:")
        print(f"   👥 Users: {num_users}")
        print(f"   🎬 Movies: {num_movies}")
        print(f"   📊 Sparsity: {np.sum(ratings == 0) / ratings.size:.1%}")
        print(f"   ⭐ Avg rating: {np.mean(ratings[ratings > 0]):.2f}")
        
        # Test different recommendation approaches
        graph_types = ["user_user", "item_item"]
        results = {}
        
        for graph_type in graph_types:
            print(f"\n🔗 Testing {graph_type} collaborative filtering...")
            
            # Create recommender problem
            recommender_problem = GraphRecommenderProblem(
                user_item_matrix=ratings,
                graph_type=graph_type,
                recommendation_metric="rmse",
                test_ratio=0.2,
                similarity_threshold=0.1
            )
            
            # Use appropriate algorithm
            if GRAPH_OPTIMIZATION_AVAILABLE:
                abc = GraphRLABC(
                    num_bees=20,
                    bounds=recommender_problem.bounds,
                    objective_function=recommender_problem.evaluate,
                    graph_problem=recommender_problem,
                    max_iterations=30,
                    is_minimize=False
                )
            else:
                abc = EnhancedABC(
                    num_bees=20,
                    bounds=recommender_problem.bounds,
                    objective_function=recommender_problem.evaluate,
                    max_iterations=30,
                    is_minimize=False
                )
            
            # Run optimization
            start_time = time.time()
            best_solution, best_fitness = abc.optimize()
            optimization_time = time.time() - start_time
            
            # Get metrics
            rec_metrics = recommender_problem.get_recommendation_metrics(best_solution)
            
            results[graph_type] = {
                "best_solution": best_solution,
                "best_fitness": best_fitness,
                "optimization_time": optimization_time,
                "metrics": rec_metrics,
                "convergence_history": getattr(abc, 'convergence_history', [])
            }
            
            print(f"   ✅ RMSE: {rec_metrics.get('rmse', 'N/A'):.4f}")
            print(f"   ✅ MAE: {rec_metrics.get('mae', 'N/A'):.4f}")
            print(f"   ⏱️  Time: {optimization_time:.2f}s")
        
        # Visualize results
        self._visualize_recommendation_results(ratings, results)
        
        return {
            "type": "recommendation",
            "original_matrix": ratings,
            "results": results
        }
    
    def demo_network_flow_optimization(self) -> Dict[str, Any]:
        """Demonstrate network flow optimization"""
        if not GRAPH_OPTIMIZATION_AVAILABLE:
            print("⚠️  Graph optimization not available")
            return {}
        
        print("\n🌊 Network Flow Optimization Demo")
        print("=" * 40)
        
        # Create transportation network
        G = self._create_transportation_network()
        source, sink = 0, G.number_of_nodes() - 1
        
        print(f"Created transportation network:")
        print(f"   🏭 Source: {source}")
        print(f"   🏪 Sink: {sink}")
        print(f"   🛣️  Edges: {G.number_of_edges()}")
        
        # Create max flow problem
        flow_problem = MaxFlowMinCutProblem(
            graph=G,
            source=source,
            sink=sink,
            target_flow=None,
            constraints={}
        )
        
        # Run optimization
        if GRAPH_OPTIMIZATION_AVAILABLE:
            abc = GraphEnhancedABC(
                num_bees=20,
                bounds=flow_problem.bounds,
                objective_function=flow_problem.evaluate,
                graph_problem=flow_problem,
                max_iterations=35,
                is_minimize=False
            )
        else:
            abc = EnhancedABC(
                num_bees=20,
                bounds=flow_problem.bounds,
                objective_function=flow_problem.evaluate,
                max_iterations=35,
                is_minimize=False
            )
        
        start_time = time.time()
        best_solution, best_fitness = abc.optimize()
        optimization_time = time.time() - start_time
        
        # Get flow metrics
        flow_metrics = flow_problem.get_flow_metrics(best_solution)
        
        print(f"\n✅ Flow optimization completed:")
        print(f"   🌊 Max flow: {flow_metrics.get('max_flow', 'N/A'):.2f}")
        print(f"   ✂️  Min cut: {flow_metrics.get('min_cut', 'N/A'):.2f}")
        print(f"   ⏱️  Time: {optimization_time:.2f}s")
        
        # Visualize results
        self._visualize_network_flow(G, best_solution, flow_metrics)
        
        return {
            "type": "network_flow",
            "graph": G,
            "best_solution": best_solution,
            "flow_metrics": flow_metrics,
            "optimization_time": optimization_time
        }
    
    def _create_transportation_network(self) -> nx.DiGraph:
        """Create a transportation network for flow optimization"""
        G = nx.DiGraph()
        
        # Create layered network: source -> warehouses -> distribution centers -> sink
        source = 0
        warehouses = [1, 2, 3]
        distribution_centers = [4, 5]
        sink = 6
        
        # Add all nodes
        G.add_nodes_from([source] + warehouses + distribution_centers + [sink])
        
        # Source to warehouses
        for warehouse in warehouses:
            capacity = np.random.uniform(10, 20)
            G.add_edge(source, warehouse, capacity=capacity)
        
        # Warehouses to distribution centers
        for warehouse in warehouses:
            for dc in distribution_centers:
                capacity = np.random.uniform(5, 15)
                G.add_edge(warehouse, dc, capacity=capacity)
        
        # Distribution centers to sink
        for dc in distribution_centers:
            capacity = np.random.uniform(15, 25)
            G.add_edge(dc, sink, capacity=capacity)
        
        return G
    
    def _visualize_community_detection(self, G, results):
        """Visualize community detection results"""
        fig, axes = plt.subplots(1, len(results) + 1, figsize=(15, 4))
        
        # Original graph
        pos = nx.spring_layout(G, seed=42)
        nx.draw(G, pos, ax=axes[0], node_color='lightgray', 
                node_size=200, with_labels=True, font_size=6)
        axes[0].set_title('Original Network')
        
        # Results for each algorithm
        for idx, (alg_name, result) in enumerate(results.items()):
            ax = axes[idx + 1]
            
            # Assign colors based on clustering
            best_solution = result['best_solution']
            num_clusters = 3
            cluster_assignment = np.digitize(best_solution, 
                                           np.linspace(0, 1, num_clusters + 1)) - 1
            
            colors = ['red', 'blue', 'green']
            node_colors = [colors[cluster_assignment[i] % len(colors)] 
                          for i in range(G.number_of_nodes())]
            
            nx.draw(G, pos, ax=ax, node_color=node_colors, 
                    node_size=200, with_labels=True, font_size=6)
            
            normalized_cut = result['cut_metrics'].get('normalized_cut', 0)
            ax.set_title(f'{alg_name}\nNorm Cut: {normalized_cut:.3f}')
        
        plt.tight_layout()
        filename = 'demo_results/community_detection_comparison.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        
        self.visualization_files.append(filename)
        print(f"📊 Community detection visualization saved: {filename}")
    
    def _visualize_recommendation_results(self, ratings, results):
        """Visualize recommendation optimization results"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Original rating matrix
        im = axes[0, 0].imshow(ratings, cmap='viridis', aspect='auto')
        axes[0, 0].set_title('Original Rating Matrix')
        axes[0, 0].set_xlabel('Movies')
        axes[0, 0].set_ylabel('Users')
        plt.colorbar(im, ax=axes[0, 0], label='Rating')
        
        # Convergence comparison
        for graph_type, result in results.items():
            if result['convergence_history']:
                axes[0, 1].plot(result['convergence_history'], 
                               label=f"{graph_type} CF")
        axes[0, 1].set_title('Optimization Convergence')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Best Fitness')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Performance metrics
        metrics_data = []
        for graph_type, result in results.items():
            metrics = result['metrics']
            metrics_data.append({
                'Method': graph_type.replace('_', '-'),
                'RMSE': metrics.get('rmse', 0),
                'MAE': metrics.get('mae', 0),
                'Precision': metrics.get('precision', 0)
            })
        
        if metrics_data:
            df = pd.DataFrame(metrics_data)
            
            # RMSE comparison
            axes[1, 0].bar(df['Method'], df['RMSE'], color=['skyblue', 'lightcoral'])
            axes[1, 0].set_title('RMSE Comparison')
            axes[1, 0].set_ylabel('RMSE')
            
            # MAE comparison
            axes[1, 1].bar(df['Method'], df['MAE'], color=['lightgreen', 'gold'])
            axes[1, 1].set_title('MAE Comparison')
            axes[1, 1].set_ylabel('MAE')
        
        plt.tight_layout()
        filename = 'demo_results/recommendation_analysis.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        
        self.visualization_files.append(filename)
        print(f"📊 Recommendation analysis saved: {filename}")
    
    def _visualize_network_flow(self, G, best_solution, flow_metrics):
        """Visualize network flow optimization results"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original network
        pos = nx.spring_layout(G, seed=42)
        
        # Get edge capacities
        edge_capacities = [G[u][v]['capacity'] for u, v in G.edges()]
        
        nx.draw(G, pos, ax=ax1, node_color='lightblue', 
                node_size=500, with_labels=True,
                edge_color='gray', width=2)
        ax1.set_title('Transportation Network')
        
        # Optimized flow
        # Use solution to determine flow values (simplified visualization)
        max_capacity = max(edge_capacities)
        edge_widths = [G[u][v]['capacity'] / max_capacity * 5 for u, v in G.edges()]
        
        nx.draw(G, pos, ax=ax2, node_color='orange',
                node_size=500, with_labels=True,
                edge_color='red', width=edge_widths)
        
        max_flow = flow_metrics.get('max_flow', 0)
        ax2.set_title(f'Optimized Flow\nMax Flow: {max_flow:.2f}')
        
        plt.tight_layout()
        filename = 'demo_results/network_flow_optimization.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        
        self.visualization_files.append(filename)
        print(f"📊 Network flow visualization saved: {filename}")
    
    def run_complete_demo(self):
        """Run complete demonstration of all graph optimization features"""
        print("🚀 ABC Graph Optimization Complete Demo")
        print("=" * 50)
        
        if not FRAMEWORK_AVAILABLE:
            print("❌ Framework not available. Please check imports.")
            return
        
        # Store all results
        demo_results = {}
        
        # Run demonstrations
        if GRAPH_OPTIMIZATION_AVAILABLE:
            demo_results['community_detection'] = self.demo_community_detection()
            demo_results['recommendation'] = self.demo_recommendation_optimization()
            demo_results['network_flow'] = self.demo_network_flow_optimization()
        else:
            print("⚠️  Graph optimization features not available.")
            print("   Install dependencies: pip install networkx scipy")
        
        # Create summary report
        self._create_summary_report(demo_results)
        
        print(f"\n🎉 Demo completed!")
        print(f"📁 Results saved in: demo_results/")
        print(f"📊 Generated {len(self.visualization_files)} visualizations")
        
        return demo_results
    
    def _create_summary_report(self, demo_results):
        """Create a summary report of all demo results"""
        summary = []
        
        for demo_type, results in demo_results.items():
            if demo_type == 'community_detection' and results:
                for alg_name, result in results['results'].items():
                    cut_val = result['cut_metrics'].get('normalized_cut', 0)
                    summary.append({
                        'Demo': 'Community Detection',
                        'Algorithm': alg_name,
                        'Metric': 'Normalized Cut',
                        'Value': f"{cut_val:.4f}",
                        'Time (s)': f"{result['optimization_time']:.2f}"
                    })
            
            elif demo_type == 'recommendation' and results:
                for graph_type, result in results['results'].items():
                    rmse = result['metrics'].get('rmse', 0)
                    summary.append({
                        'Demo': 'Recommendation',
                        'Algorithm': f"{graph_type} CF",
                        'Metric': 'RMSE',
                        'Value': f"{rmse:.4f}",
                        'Time (s)': f"{result['optimization_time']:.2f}"
                    })
            
            elif demo_type == 'network_flow' and results:
                max_flow = results['flow_metrics'].get('max_flow', 0)
                summary.append({
                    'Demo': 'Network Flow',
                    'Algorithm': 'Graph ABC',
                    'Metric': 'Max Flow',
                    'Value': f"{max_flow:.2f}",
                    'Time (s)': f"{results['optimization_time']:.2f}"
                })
        
        if summary:
            df = pd.DataFrame(summary)
            print(f"\n📋 Demo Summary:")
            print(df.to_string(index=False))
            
            # Save to CSV
            df.to_csv('demo_results/demo_summary.csv', index=False)
            print(f"\n💾 Summary saved: demo_results/demo_summary.csv")

def main():
    """Run the complete graph optimization demo"""
    demo = GraphOptimizationDemo()
    demo.run_complete_demo()

if __name__ == "__main__":
    main()