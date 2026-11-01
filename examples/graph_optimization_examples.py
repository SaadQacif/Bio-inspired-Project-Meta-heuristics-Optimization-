"""
Comprehensive examples demonstrating graph optimization with ABC algorithms
"""
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
import time
import pandas as pd

# Import framework components
try:
    from abc_framework.problems.graph_problems import GraphCutProblem, MaxFlowMinCutProblem
    from abc_framework.problems.graph_recommender import GraphRecommenderProblem
    from abc_framework.core.graph_abc import GraphEnhancedABC, GraphRLABC
    from abc_framework.core.enhanced_abc import EnhancedABC
    from abc_framework.experiments.graph_visualization import GraphOptimizationVisualizer
except ImportError:
    # Fallback for direct execution
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from abc_framework.problems.graph_problems import GraphCutProblem, MaxFlowMinCutProblem
    from abc_framework.problems.graph_recommender import GraphRecommenderProblem
    from abc_framework.core.graph_abc import GraphEnhancedABC, GraphRLABC
    from abc_framework.core.enhanced_abc import EnhancedABC
    from abc_framework.experiments.graph_visualization import GraphOptimizationVisualizer


class GraphOptimizationExamples:
    """
    Comprehensive examples for graph optimization using ABC algorithms.
    """
    
    def __init__(self):
        self.visualizer = GraphOptimizationVisualizer()
        self.results = {}
    
    def run_graph_cut_example(self, save_plots: bool = True) -> Dict[str, Any]:
        """
        Demonstrate graph cut optimization for clustering.
        
        Args:
            save_plots: Whether to save visualization plots
            
        Returns:
            Dictionary containing results and analysis
        """
        print("🔪 Running Graph Cut Optimization Example")
        print("=" * 50)
        
        # Create example graph (community structure)
        G = self._create_community_graph()
        print(f"Created graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
        
        # Create graph cut problem
        cut_problem = GraphCutProblem(
            graph=G,
            cut_type="normalized_cut",
            num_clusters=3,
            constraints={"connected": False}
        )
        
        print(f"Graph cut problem: {cut_problem.cut_type}, {cut_problem.num_clusters} clusters")
        
        # Test different algorithms
        algorithms = {
            "Enhanced ABC": GraphEnhancedABC,
            "Graph RL-ABC": GraphRLABC,
            "Standard ABC": EnhancedABC
        }
        
        results = {}
        
        for alg_name, AlgorithmClass in algorithms.items():
            print(f"\n🧠 Testing {alg_name}...")
            
            start_time = time.time()
            
            if AlgorithmClass in [GraphEnhancedABC, GraphRLABC]:
                # Graph-aware algorithms
                abc = AlgorithmClass(
                    num_bees=30,
                    bounds=cut_problem.bounds,
                    objective_function=cut_problem.evaluate,
                    graph_problem=cut_problem,
                    max_iterations=50,
                    is_minimize=False  # Maximizing negative cut (minimizing cut)
                )
            else:
                # Standard algorithm
                abc = AlgorithmClass(
                    num_bees=30,
                    bounds=cut_problem.bounds,
                    objective_function=cut_problem.evaluate,
                    max_iterations=50,
                    is_minimize=False
                )
            
            # Run optimization
            best_solution, best_fitness = abc.optimize()
            optimization_time = time.time() - start_time
            
            # Get detailed metrics
            cut_metrics = cut_problem.get_cut_metrics(best_solution)
            
            results[alg_name] = {
                "algorithm": alg_name,
                "best_solution": best_solution,
                "best_fitness": best_fitness,
                "convergence_history": getattr(abc, 'convergence_history', []),
                "optimization_time": optimization_time,
                "cut_metrics": cut_metrics
            }
            
            # Add graph-specific stats if available
            if hasattr(abc, 'get_graph_optimization_stats'):
                results[alg_name]["graph_stats"] = abc.get_graph_optimization_stats()
            
            print(f"   ✅ Best fitness: {best_fitness:.4f}")
            print(f"   ⏱️  Time: {optimization_time:.2f}s")
            print(f"   📊 Normalized cut: {cut_metrics.get('normalized_cut', 'N/A'):.4f}")
        
        # Create comprehensive analysis
        print(f"\n📈 Analysis Summary:")
        
        best_algorithm = max(results.keys(), key=lambda k: results[k]['best_fitness'])
        print(f"🏆 Best algorithm: {best_algorithm}")
        print(f"   Best fitness: {results[best_algorithm]['best_fitness']:.4f}")
        print(f"   Best normalized cut: {results[best_algorithm]['cut_metrics'].get('normalized_cut', 'N/A'):.4f}")
        
        # Visualizations
        if save_plots:
            print(f"\n🎨 Creating visualizations...")
            
            # Plot optimization progress
            optimization_results = list(results.values())
            self.visualizer.plot_graph_optimization_progress(
                optimization_results, 
                "graph_cut_optimization_progress.png"
            )
            
            # Plot best result graph structure
            best_result = results[best_algorithm]
            best_graph = cut_problem.solution_to_graph(best_result['best_solution'])
            
            self.visualizer.plot_graph_structure(
                best_graph,
                best_result['best_solution'],
                "node_selection",
                f"Best Graph Cut Result ({best_algorithm})",
                "graph_cut_result.png"
            )
            
            # Plot cut analysis
            cut_analysis_data = {
                "original_graph": G,
                "best_solution": best_result['best_solution'],
                "convergence_history": best_result['convergence_history'],
                "cut_metrics": best_result['cut_metrics']
            }
            
            self.visualizer.plot_graph_cut_analysis(
                cut_analysis_data,
                "graph_cut_analysis.png"
            )
        
        return {
            "type": "graph_cut",
            "results": results,
            "original_graph": G,
            "problem": cut_problem
        }
    
    def run_recommender_system_example(self, save_plots: bool = True) -> Dict[str, Any]:
        """
        Demonstrate graph-based recommender system optimization.
        
        Args:
            save_plots: Whether to save visualization plots
            
        Returns:
            Dictionary containing results and analysis
        """
        print("\n🎯 Running Graph-Based Recommender System Example")
        print("=" * 55)
        
        # Create synthetic user-item rating matrix
        user_item_matrix = self._create_synthetic_ratings(num_users=50, num_items=30, sparsity=0.8)
        print(f"Created rating matrix: {user_item_matrix.shape[0]} users × {user_item_matrix.shape[1]} items")
        print(f"Sparsity: {np.sum(user_item_matrix == 0) / user_item_matrix.size:.2%}")
        
        # Test different graph types
        graph_types = ["user_user", "item_item"]
        results = {}
        
        for graph_type in graph_types:
            print(f"\n🔗 Testing {graph_type} collaborative filtering...")
            
            # Create recommender problem
            recommender_problem = GraphRecommenderProblem(
                user_item_matrix=user_item_matrix,
                graph_type=graph_type,
                recommendation_metric="rmse",
                test_ratio=0.2,
                similarity_threshold=0.1
            )
            
            print(f"Problem dimensions: {recommender_problem.dimensions}")
            print(f"Graph type: {graph_type}")
            
            # Test algorithms
            algorithms = {
                "Graph Enhanced ABC": GraphEnhancedABC,
                "Graph RL-ABC": GraphRLABC
            }
            
            graph_results = {}
            
            for alg_name, AlgorithmClass in algorithms.items():
                print(f"  🧠 Testing {alg_name}...")
                
                start_time = time.time()
                
                abc = AlgorithmClass(
                    num_bees=25,
                    bounds=recommender_problem.bounds,
                    objective_function=recommender_problem.evaluate,
                    graph_problem=recommender_problem,
                    max_iterations=30,
                    is_minimize=False  # Maximizing negative error
                )
                
                # Run optimization
                best_solution, best_fitness = abc.optimize()
                optimization_time = time.time() - start_time
                
                # Get detailed metrics
                rec_metrics = recommender_problem.get_recommendation_metrics(best_solution)
                predictions = recommender_problem.solution_to_predictions(best_solution)
                
                graph_results[alg_name] = {
                    "algorithm": alg_name,
                    "best_solution": best_solution,
                    "best_fitness": best_fitness,
                    "convergence_history": getattr(abc, 'convergence_history', []),
                    "optimization_time": optimization_time,
                    "metrics": rec_metrics,
                    "predictions": predictions
                }
                
                print(f"     ✅ RMSE: {rec_metrics.get('rmse', 'N/A'):.4f}")
                print(f"     ✅ MAE: {rec_metrics.get('mae', 'N/A'):.4f}")
                print(f"     ✅ Precision: {rec_metrics.get('precision', 'N/A'):.4f}")
                print(f"     ⏱️  Time: {optimization_time:.2f}s")
            
            results[graph_type] = graph_results
        
        # Compare results
        print(f"\n📈 Recommender System Analysis:")
        
        best_config = None
        best_rmse = float('inf')
        
        for graph_type, graph_results in results.items():
            for alg_name, result in graph_results.items():
                rmse = result['metrics'].get('rmse', float('inf'))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_config = f"{graph_type} + {alg_name}"
        
        print(f"🏆 Best configuration: {best_config}")
        print(f"   Best RMSE: {best_rmse:.4f}")
        
        # Visualizations
        if save_plots:
            print(f"\n🎨 Creating recommender visualizations...")
            
            # Plot analysis for best configuration
            graph_type, alg_name = best_config.split(" + ")
            best_result = results[graph_type][alg_name]
            
            recommender_analysis_data = {
                "metrics": best_result['metrics'],
                "convergence_history": best_result['convergence_history'],
                "predictions": best_result['predictions'],
                "original_matrix": user_item_matrix
            }
            
            self.visualizer.plot_recommender_analysis(
                recommender_analysis_data,
                "recommender_system_analysis.png"
            )
            
            # Plot optimization progress comparison
            all_results = []
            for graph_type, graph_results in results.items():
                for alg_name, result in graph_results.items():
                    result_copy = result.copy()
                    result_copy["algorithm"] = f"{graph_type}_{alg_name}"
                    all_results.append(result_copy)
            
            self.visualizer.plot_graph_optimization_progress(
                all_results,
                "recommender_optimization_progress.png"
            )
        
        return {
            "type": "recommender",
            "results": results,
            "original_matrix": user_item_matrix,
            "best_config": best_config
        }
    
    def run_max_flow_example(self, save_plots: bool = True) -> Dict[str, Any]:
        """
        Demonstrate max flow / min cut optimization.
        
        Args:
            save_plots: Whether to save visualization plots
            
        Returns:
            Dictionary containing results and analysis
        """
        print("\n🌊 Running Max Flow / Min Cut Example")
        print("=" * 40)
        
        # Create flow network
        G = self._create_flow_network()
        source, sink = 0, G.number_of_nodes() - 1
        
        print(f"Created flow network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        print(f"Source: {source}, Sink: {sink}")
        
        # Create max flow problem
        flow_problem = MaxFlowMinCutProblem(
            graph=G,
            source=source,
            sink=sink,
            target_flow=None,  # Maximize flow
            constraints={}
        )
        
        print(f"Optimization dimensions: {flow_problem.dimensions}")
        
        # Test algorithms
        algorithms = {
            "Graph Enhanced ABC": GraphEnhancedABC,
            "Standard ABC": EnhancedABC
        }
        
        results = {}
        
        for alg_name, AlgorithmClass in algorithms.items():
            print(f"\n🧠 Testing {alg_name}...")
            
            start_time = time.time()
            
            if AlgorithmClass == GraphEnhancedABC:
                abc = AlgorithmClass(
                    num_bees=20,
                    bounds=flow_problem.bounds,
                    objective_function=flow_problem.evaluate,
                    graph_problem=flow_problem,
                    max_iterations=40,
                    is_minimize=False  # Maximizing flow
                )
            else:
                abc = AlgorithmClass(
                    num_bees=20,
                    bounds=flow_problem.bounds,
                    objective_function=flow_problem.evaluate,
                    max_iterations=40,
                    is_minimize=False
                )
            
            # Run optimization
            best_solution, best_fitness = abc.optimize()
            optimization_time = time.time() - start_time
            
            # Get flow metrics
            flow_metrics = flow_problem.get_flow_metrics(best_solution)
            
            results[alg_name] = {
                "algorithm": alg_name,
                "best_solution": best_solution,
                "best_fitness": best_fitness,
                "convergence_history": getattr(abc, 'convergence_history', []),
                "optimization_time": optimization_time,
                "flow_metrics": flow_metrics
            }
            
            print(f"   ✅ Max flow: {flow_metrics.get('max_flow', 'N/A'):.4f}")
            print(f"   ✅ Min cut: {flow_metrics.get('min_cut', 'N/A'):.4f}")
            print(f"   ⏱️  Time: {optimization_time:.2f}s")
        
        # Analysis
        print(f"\n📈 Flow Network Analysis:")
        best_algorithm = max(results.keys(), key=lambda k: results[k]['best_fitness'])
        print(f"🏆 Best algorithm: {best_algorithm}")
        print(f"   Max flow achieved: {results[best_algorithm]['flow_metrics'].get('max_flow', 'N/A'):.4f}")
        
        # Visualizations
        if save_plots:
            print(f"\n🎨 Creating flow network visualizations...")
            
            # Plot optimization progress
            optimization_results = list(results.values())
            self.visualizer.plot_graph_optimization_progress(
                optimization_results,
                "max_flow_optimization_progress.png"
            )
            
            # Plot network structure with optimized capacities
            best_result = results[best_algorithm]
            optimized_graph = flow_problem.solution_to_graph(best_result['best_solution'])
            
            self.visualizer.plot_graph_structure(
                optimized_graph,
                best_result['best_solution'],
                "edge_weights",
                f"Optimized Flow Network ({best_algorithm})",
                "optimized_flow_network.png"
            )
        
        return {
            "type": "max_flow",
            "results": results,
            "original_graph": G,
            "problem": flow_problem
        }
    
    def run_comprehensive_comparison(self, save_plots: bool = True) -> Dict[str, Any]:
        """
        Run comprehensive comparison across all graph optimization problems.
        
        Args:
            save_plots: Whether to save visualization plots
            
        Returns:
            Complete comparison results
        """
        print("\n🔬 Running Comprehensive Graph Optimization Comparison")
        print("=" * 60)
        
        # Run all examples
        cut_results = self.run_graph_cut_example(save_plots=False)
        recommender_results = self.run_recommender_system_example(save_plots=False)
        flow_results = self.run_max_flow_example(save_plots=False)
        
        # Compile comprehensive results
        comprehensive_results = {
            "graph_cut": cut_results,
            "recommender": recommender_results,
            "max_flow": flow_results
        }
        
        # Create performance summary
        print(f"\n📊 Performance Summary Across All Problems:")
        
        summary_table = []
        
        for problem_type, problem_results in comprehensive_results.items():
            if problem_type == "recommender":
                # Handle nested structure for recommender
                for graph_type, graph_results in problem_results["results"].items():
                    for alg_name, result in graph_results.items():
                        summary_table.append({
                            "Problem": f"{problem_type}_{graph_type}",
                            "Algorithm": alg_name,
                            "Fitness": result["best_fitness"],
                            "Time (s)": result["optimization_time"],
                            "Convergence": len(result["convergence_history"])
                        })
            else:
                # Handle simple structure
                for alg_name, result in problem_results["results"].items():
                    summary_table.append({
                        "Problem": problem_type,
                        "Algorithm": alg_name,
                        "Fitness": result["best_fitness"],
                        "Time (s)": result["optimization_time"],
                        "Convergence": len(result["convergence_history"])
                    })
        
        # Create and display summary DataFrame
        summary_df = pd.DataFrame(summary_table)
        print("\n📋 Summary Table:")
        print(summary_df.to_string(index=False, float_format="%.4f"))
        
        # Algorithm performance analysis
        print(f"\n🏆 Algorithm Performance Analysis:")
        
        alg_performance = {}
        for _, row in summary_df.iterrows():
            alg = row["Algorithm"]
            if alg not in alg_performance:
                alg_performance[alg] = {"fitness": [], "time": [], "problems": 0}
            
            alg_performance[alg]["fitness"].append(row["Fitness"])
            alg_performance[alg]["time"].append(row["Time (s)"])
            alg_performance[alg]["problems"] += 1
        
        for alg, metrics in alg_performance.items():
            avg_fitness = np.mean(metrics["fitness"])
            avg_time = np.mean(metrics["time"])
            print(f"   {alg}:")
            print(f"     Average fitness: {avg_fitness:.4f}")
            print(f"     Average time: {avg_time:.2f}s")
            print(f"     Problems solved: {metrics['problems']}")
        
        # Comprehensive visualizations
        if save_plots:
            print(f"\n🎨 Creating comprehensive visualization report...")
            
            # Prepare data for comprehensive report
            report_data = {
                "optimization_results": [],
                "graph_structures": []
            }
            
            # Add all optimization results
            for problem_type, problem_results in comprehensive_results.items():
                if problem_type == "recommender":
                    for graph_type, graph_results in problem_results["results"].items():
                        for result in graph_results.values():
                            result_copy = result.copy()
                            result_copy["algorithm"] = f"{problem_type}_{graph_type}_{result['algorithm']}"
                            report_data["optimization_results"].append(result_copy)
                else:
                    for result in problem_results["results"].values():
                        result_copy = result.copy()
                        result_copy["algorithm"] = f"{problem_type}_{result['algorithm']}"
                        report_data["optimization_results"].append(result_copy)
            
            # Add specific analyses
            report_data["recommender_results"] = {
                "metrics": recommender_results["results"]["user_user"]["Graph Enhanced ABC"]["metrics"],
                "convergence_history": recommender_results["results"]["user_user"]["Graph Enhanced ABC"]["convergence_history"],
                "predictions": recommender_results["results"]["user_user"]["Graph Enhanced ABC"]["predictions"],
                "original_matrix": recommender_results["original_matrix"]
            }
            
            # Generate comprehensive report
            self.visualizer.create_graph_optimization_report(
                report_data,
                "comprehensive_graph_optimization_report.png"
            )
        
        # Save summary to CSV
        summary_df.to_csv("graph_optimization_summary.csv", index=False)
        print(f"\n💾 Summary saved to: graph_optimization_summary.csv")
        
        return {
            "comprehensive_results": comprehensive_results,
            "summary_table": summary_df,
            "algorithm_performance": alg_performance
        }
    
    def _create_community_graph(self) -> nx.Graph:
        """Create a graph with clear community structure for cut optimization."""
        # Create graph with 3 communities
        G = nx.Graph()
        
        # Community 1: nodes 0-9
        G.add_edges_from([(i, j) for i in range(10) for j in range(i+1, 10) if np.random.random() < 0.7])
        
        # Community 2: nodes 10-19
        G.add_edges_from([(i, j) for i in range(10, 20) for j in range(i+1, 20) if np.random.random() < 0.7])
        
        # Community 3: nodes 20-29
        G.add_edges_from([(i, j) for i in range(20, 30) for j in range(i+1, 30) if np.random.random() < 0.7])
        
        # Add sparse inter-community connections
        for i in range(3):
            for j in range(i+1, 3):
                comm1_nodes = list(range(i*10, (i+1)*10))
                comm2_nodes = list(range(j*10, (j+1)*10))
                
                # Add a few random connections between communities
                for _ in range(3):
                    node1 = np.random.choice(comm1_nodes)
                    node2 = np.random.choice(comm2_nodes)
                    G.add_edge(node1, node2)
        
        return G
    
    def _create_synthetic_ratings(self, num_users: int, num_items: int, sparsity: float) -> np.ndarray:
        """Create synthetic user-item rating matrix with realistic patterns."""
        # Create base preferences for users (latent factors)
        num_factors = 5
        user_factors = np.random.normal(0, 1, (num_users, num_factors))
        item_factors = np.random.normal(0, 1, (num_items, num_factors))
        
        # Generate ratings from latent factors
        ratings = np.dot(user_factors, item_factors.T)
        
        # Add noise and scale to 1-5 range
        ratings += np.random.normal(0, 0.5, ratings.shape)
        ratings = np.clip((ratings - ratings.min()) / (ratings.max() - ratings.min()) * 4 + 1, 1, 5)
        
        # Apply sparsity
        mask = np.random.random(ratings.shape) < sparsity
        ratings[mask] = 0
        
        # Ensure each user and item has at least one rating
        for user in range(num_users):
            if np.sum(ratings[user, :]) == 0:
                item = np.random.randint(num_items)
                ratings[user, item] = np.random.uniform(1, 5)
        
        for item in range(num_items):
            if np.sum(ratings[:, item]) == 0:
                user = np.random.randint(num_users)
                ratings[user, item] = np.random.uniform(1, 5)
        
        return ratings
    
    def _create_flow_network(self) -> nx.Graph:
        """Create a flow network for max flow optimization."""
        G = nx.DiGraph()
        
        # Create layered network: source -> layer1 -> layer2 -> sink
        num_layer1 = 4
        num_layer2 = 3
        
        # Add nodes
        source = 0
        layer1_nodes = list(range(1, 1 + num_layer1))
        layer2_nodes = list(range(1 + num_layer1, 1 + num_layer1 + num_layer2))
        sink = 1 + num_layer1 + num_layer2
        
        G.add_node(source)
        G.add_nodes_from(layer1_nodes)
        G.add_nodes_from(layer2_nodes)
        G.add_node(sink)
        
        # Add edges with initial capacities
        # Source to layer 1
        for node in layer1_nodes:
            G.add_edge(source, node, capacity=1.0)
        
        # Layer 1 to layer 2
        for node1 in layer1_nodes:
            for node2 in layer2_nodes:
                if np.random.random() < 0.7:  # Not fully connected
                    G.add_edge(node1, node2, capacity=1.0)
        
        # Layer 2 to sink
        for node in layer2_nodes:
            G.add_edge(node, sink, capacity=1.0)
        
        return G


def main():
    """Run all graph optimization examples."""
    examples = GraphOptimizationExamples()
    
    print("🚀 Starting Graph Optimization Examples")
    print("=" * 50)
    
    # Run individual examples
    print("\n1️⃣ Graph Cut Optimization")
    cut_results = examples.run_graph_cut_example()
    
    print("\n2️⃣ Recommender System Optimization")
    recommender_results = examples.run_recommender_system_example()
    
    print("\n3️⃣ Max Flow Optimization")
    flow_results = examples.run_max_flow_example()
    
    print("\n4️⃣ Comprehensive Comparison")
    comprehensive_results = examples.run_comprehensive_comparison()
    
    print("\n🎉 All graph optimization examples completed successfully!")
    print("\nGenerated files:")
    print("📊 graph_optimization_summary.csv")
    print("🎨 Various visualization plots (*.png)")
    print("📈 Comprehensive analysis reports")


if __name__ == "__main__":
    main()