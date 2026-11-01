"""
Graph-based recommender system optimization using ABC algorithms.

EXPERIMENTAL - not part of the supported ``abc_framework`` API and not
exported from the package top level. Known problems, left unfixed:

* :meth:`GraphRecommenderProblem.evaluate` scores candidates on the held-out
  test ratings, so any optimization run tunes on its own test set and the
  reported error is optimistically biased. There is no validation split.
* The rating split uses the global, unseeded ``numpy.random`` state.
* With ``graph_type="user_item"`` every rating cell, including the test
  cells, is a free variable, so the problem reduces to memorizing the test
  ratings.

Use it only to reproduce the old demos. The tuned graph recommenders in
``notebook/1.RL_ABC.ipynb`` are a separate piece of work.
"""
import warnings

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Any, Optional, Set
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error
from .graph_problems import GraphOptimizationProblem


class GraphRecommenderProblem(GraphOptimizationProblem):
    """
    Graph-based recommender system optimization problem.
    
    Optimizes user-item or user-user relationships represented as graphs
    to improve recommendation quality through collaborative filtering.
    """
    
    def __init__(self, 
                 user_item_matrix: np.ndarray,
                 graph_type: str = "user_item",
                 recommendation_metric: str = "rmse",
                 test_ratio: float = 0.2,
                 similarity_threshold: float = 0.1,
                 constraints: Optional[Dict[str, Any]] = None):
        """
        Initialize graph recommender problem.
        
        Args:
            user_item_matrix: User-item rating matrix (users x items)
            graph_type: Type of graph ("user_item", "user_user", "item_item")
            recommendation_metric: Evaluation metric ("rmse", "mae", "precision", "recall")
            test_ratio: Ratio of ratings to use for testing
            similarity_threshold: Minimum similarity for graph edges
            constraints: Additional constraints
        """
        warnings.warn(
            "GraphRecommenderProblem is experimental: evaluate() scores candidates on the "
            "test split, so optimized test metrics are biased. See the module docstring.",
            UserWarning, stacklevel=2)
        self.user_item_matrix = user_item_matrix
        self.num_users, self.num_items = user_item_matrix.shape
        self.graph_type = graph_type
        self.recommendation_metric = recommendation_metric
        self.similarity_threshold = similarity_threshold
        # Similarity caches must exist before the graph is built (it reads them).
        self._user_similarity_cache = {}
        self._item_similarity_cache = {}

        # Create train/test split
        self.train_matrix, self.test_matrix, self.test_indices = self._create_train_test_split(test_ratio)
        
        # Build initial graph
        self.graph = self._build_initial_graph()
        
        # Determine optimization dimensions based on graph type
        if graph_type == "user_item":
            dimensions = self.num_users * self.num_items
            bounds = [(0.0, 5.0)] * dimensions  # Rating scale 0-5
        elif graph_type == "user_user":
            dimensions = self.num_users * (self.num_users - 1) // 2  # Upper triangular
            bounds = [(0.0, 1.0)] * dimensions  # Similarity values 0-1
        elif graph_type == "item_item":
            dimensions = self.num_items * (self.num_items - 1) // 2
            bounds = [(0.0, 1.0)] * dimensions
        else:
            raise ValueError(f"Unknown graph type: {graph_type}")
        
        super().__init__(self.graph, dimensions, bounds, "edge_weights", constraints)
    
    def _create_train_test_split(self, test_ratio: float) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """Create train/test split from user-item matrix."""
        train_matrix = self.user_item_matrix.copy()
        test_matrix = np.zeros_like(self.user_item_matrix)
        
        # Find all non-zero entries
        non_zero_indices = list(zip(*np.nonzero(self.user_item_matrix)))
        
        # Randomly select test indices
        num_test = int(len(non_zero_indices) * test_ratio)
        test_indices = np.random.choice(len(non_zero_indices), num_test, replace=False)
        test_positions = [non_zero_indices[i] for i in test_indices]
        
        # Move test ratings to test matrix
        for user, item in test_positions:
            test_matrix[user, item] = train_matrix[user, item]
            train_matrix[user, item] = 0
        
        return train_matrix, test_matrix, test_positions
    
    def _build_initial_graph(self) -> nx.Graph:
        """Build initial graph structure based on graph type."""
        G = nx.Graph()
        
        if self.graph_type == "user_item":
            # Bipartite user-item graph
            users = [f"u_{i}" for i in range(self.num_users)]
            items = [f"i_{j}" for j in range(self.num_items)]
            
            G.add_nodes_from(users, bipartite=0)  # User nodes
            G.add_nodes_from(items, bipartite=1)  # Item nodes
            
            # Add edges for existing ratings
            for user in range(self.num_users):
                for item in range(self.num_items):
                    if self.train_matrix[user, item] > 0:
                        G.add_edge(f"u_{user}", f"i_{item}", 
                                 weight=self.train_matrix[user, item],
                                 rating=self.train_matrix[user, item])
        
        elif self.graph_type == "user_user":
            # User similarity graph
            users = [f"u_{i}" for i in range(self.num_users)]
            G.add_nodes_from(users)
            
            # Calculate user similarities
            user_similarities = self._calculate_user_similarities()
            
            for i in range(self.num_users):
                for j in range(i + 1, self.num_users):
                    similarity = user_similarities[i, j]
                    if similarity > self.similarity_threshold:
                        G.add_edge(f"u_{i}", f"u_{j}", weight=similarity, similarity=similarity)
        
        elif self.graph_type == "item_item":
            # Item similarity graph
            items = [f"i_{j}" for j in range(self.num_items)]
            G.add_nodes_from(items)
            
            # Calculate item similarities
            item_similarities = self._calculate_item_similarities()
            
            for i in range(self.num_items):
                for j in range(i + 1, self.num_items):
                    similarity = item_similarities[i, j]
                    if similarity > self.similarity_threshold:
                        G.add_edge(f"i_{i}", f"i_{j}", weight=similarity, similarity=similarity)
        
        return G
    
    def _calculate_user_similarities(self) -> np.ndarray:
        """Calculate user-user cosine similarities."""
        if 'user_similarities' not in self._user_similarity_cache:
            # Use only users with at least one rating
            active_users = np.any(self.train_matrix > 0, axis=1)
            if np.sum(active_users) < 2:
                return np.zeros((self.num_users, self.num_users))
            
            similarities = cosine_similarity(self.train_matrix[active_users])
            
            # Expand to full matrix
            full_similarities = np.zeros((self.num_users, self.num_users))
            active_indices = np.where(active_users)[0]
            
            for i, idx_i in enumerate(active_indices):
                for j, idx_j in enumerate(active_indices):
                    full_similarities[idx_i, idx_j] = similarities[i, j]
            
            self._user_similarity_cache['user_similarities'] = full_similarities
        
        return self._user_similarity_cache['user_similarities']
    
    def _calculate_item_similarities(self) -> np.ndarray:
        """Calculate item-item cosine similarities."""
        if 'item_similarities' not in self._item_similarity_cache:
            # Use only items with at least one rating
            active_items = np.any(self.train_matrix > 0, axis=0)
            if np.sum(active_items) < 2:
                return np.zeros((self.num_items, self.num_items))
            
            similarities = cosine_similarity(self.train_matrix[:, active_items].T)
            
            # Expand to full matrix
            full_similarities = np.zeros((self.num_items, self.num_items))
            active_indices = np.where(active_items)[0]
            
            for i, idx_i in enumerate(active_indices):
                for j, idx_j in enumerate(active_indices):
                    full_similarities[idx_i, idx_j] = similarities[i, j]
            
            self._item_similarity_cache['item_similarities'] = full_similarities
        
        return self._item_similarity_cache['item_similarities']
    
    def solution_to_predictions(self, solution: np.ndarray) -> np.ndarray:
        """
        Convert optimization solution to rating predictions.
        
        Args:
            solution: Optimization solution vector
            
        Returns:
            Predicted rating matrix
        """
        if self.graph_type == "user_item":
            # Direct rating prediction
            predictions = solution.reshape(self.num_users, self.num_items)
            
        elif self.graph_type == "user_user":
            # User-based collaborative filtering
            predictions = self._user_based_predictions(solution)
            
        elif self.graph_type == "item_item":
            # Item-based collaborative filtering
            predictions = self._item_based_predictions(solution)
        
        else:
            raise ValueError(f"Unknown graph type: {self.graph_type}")
        
        return predictions
    
    def _user_based_predictions(self, solution: np.ndarray) -> np.ndarray:
        """Generate predictions using user-based collaborative filtering."""
        # Reconstruct user similarity matrix from solution
        similarities = np.zeros((self.num_users, self.num_users))
        idx = 0
        
        for i in range(self.num_users):
            for j in range(i + 1, self.num_users):
                similarities[i, j] = solution[idx]
                similarities[j, i] = solution[idx]  # Symmetric
                idx += 1
        
        predictions = np.zeros_like(self.train_matrix, dtype=float)
        
        for user in range(self.num_users):
            for item in range(self.num_items):
                if self.train_matrix[user, item] > 0:
                    predictions[user, item] = self.train_matrix[user, item]
                    continue
                
                # Predict based on similar users
                numerator = 0.0
                denominator = 0.0
                
                for other_user in range(self.num_users):
                    if other_user != user and self.train_matrix[other_user, item] > 0:
                        similarity = similarities[user, other_user]
                        if similarity > self.similarity_threshold:
                            numerator += similarity * self.train_matrix[other_user, item]
                            denominator += abs(similarity)
                
                if denominator > 0:
                    predictions[user, item] = numerator / denominator
                else:
                    # Use user's average rating
                    user_ratings = self.train_matrix[user, self.train_matrix[user] > 0]
                    predictions[user, item] = np.mean(user_ratings) if len(user_ratings) > 0 else 0
        
        return predictions
    
    def _item_based_predictions(self, solution: np.ndarray) -> np.ndarray:
        """Generate predictions using item-based collaborative filtering."""
        # Reconstruct item similarity matrix from solution
        similarities = np.zeros((self.num_items, self.num_items))
        idx = 0
        
        for i in range(self.num_items):
            for j in range(i + 1, self.num_items):
                similarities[i, j] = solution[idx]
                similarities[j, i] = solution[idx]  # Symmetric
                idx += 1
        
        predictions = np.zeros_like(self.train_matrix, dtype=float)
        
        for user in range(self.num_users):
            for item in range(self.num_items):
                if self.train_matrix[user, item] > 0:
                    predictions[user, item] = self.train_matrix[user, item]
                    continue
                
                # Predict based on similar items
                numerator = 0.0
                denominator = 0.0
                
                for other_item in range(self.num_items):
                    if other_item != item and self.train_matrix[user, other_item] > 0:
                        similarity = similarities[item, other_item]
                        if similarity > self.similarity_threshold:
                            numerator += similarity * self.train_matrix[user, other_item]
                            denominator += abs(similarity)
                
                if denominator > 0:
                    predictions[user, item] = numerator / denominator
                else:
                    # Use item's average rating
                    item_ratings = self.train_matrix[self.train_matrix[:, item] > 0, item]
                    predictions[user, item] = np.mean(item_ratings) if len(item_ratings) > 0 else 0
        
        return predictions
    
    def evaluate(self, solution: np.ndarray) -> float:
        """
        Evaluate recommendation quality.
        
        Args:
            solution: Solution representing graph weights/similarities
            
        Returns:
            Negative error (higher is better)
        """
        try:
            # Generate predictions
            predictions = self.solution_to_predictions(solution)
            
            # Extract test predictions and actual values
            test_predictions = []
            test_actual = []
            
            for user, item in self.test_indices:
                if user < predictions.shape[0] and item < predictions.shape[1]:
                    test_predictions.append(predictions[user, item])
                    test_actual.append(self.test_matrix[user, item])
            
            if len(test_predictions) == 0:
                return -np.inf
            
            test_predictions = np.array(test_predictions)
            test_actual = np.array(test_actual)
            
            # Calculate metrics
            if self.recommendation_metric == "rmse":
                error = np.sqrt(mean_squared_error(test_actual, test_predictions))
                return -error  # Negative because we want to minimize error
            
            elif self.recommendation_metric == "mae":
                error = mean_absolute_error(test_actual, test_predictions)
                return -error
            
            elif self.recommendation_metric == "precision":
                # Binary precision at threshold 3.0
                threshold = 3.0
                relevant_actual = test_actual >= threshold
                relevant_predicted = test_predictions >= threshold
                
                if np.sum(relevant_predicted) == 0:
                    return 0.0
                
                precision = np.sum(relevant_actual & relevant_predicted) / np.sum(relevant_predicted)
                return precision
            
            elif self.recommendation_metric == "recall":
                # Binary recall at threshold 3.0
                threshold = 3.0
                relevant_actual = test_actual >= threshold
                relevant_predicted = test_predictions >= threshold
                
                if np.sum(relevant_actual) == 0:
                    return 0.0
                
                recall = np.sum(relevant_actual & relevant_predicted) / np.sum(relevant_actual)
                return recall
            
            else:
                raise ValueError(f"Unknown metric: {self.recommendation_metric}")
                
        except Exception:
            return -np.inf
    
    def get_recommendation_metrics(self, solution: np.ndarray) -> Dict[str, float]:
        """Get comprehensive recommendation quality metrics."""
        try:
            predictions = self.solution_to_predictions(solution)
            
            # Extract test predictions
            test_predictions = []
            test_actual = []
            
            for user, item in self.test_indices:
                if user < predictions.shape[0] and item < predictions.shape[1]:
                    test_predictions.append(predictions[user, item])
                    test_actual.append(self.test_matrix[user, item])
            
            if len(test_predictions) == 0:
                return {"error": "no_test_data"}
            
            test_predictions = np.array(test_predictions)
            test_actual = np.array(test_actual)
            
            metrics = {}
            
            # Regression metrics
            metrics["rmse"] = np.sqrt(mean_squared_error(test_actual, test_predictions))
            metrics["mae"] = mean_absolute_error(test_actual, test_predictions)
            
            # Classification metrics at threshold 3.0
            threshold = 3.0
            relevant_actual = test_actual >= threshold
            relevant_predicted = test_predictions >= threshold
            
            # Precision, Recall, F1
            if np.sum(relevant_predicted) > 0:
                precision = np.sum(relevant_actual & relevant_predicted) / np.sum(relevant_predicted)
                metrics["precision"] = precision
            else:
                metrics["precision"] = 0.0
            
            if np.sum(relevant_actual) > 0:
                recall = np.sum(relevant_actual & relevant_predicted) / np.sum(relevant_actual)
                metrics["recall"] = recall
            else:
                metrics["recall"] = 0.0
            
            if metrics["precision"] + metrics["recall"] > 0:
                metrics["f1"] = 2 * metrics["precision"] * metrics["recall"] / (metrics["precision"] + metrics["recall"])
            else:
                metrics["f1"] = 0.0
            
            # Coverage metrics
            metrics["prediction_coverage"] = np.sum(predictions > 0) / predictions.size
            metrics["user_coverage"] = np.sum(np.any(predictions > 0, axis=1)) / self.num_users
            metrics["item_coverage"] = np.sum(np.any(predictions > 0, axis=0)) / self.num_items
            
            # Sparsity
            metrics["prediction_sparsity"] = 1.0 - metrics["prediction_coverage"]
            
            return metrics
            
        except Exception as e:
            return {"error": str(e)}
    
    def get_top_k_recommendations(self, solution: np.ndarray, user_id: int, k: int = 10) -> List[Tuple[int, float]]:
        """
        Get top-k item recommendations for a user.
        
        Args:
            solution: Optimization solution
            user_id: User ID for recommendations
            k: Number of recommendations
            
        Returns:
            List of (item_id, predicted_rating) tuples
        """
        predictions = self.solution_to_predictions(solution)
        
        if user_id >= predictions.shape[0]:
            return []
        
        user_predictions = predictions[user_id]
        
        # Exclude items already rated by user
        unrated_items = self.train_matrix[user_id] == 0
        user_predictions = user_predictions * unrated_items
        
        # Get top-k items
        top_k_indices = np.argsort(user_predictions)[-k:][::-1]
        top_k_items = [(int(item_id), float(user_predictions[item_id])) 
                      for item_id in top_k_indices if user_predictions[item_id] > 0]
        
        return top_k_items[:k]