"""
SVM hyperparameter optimization using ABC algorithms
"""
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional, Union
from sklearn.svm import SVC, SVR
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_diabetes
from sklearn.metrics import accuracy_score, mean_squared_error, f1_score, precision_score, recall_score

from .custom_problem import OptimizationProblem

# Physical ranges of the hyperparameters. The search space itself is the unit
# cube: each coordinate in [0, 1] is decoded into its range (log scale for C
# and gamma), so the optimizer's bounds must be [0, 1] in every dimension.
PARAMETER_RANGES = {
    'C': (1e-3, 1e3),
    'gamma': (1e-6, 1e1),
    'degree': (1, 10),
    'coef0': (-10.0, 10.0),
    'epsilon': (1e-3, 1.0),
}
LOG_SCALE = {'C', 'gamma'}


class SVMOptimizationProblem(OptimizationProblem):
    """
    SVM hyperparameter optimization problem for ABC algorithms.

    The objective is minimized: it is the negated mean cross-validation score
    of a scikit-learn scorer (all of which are higher-is-better, e.g.
    ``accuracy`` or ``neg_mean_squared_error``). Cross-validation uses the
    training split only; the held-out test split is touched only by
    :meth:`evaluate_best_model`.

    Every model is a ``StandardScaler -> SVC/SVR`` pipeline, so feature
    scaling is fitted inside each cross-validation training fold (and, for
    the final model, on the training split only). No statistic of a
    validation fold or of the test split reaches the scaler.
    """

    is_minimize = True
    
    def __init__(self, 
                 X: np.ndarray, 
                 y: np.ndarray,
                 problem_type: str = 'classification',
                 cv_folds: int = 5,
                 test_size: float = 0.2,
                 random_state: int = 42,
                 scoring: str = 'auto',
                 kernel_type: str = 'rbf',
                 optimize_params: List[str] = None):
        """
        Initialize SVM optimization problem.
        
        Args:
            X: Feature matrix
            y: Target vector
            problem_type: 'classification' or 'regression'
            cv_folds: Number of cross-validation folds
            test_size: Test set proportion for final evaluation
            random_state: Random state for reproducibility
            scoring: Scoring metric ('auto', 'accuracy', 'f1', 'mse', etc.)
            kernel_type: SVM kernel type ('rbf', 'linear', 'poly', 'sigmoid')
            optimize_params: List of parameters to optimize
        """
        # Define parameter bounds based on kernel type and parameters to optimize
        if optimize_params is None:
            if kernel_type == 'rbf':
                optimize_params = ['C', 'gamma']
            elif kernel_type == 'poly':
                optimize_params = ['C', 'gamma', 'degree']
            elif kernel_type == 'linear':
                optimize_params = ['C']
            else:  # sigmoid
                optimize_params = ['C', 'gamma']
        
        unknown = set(optimize_params) - set(PARAMETER_RANGES)
        if unknown:
            raise ValueError(f"cannot optimize {sorted(unknown)}; choose from {sorted(PARAMETER_RANGES)}")
        self.optimize_params = optimize_params
        bounds = self._get_parameter_bounds(optimize_params)
        dimensions = len(bounds)

        super().__init__(dimensions, bounds)

        self.X = X
        self.y = y
        self.problem_type = problem_type.lower()
        if self.problem_type not in ('classification', 'regression'):
            raise ValueError("problem_type must be 'classification' or 'regression'")
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.kernel_type = kernel_type

        # Split data for final evaluation
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=y if self.problem_type == 'classification' else None
        )

        # Set up cross-validation
        if self.problem_type == 'classification':
            self.cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        else:
            self.cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        
        # Set scoring metric
        self.scoring = self._get_scoring_metric(scoring)
        
        # Track evaluations
        self.evaluation_count = 0
        self.failed_evaluations = 0
        self.best_params = None
        self.best_score = float('-inf')

    def _get_parameter_bounds(self, optimize_params: List[str]) -> List[Tuple[float, float]]:
        """Search bounds: the unit interval for every encoded hyperparameter."""
        return [(0.0, 1.0) for _ in optimize_params]

    def _get_scoring_metric(self, scoring: str) -> str:
        """Get the scikit-learn scorer name (higher is always better)."""
        if scoring == 'auto':
            if self.problem_type == 'classification':
                return 'accuracy'
            else:
                return 'neg_mean_squared_error'
        return scoring

    def _is_score_better_when_higher(self) -> bool:
        """scikit-learn scorers are higher-is-better (error metrics are negated)."""
        return True

    def _decode_parameters(self, x: np.ndarray) -> Dict[str, Any]:
        """Decode a point of the unit cube into SVM hyperparameters."""
        params = {}
        for i, param_name in enumerate(self.optimize_params):
            low, high = PARAMETER_RANGES[param_name]
            u = float(np.clip(x[i], 0.0, 1.0))
            if param_name in LOG_SCALE:
                params[param_name] = float(10 ** (np.log10(low) + u * (np.log10(high) - np.log10(low))))
            elif param_name == 'degree':
                params[param_name] = int(np.round(low + u * (high - low)))
            else:
                params[param_name] = float(low + u * (high - low))
        return params
    
    def evaluate(self, x: np.ndarray) -> float:
        """
        Evaluate SVM with given hyperparameters.
        
        Args:
            x: Parameter vector (normalized to [0, 1])
        
        Returns:
            Negated mean cross-validation score (minimize); +inf if fitting fails
        """
        self.evaluation_count += 1

        params = self._decode_parameters(x)
        model = self.make_pipeline(params)
        try:
            scores = cross_val_score(
                model, self.X_train, self.y_train,
                cv=self.cv, scoring=self.scoring, error_score='raise'
            )
        except (ValueError, ArithmeticError):
            # A hyperparameter combination that cannot be fitted is the worst
            # possible point, whatever the scale of the score.
            self.failed_evaluations += 1
            return float('inf')

        mean_score = float(np.mean(scores))
        if mean_score > self.best_score:
            self.best_score = mean_score
            self.best_params = params.copy()
        return -mean_score

    def _make_model(self, params: Dict[str, Any]) -> Union[SVC, SVR]:
        """Build an SVC/SVR with the decoded hyperparameters (no iteration cap)."""
        if self.problem_type == 'classification':
            return SVC(kernel=self.kernel_type, random_state=self.random_state, **params)
        return SVR(kernel=self.kernel_type, **params)

    def make_pipeline(self, params: Optional[Dict[str, Any]] = None) -> Pipeline:
        """Unfitted ``StandardScaler -> SVC/SVR`` pipeline (scikit-learn defaults if no params)."""
        return Pipeline([('scaler', StandardScaler()),
                         ('svm', self._make_model(params or {}))])

    def baseline_score(self) -> float:
        """Mean CV score (higher is better) of the default-hyperparameter pipeline.

        Uses the same folds and scorer as :meth:`evaluate` and is not counted
        as an optimization evaluation.
        """
        scores = cross_val_score(self.make_pipeline(), self.X_train, self.y_train,
                                 cv=self.cv, scoring=self.scoring)
        return float(np.mean(scores))

    def get_best_model(self) -> Pipeline:
        """The best pipeline, fitted on the whole training split."""
        if self.best_params is None:
            raise ValueError("No optimization has been performed yet")

        model = self.make_pipeline(self.best_params)
        model.fit(self.X_train, self.y_train)
        return model

    def evaluate_best_model(self) -> Dict[str, float]:
        """Evaluate the best model on test set."""
        model = self.get_best_model()
        y_pred = model.predict(self.X_test)
        
        results = {
            'best_params': self.best_params,
            'cv_score': self.best_score,
            'evaluation_count': self.evaluation_count
        }
        
        if self.problem_type == 'classification':
            results.update({
                'test_accuracy': accuracy_score(self.y_test, y_pred),
                'test_f1': f1_score(self.y_test, y_pred, average='weighted'),
                'test_precision': precision_score(self.y_test, y_pred, average='weighted'),
                'test_recall': recall_score(self.y_test, y_pred, average='weighted')
            })
        else:
            results.update({
                'test_mse': mean_squared_error(self.y_test, y_pred),
                'test_rmse': np.sqrt(mean_squared_error(self.y_test, y_pred))
            })
        
        return results


class SVMDatasetLoader:
    """Utility class for loading common datasets for SVM optimization experiments."""
    
    @staticmethod
    def load_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Load a dataset by name.
        
        Args:
            name: Dataset name
        
        Returns:
            X, y, problem_type
        """
        datasets = {
            'iris': (load_iris, 'classification'),
            'wine': (load_wine, 'classification'),
            'breast_cancer': (load_breast_cancer, 'classification'),
            'diabetes': (load_diabetes, 'regression'),
        }
        
        # California housing dataset as replacement for Boston
        try:
            from sklearn.datasets import fetch_california_housing
            datasets['california_housing'] = (fetch_california_housing, 'regression')
        except ImportError:
            pass
        
        if name.lower() not in datasets:
            available = ', '.join(datasets.keys())
            raise ValueError(f"Dataset '{name}' not available. Available datasets: {available}")
        
        loader, problem_type = datasets[name.lower()]
        data = loader()
        
        return data.data, data.target, problem_type
    
    @staticmethod
    def get_available_datasets() -> Dict[str, str]:
        """Get list of available datasets."""
        datasets = {
            'iris': 'classification',
            'wine': 'classification', 
            'breast_cancer': 'classification',
            'diabetes': 'regression'
        }
        
        # Check if California housing is available
        try:
            from sklearn.datasets import fetch_california_housing
            datasets['california_housing'] = 'regression'
        except ImportError:
            pass
        
        return datasets


def create_svm_problem(dataset_name: str, 
                      kernel: str = 'rbf',
                      optimize_params: List[str] = None,
                      **kwargs) -> SVMOptimizationProblem:
    """
    Convenience function to create SVM optimization problem.
    
    Args:
        dataset_name: Name of the dataset to load
        kernel: SVM kernel type
        optimize_params: Parameters to optimize
        **kwargs: Additional arguments for SVMOptimizationProblem
    
    Returns:
        SVMOptimizationProblem instance
    """
    X, y, problem_type = SVMDatasetLoader.load_dataset(dataset_name)
    
    return SVMOptimizationProblem(
        X=X, y=y, 
        problem_type=problem_type,
        kernel_type=kernel,
        optimize_params=optimize_params,
        **kwargs
    )