"""Tests for benchmark, SVM and (experimental) graph problems."""

import numpy as np
import pytest

from abc_framework import (
    BenchmarkProblem,
    EnhancedABC,
    SVMOptimizationProblem,
    StandardABC,
    get_benchmark_function,
)
from abc_framework.problems.svm_optimization import PARAMETER_RANGES

OPTIMA = {
    "sphere": np.zeros(4),
    "rastrigin": np.zeros(4),
    "ackley": np.zeros(4),
    "rosenbrock": np.ones(4),
    "griewank": np.zeros(4),
    "schwefel": np.full(4, 420.9687),
}


@pytest.mark.parametrize("name,optimum", OPTIMA.items())
def test_benchmark_functions_reach_their_known_minimum(name, optimum):
    function = get_benchmark_function(name)
    assert function(optimum) == pytest.approx(0.0, abs=1e-3)
    rng = np.random.default_rng(0)
    problem = BenchmarkProblem(name, 4)
    for _ in range(20):
        x = np.array([rng.uniform(low, high) for low, high in problem.bounds])
        assert function(x) >= function(optimum) - 1e-9


def _svm_problem(problem_type, **kwargs):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    if problem_type.lower() == "classification":
        y = (X[:, 0] + 0.3 * rng.normal(size=80) > 0).astype(int)
    else:
        y = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=80)
    return SVMOptimizationProblem(X, y, problem_type=problem_type, cv_folds=3, **kwargs)


def test_svm_search_space_is_the_unit_cube_and_decodes_inside_the_ranges():
    problem = _svm_problem("classification", kernel_type="poly")
    assert problem.bounds == [(0.0, 1.0)] * 3
    for corner in ([0, 0, 0], [1, 1, 1]):
        params = problem._decode_parameters(np.array(corner, dtype=float))
        for name, value in params.items():
            low, high = PARAMETER_RANGES[name]
            assert low <= value <= high
    assert problem._decode_parameters(np.array([0.5, 0.5, 0.5]))["C"] == pytest.approx(1.0)


def test_svm_regression_objective_is_the_cross_validated_mse():
    problem = _svm_problem("regression", kernel_type="linear")
    value = problem.evaluate(np.array([0.9]))
    assert value > 0  # an MSE, not a negated one
    assert problem.best_score == pytest.approx(-value)


def test_svm_regression_optimization_lowers_the_error():
    problem = _svm_problem("regression", kernel_type="rbf")
    algo = StandardABC(num_bees=6, bounds=problem.bounds, objective_function=problem,
                       max_iterations=None, max_evaluations=40, seed=0)
    first = min(algo.population.objective_values)
    _, best = algo.optimize()
    assert best <= first
    assert problem.evaluate_best_model()["test_rmse"] < np.std(problem.y_test)


def test_svm_classification_uses_stratified_split_for_mixed_case_type():
    problem = _svm_problem("Classification")
    train_share = np.mean(problem.y_train)
    test_share = np.mean(problem.y_test)
    assert abs(train_share - test_share) < 0.1


def test_svm_objective_is_cross_validation_of_a_scaling_pipeline():
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    problem = _svm_problem("classification")
    x = np.array([0.6, 0.4])
    params = problem._decode_parameters(x)
    expected = cross_val_score(make_pipeline(StandardScaler(), SVC(random_state=42, **params)),
                               problem.X_train, problem.y_train, cv=problem.cv,
                               scoring="accuracy").mean()
    assert problem.evaluate(x) == pytest.approx(-expected)


def test_svm_scaler_is_fitted_on_training_folds_only(monkeypatch):
    import abc_framework.problems.svm_optimization as svm_module

    fitted_rows = []

    class RecordingScaler(svm_module.StandardScaler):
        def fit(self, X, y=None, sample_weight=None):
            fitted_rows.append(len(X))
            return super().fit(X, y, sample_weight=sample_weight)

    monkeypatch.setattr(svm_module, "StandardScaler", RecordingScaler)
    problem = _svm_problem("classification")  # 80 rows: 64 train, 16 test, 3 folds
    n_train = len(problem.X_train)
    problem.evaluate(np.array([0.5, 0.5]))
    fold_sizes = [n_train - len(test) for _, test in problem.cv.split(problem.X_train, problem.y_train)]
    assert sorted(fitted_rows) == sorted(fold_sizes)
    assert max(fitted_rows) < n_train

    fitted_rows.clear()
    results = problem.evaluate_best_model()
    assert fitted_rows == [n_train]  # final model: training split only, never the test rows
    assert 0.0 <= results["test_accuracy"] <= 1.0


def test_svm_baseline_uses_the_same_pipeline_and_folds():
    problem = _svm_problem("classification")
    baseline = problem.baseline_score()
    assert 0.0 <= baseline <= 1.0
    assert problem.evaluation_count == 0
    assert problem.make_pipeline().steps[0][0] == "scaler"


def test_graph_recommender_is_not_part_of_the_supported_api():
    import abc_framework

    assert "GraphRecommenderProblem" not in abc_framework.__all__
    assert not hasattr(abc_framework, "GraphRecommenderProblem")
    assert "GraphRecommenderProblem" not in abc_framework.get_available_problems()


nx = pytest.importorskip("networkx")


def test_graph_recommender_warns_that_it_scores_on_its_test_split():
    from abc_framework.problems.graph_recommender import GraphRecommenderProblem

    ratings = np.random.default_rng(0).integers(0, 6, size=(6, 5)).astype(float)
    with pytest.warns(UserWarning, match="experimental"):
        GraphRecommenderProblem(ratings, graph_type="user_user")


def test_graph_cut_problem_is_maximized_by_default():
    from abc_framework import GraphCutProblem

    graph = nx.barbell_graph(5, 0)
    problem = GraphCutProblem(graph, num_clusters=2)
    algo = EnhancedABC(num_bees=10, bounds=problem.bounds, objective_function=problem,
                       max_iterations=None, max_evaluations=600, seed=0)
    assert algo.is_minimize is False
    _, best = algo.optimize()
    assert np.isfinite(best)
    assert best >= max(algo.population.objective_values)


def test_unfinished_graph_abc_classes_fail_clearly():
    from abc_framework.core.graph_abc import GraphEnhancedABC, GraphRLABC

    for cls in (GraphEnhancedABC, GraphRLABC):
        with pytest.raises(NotImplementedError, match="unfinished prototype"):
            cls()
