"""Smoke-test an installed abc-framework (run it from outside the source tree).

    python tools/check_installed.py

Checks that the package is imported from site-packages rather than a source
checkout, that the version in the code matches the installed distribution,
and that every supported algorithm and the SVM problem work end to end.
Exits non-zero on the first failure.
"""

import importlib.metadata
import sys
from pathlib import Path

import numpy as np

import abc_framework
from abc_framework import (EnhancedABC, HybridQueenMultiColonyABCFPA, MultiColonyQueenABC,
                           QueenABC, RLABC, StandardABC, create_svm_problem)

location = Path(abc_framework.__file__).resolve()
assert "site-packages" in location.parts, f"imported from a source tree: {location}"
installed = importlib.metadata.version("abc-framework")
assert installed == abc_framework.__version__, (installed, abc_framework.__version__)
files = [str(f).replace("\\", "/") for f in importlib.metadata.files("abc-framework")]
stray = [f for f in files if not f.startswith(("abc_framework/", "abc_framework-"))
         and "/__pycache__/" not in f and not f.startswith("../")]
assert not stray, f"the wheel installs files outside the package: {stray}"
assert "abc_framework/core/queen_abc.py" in files
metadata = importlib.metadata.metadata("abc-framework")
assert metadata["License-Expression"] == "PolyForm-Noncommercial-1.0.0", metadata["License-Expression"]
assert any(f.endswith(".dist-info/licenses/LICENSE.md") for f in files), "LICENSE.md not installed"
print(f"abc-framework {installed} imported from {location.parent} ({len(files)} files)")


def shifted_sphere(x):
    return float(np.sum((np.asarray(x) - 1.0) ** 2))


algorithms = {
    "StandardABC": lambda **kw: StandardABC(**kw),
    "EnhancedABC (SA+PBSA)": lambda **kw: EnhancedABC(use_sa=True, use_pbsa=True, **kw),
    "RLABC": lambda **kw: RLABC(**kw),
    "QueenABC": lambda **kw: QueenABC(**kw),
    "MultiColonyQueenABC": lambda **kw: MultiColonyQueenABC(num_colonies=3, **kw),
    "HybridQueenMultiColonyABCFPA": lambda **kw: HybridQueenMultiColonyABCFPA(num_colonies=3, **kw),
}
for name, make in algorithms.items():
    calls = []

    def objective(x):
        calls.append(1)
        return shifted_sphere(x)

    algo = make(num_bees=10, bounds=[(-5.0, 5.0)] * 4, objective_function=objective,
                max_iterations=None, max_evaluations=3000, seed=0)
    solution, value = algo.optimize()
    assert len(calls) == algo.evaluations == 3000, (name, len(calls), algo.evaluations)
    assert type(value) is float and value == shifted_sphere(solution), name
    assert value < 0.5, (name, value)
    again = make(num_bees=10, bounds=[(-5.0, 5.0)] * 4, objective_function=shifted_sphere,
                 max_iterations=None, max_evaluations=3000, seed=0).optimize()
    assert again[1] == value and np.array_equal(again[0], solution), f"{name} not reproducible"
    print(f"  {name:30s} best {value:.3e} in {algo.evaluations} evaluations, reproducible")

problem = create_svm_problem("iris", kernel="rbf", cv_folds=3)
algo = StandardABC(num_bees=5, bounds=problem.bounds, objective_function=problem,
                   max_iterations=None, max_evaluations=30, seed=0)
algo.optimize()
results = problem.evaluate_best_model()
model = problem.get_best_model()
assert [step for step, _ in model.steps] == ["scaler", "svm"], model
assert results["test_accuracy"] > 0.8, results
print(f"  SVM (iris): CV accuracy {results['cv_score']:.3f}, "
      f"test accuracy {results['test_accuracy']:.3f}, baseline CV {problem.baseline_score():.3f}")

assert "GraphRecommenderProblem" not in abc_framework.__all__
print("installed package OK")
sys.exit(0)
