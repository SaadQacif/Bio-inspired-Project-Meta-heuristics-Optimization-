# Artificial Bee Colony Optimization for Machine Learning

[![tests](https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-/actions/workflows/tests.yml)
[![GitHub release](https://img.shields.io/github/v/release/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-?logo=github&label=release)](https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-/releases/latest)

Artificial Bee Colony (ABC) metaheuristics applied to model optimization: searching the architecture and training settings of graph neural networks, tuning support vector machines, and hybridizing ABC with simulated annealing and a Q-learning controller. The installable package `abc_framework` counts every objective evaluation, so all variants can be compared at **equal evaluation budgets** with seeded, reproducible runs.

## What is in this repository

| Component | Where | Status |
|---|---|---|
| Standard ABC, ABC + simulated annealing (SA), ABC + population-based SA (PBSA) | `abc_framework/core` | Supported, tested |
| Queen ABC, multi-colony Queen ABC, hybrid multi-colony ABC–FPA (Lévy flights) | `abc_framework/core/queen_abc.py` | Supported, tested, results below |
| RL-ABC: Q-learning picks the search move each cycle | `abc_framework/core/rl_abc.py` | Supported API; the controller itself is experimental |
| SVM hyperparameter optimization (C, gamma, degree, coef0, epsilon; cross-validated scaling pipeline) | `abc_framework/problems/svm_optimization.py` | Supported, tested |
| Benchmark functions (sphere, Rastrigin, Ackley, Rosenbrock, Griewank, Schwefel) | `abc_framework/problems/benchmark_functions.py` | Supported, tested |
| Equal-budget benchmarks with paired statistical tests | `benchmarks/` (repository and source archive, not the wheel) | Results below |
| ABC / RL-ABC search over GCN and GraphSAGE recommender architectures | `notebook/1.RL_ABC.ipynb` | Research notebook |
| Graph cut and max-flow problems | `abc_framework/problems/graph_problems.py` | Experimental, needs `[graph]` |
| Graph recommender problem | `abc_framework/problems/graph_recommender.py` | Experimental, not exported: it scores candidates on its own test split, so its test metrics are biased |
| Graph-aware ABC classes (`GraphEnhancedABC`, `GraphRLABC`) | `abc_framework/core/graph_abc.py` | Unfinished prototype, raises `NotImplementedError` |
| Research notebooks and saved figures | `notebook/`, `framework_demo/` | Kept with their original outputs |

## Install

Install the released wheel from the [v0.1.0 GitHub release](https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-/releases/tag/v0.1.0) (the release also carries the source archive and `SHA256SUMS.txt`):

```bash
pip install https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-/releases/download/v0.1.0/abc_framework-0.1.0-py3-none-any.whl
```

Or work from a clone, for the tests, benchmarks and notebooks:

```bash
git clone https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-.git
cd Bio-inspired-Project-Meta-heuristics-Optimization-
pip install -e ".[test]"          # core + tests
pip install -e ".[graph,viz]"     # optional: networkx problems, plotting
```

Python 3.10 or newer; CI tests 3.10 to 3.14. The deep-learning notebook additionally needs PyTorch and PyTorch Geometric.

## Quick start

```python
from abc_framework import StandardABC, EnhancedABC, get_benchmark_bounds, rastrigin_function

bounds = get_benchmark_bounds("rastrigin", 10)

# Same budget for both: SA refinement steps are paid out of the 20,000 evaluations.
for algo in (StandardABC(num_bees=20, bounds=bounds, objective_function=rastrigin_function,
                         max_iterations=None, max_evaluations=20_000, seed=0),
             EnhancedABC(num_bees=20, bounds=bounds, objective_function=rastrigin_function,
                         use_sa=True, use_pbsa=True,
                         max_iterations=None, max_evaluations=20_000, seed=0)):
    solution, best = algo.optimize()
    print(type(algo).__name__, best, algo.evaluations)
```

All six algorithms (`StandardABC`, `EnhancedABC`, `RLABC`, `QueenABC`, `MultiColonyQueenABC`, `HybridQueenMultiColonyABCFPA`) follow the same contract, checked by `tests/test_api_contract.py`:

- `optimize()` returns `(solution, value)`: a copy of the best solution ever evaluated and its objective as a Python `float`.
- `max_evaluations` is a hard budget: `algo.evaluations` equals the number of objective calls and never exceeds it. `max_iterations` caps cycles; set either or both.
- The same `seed` (integer or `numpy.random.Generator`) reproduces a run exactly.
- Minimization by default; `is_minimize=False`, or an objective with an `is_minimize` attribute, maximizes. NaN objective values count as the worst possible.
- Invalid settings (bad bounds, fewer than two bees, a budget smaller than the initial population, no stopping rule) raise `ValueError` at construction.
- `get_statistics()` always includes `best_objective`, `evaluations`, `iterations_completed`, `convergence_history` and `evaluation_history`.

### SVM hyperparameter optimization

```python
from abc_framework import StandardABC, create_svm_problem

problem = create_svm_problem("breast_cancer", kernel="rbf", cv_folds=5)
algo = StandardABC(num_bees=10, bounds=problem.bounds, objective_function=problem,
                   max_iterations=None, max_evaluations=200, seed=0)
algo.optimize()
print(problem.evaluate_best_model())   # best C / gamma, CV score, held-out test metrics
```

Every model is a scikit-learn `Pipeline` of `StandardScaler` and `SVC`/`SVR`, so the scaler is fitted inside each cross-validation training fold, and for the final model on the training split only. The test split (20 %, stratified for classification) is used only by `evaluate_best_model()`. `problem.baseline_score()` cross-validates the default SVM on the same folds.

The search space is the unit cube; C (in [1e-3, 1e3]) and gamma (in [1e-6, 1e1]) are decoded on a log scale, and degree, coef0 and epsilon linearly. The objective is always the negated cross-validated scorer (accuracy for classification, MSE for regression), and failed fits are counted and scored as the worst value.

## Equal-budget benchmark

`benchmarks/equal_budget.py` gives every algorithm the same number of objective evaluations, runs each one over the same seeds, and compares each variant with Standard ABC using paired Wilcoxon signed-rank tests with a Holm correction.

```bash
python benchmarks/equal_budget.py --dim 10 --budget 20000 --seeds 15
```

Median best objective over 15 seeds (10 dimensions, 20 bees, 20,000 evaluations per run; lower is better, optimum 0). Brackets give the Holm-corrected p-value of the paired test against Standard ABC.

| Function | Standard ABC | ABC + SA | ABC + SA + PBSA | RL-ABC |
|---|---|---|---|---|
| Sphere | 5.1e-23 | 5.6e-06 (p = 0.001) | 6.4e-06 (p = 0.001) | 2.3e-20 (p = 0.12) |
| Rastrigin | 2.16 | 2.91 (p = 0.14) | 2.24 (p = 0.76) | 2.33 (p = 1) |
| Ackley | 1.6e-04 | 0.036 (p = 0.050) | 0.034 (p = 0.087) | 3.1e-03 (p = 1) |
| Rosenbrock | 3.72 | 2.72 (p = 1) | 3.24 (p = 1) | 5.34 (p = 0.75) |
| Griewank | 0.061 | 0.166 (p = 0.050) | 0.128 (p = 0.15) | 0.091 (p = 1) |
| Schwefel | 159 | 312 (p = 0.042) | 241 (p = 1) | 239 (p = 1) |

At equal evaluation budgets, none of the variants significantly outperforms Standard ABC on any function. Some have lower medians (both SA variants on Rosenbrock), but those differences are not significant. Simulated-annealing refinement is significantly worse on Sphere and Schwefel and trends worse on Ackley and Griewank, because each SA step spends an evaluation that ABC's own moves would otherwise use. RL-ABC shows no significant difference after correction; its one uncorrected signal is on Sphere, where it is worse (raw p = 0.010, Holm p = 0.12). Ties in the paired test are only runs with exactly equal results, so differences as small as Sphere's ~1e-20 still count. Earlier comparisons in the notebooks favoured the hybrids partly because they were run at equal iterations, which gives the hybrids extra evaluations.

Raw runs and the full summary are in `benchmarks/results/`. `python benchmarks/equal_budget.py --summarize-only` recomputes `summary.csv` from the saved `runs.csv` without rerunning the optimizers.

## Queen and multi-colony variants

`abc_framework/core/queen_abc.py` packages the three variants developed in `notebook/0-beeswarm.ipynb`:

- **`QueenABC`**: ABC plus a queen (the colony's best-ever solution) that each cycle breeds `M` offspring `Q + η(x_r1 − x_r2) + N(0, σ²)`; σ and M adapt to how far the queen leads the colony mean, and a stagnant queen is challenged by a mutated elite.
- **`MultiColonyQueenABC`**: several queen colonies with spread-out σ₀ and M₀, exchanging elites every `T_exchange` cycles; better-ranked colonies receive more migrants.
- **`HybridQueenMultiColonyABCFPA`**: the multi-colony model where each bee move is, with probability `p`, a flower-pollination step `x + s·L·(g − x)` with a Mantegna Lévy step `L`.

```python
from abc_framework import MultiColonyQueenABC, get_benchmark_bounds, rastrigin_function

algo = MultiColonyQueenABC(num_bees=20, num_colonies=4,
                           bounds=get_benchmark_bounds("rastrigin", 10),
                           objective_function=rastrigin_function,
                           max_iterations=None, max_evaluations=20_000, seed=0)
solution, best = algo.optimize()      # 20,000 evaluations in total, across all colonies
print(best, algo.get_statistics()["migration_events"][:1])
```

The `max_evaluations` budget is shared by all colonies: initialization, bee moves, pollination, queen offspring, scouts and queen challenges each cost one evaluation, while migration copies already-evaluated solutions for free. The module docstring lists every deliberate difference from the notebook code, with the reason. The main ones: migration weights use colony ranks because the notebook's `1/f` weights are undefined for objectives ≤ 0, and the pollination step is written in Yang's `g − x` form, which is identical in distribution to the notebook's `x − g` because the Lévy step is symmetric.

### Equal total budget

```bash
python benchmarks/queen_equal_budget.py --dim 10 --budget 20000 --seeds 15
```

Same protocol as above: 10 dimensions, 20,000 evaluations per run in total (summed over colonies), 15 paired seeds, Wilcoxon signed-rank against Standard ABC with Holm correction over all 18 comparisons. Standard ABC and Queen ABC use 20 bees; the multi-colony variants use 4 colonies of 20 bees.

| Function | Standard ABC | Queen ABC | Multi-colony Queen | Hybrid ABC–FPA |
|---|---|---|---|---|
| Sphere | 5.1e-23 | 1.4e-23 (p = 0.086) | 6.1e-07 (p = 0.001) | 2.2e-06 (p = 0.001) |
| Rastrigin | 2.16 | 0.99 (p = 0.54) | 1.04 (p = 0.086) | 1.18 (p = 1) |
| Ackley | 1.6e-04 | 4.1e-11 (p = 1) | 6.0e-03 (p = 1) | 0.015 (p = 0.92) |
| Rosenbrock | 3.72 | 4.13 (p = 1) | 3.90 (p = 1) | 2.40 (p = 1) |
| Griewank | 0.061 | 0.103 (p = 0.57) | 0.078 (p = 1) | 0.096 (p = 1) |
| Schwefel | 159 | 355 (p = 0.14) | 119 (p = 1) | 237 (p = 1) |

**None of the queen variants significantly outperforms Standard ABC in this benchmark**, on any of the six functions; these results do not show that any variant is better in general. Some variants have lower medians (all three on Rastrigin, Queen ABC on Sphere and Ackley, the multi-colony variant on Schwefel, the hybrid on Rosenbrock), but none of those differences is significant with 15 seeds. The only significant differences are on Sphere, where the multi-colony and hybrid variants are worse, plausibly because splitting the budget across four colonies leaves each colony a quarter of the cycles to refine. Queen ABC has a heavy tail on Ackley and Rosenbrock (mean 0.37 and 9.9 against medians of 4e-11 and 4.1). The notebook's ranking of Multi-Colony Queen first and the hybrid second came from equal-iteration runs, in which the multi-colony variants spend about four times as many evaluations.

Raw runs and the summary are in `benchmarks/queen_results/`; `--summarize-only` recomputes the summary from them. Both benchmark scripts refuse to summarize runs whose seeds are duplicated or differ from Standard ABC's.

## Neural-network optimization notebook

`notebook/1.RL_ABC.ipynb` uses ABC and RL-ABC to search the design of graph neural network recommenders built with PyTorch Geometric. Each candidate sets the embedding size, hidden width, number of layers, dropout and learning rate of a GCN or GraphSAGE model (plus attention heads for GAT); the model is trained and its validation RMSE on user–item ratings is the objective. ABC searches these hyperparameters; the network weights are still trained by gradient descent.

This is research code, not a benchmark result. The saved outputs come from two runs per configuration, the graph is built from all interactions (so validation and test edges are visible during message passing), and RL-ABC did not outperform plain ABC there (test RMSE, GCN: 0.6255 for RL-ABC vs 0.6017 for ABC; GraphSAGE: 0.5634 vs 0.5670, within one standard deviation). The notebook's RL controller predates the fix in `abc_framework/core/rl_abc.py`: its reward was always zero, so its Q-table never learned.

## Saved notebook results

The notebooks in `notebook/` are kept with their original outputs. When reading them, note that:

- `0-beeswarm.ipynb` compares Queen, Multi-Colony and hybrid ABC–FPA variants at an equal number of iterations, not equal evaluations; the multi-colony variants use roughly four times as many objective evaluations as plain ABC. Its Friedman ranking places Multi-Colony-Queen first and the proposed hybrid second.
- `3.hybrid_abc_sa.ipynb` likewise compares at equal iterations, so ABC+SA spends several times more evaluations than ABC.
- `notebook/benchmark_results/` holds 10-dimensional runs from that notebook series; the equal-budget benchmark above supersedes them for comparing variants.
- Figures in `framework_demo/comprehensive_results/` with the `demo_` prefix were drawn from illustrative, hard-coded values by `graph_demo_visualization.py`; they are not optimization results.

## Scripts and examples

| Script | Status |
|---|---|
| `simple_svm_example.py`, `comparison_example.py`, `test_svm.py`, `examples/svm_examples.py`, `run_experiments.py`, `framework_usage_demo.py` | Run with the current package |
| `graph_optimization_demo.py`, `examples/graph_optimization_examples.py` | Experimental; stop with `NotImplementedError` where they reach the unfinished graph-aware ABC classes |
| `comprehensive_graph_experiments.py` | Archived; uses its own simplified ABC and currently fails while plotting |
| `examples/simple_graph_cut_demo.py`, `examples/graph_cut_cnn_example.py` | Experimental; need the `deep` extra (PyTorch) |
| `graph_demo_visualization.py` | Draws illustrative figures from hard-coded values; not an experiment |

The SVM scripts report an "improvement" of the best cross-validated score found by the search over a single default SVM. That is the maximum over many evaluated configurations, so it is optimistically biased and should not be read as a generalization gain.

## Tests

```bash
python -m pytest -q
```

The tests check the shared contract of all six algorithms (exact budgets against a call-counting objective, best equals the best value ever evaluated, returned copies, maximization, seed reproducibility, NaN handling, parameter validation), SA/PBSA bookkeeping, RL-ABC learning signals, the queen operators (shared budget across colonies, queen as best-ever solution, stagnation challenge, migration counts, pollination direction, Lévy-step symmetry), the SVM objective (decoding, and a scaler fitted only on each training fold), the benchmark statistics (tiny nonzero differences are not ties, exact ties give p = 1, Holm step-down), and the experimental graph problems. CI runs them on Python 3.10–3.14, smoke-runs both benchmarks, and builds the wheel and source archive, then tests the installed wheel outside the source tree.

## Project layout

```
abc_framework/
  core/          base_abc.py (BaseABC, StandardABC), enhanced_abc.py (SA/PBSA), rl_abc.py,
                 queen_abc.py (queen, multi-colony, ABC-FPA), population.py (budget,
                 best-so-far), local_search.py, graph_abc.py (prototype)
  problems/      benchmark_functions.py, svm_optimization.py, custom_problem.py,
                 graph_problems.py, graph_recommender.py (experimental)
  experiments/   run_experiment.py, visualize_results.py, graph_visualization.py
benchmarks/      equal_budget.py, results/, queen_equal_budget.py, queen_results/
tests/           pytest suite
tools/           check_installed.py (smoke test for an installed wheel)
notebook/        research notebooks with saved outputs
examples/        SVM and graph examples
```

## About

Developed by Saâd Qacif. Every number in this README comes from the code, benchmark results and saved notebook outputs in this repository.

The ABC algorithm is due to D. Karaboga (2005).

## License

[PolyForm Noncommercial License 1.0.0](https://github.com/SaadQacif/Bio-inspired-Project-Meta-heuristics-Optimization-/blob/main/LICENSE.md). You may use, modify and share this software for any noncommercial purpose, including research, experiments, study and teaching, and use by educational institutions, public research organizations and other noncommercial organizations. Commercial use is not licensed. This is a source-available license, not an OSI-approved open-source license.
