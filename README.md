# Quadratic Stochastic Decomposition

Python implementation of Stochastic Decomposition (SD) with linear and quadratic cuts for four two-stage stochastic optimization benchmarks. This repository supports curvature sensitivity experiments and comparisons that run until a prescribed objective accuracy is reached.

The benchmark instances generate their own random scenarios. No external dataset or commercial optimization solver is required. The master problem is solved by the included primal-dual Mehrotra interior-point method.

## Benchmark problems

| Problem | Description | `--problem` filter |
| --- | --- | --- |
| Newsvendor | Inventory ordering with shortage and surplus costs. | `newsvendor` |
| Electricity procurement | Advance electricity procurement with real-time balancing. | `electricity` |
| Cogeneration | Energy planning with joint electricity and heat production. | `cogeneration` |
| Hurricane relief | Inventory prepositioning across districts with fixed mutual-aid proportions. | `hurricane` |

Omitting `--problem` runs all four benchmark instances. Their parameters, initial points, sampling distributions, curvature constants, and objective references are defined in `sd_python/problems.py`.

## Repository files

| File | Purpose |
| --- | --- |
| `experiment_core.py` | Parses the fixed-budget experiment options, pairs random scenarios across curvature variants, calls SD, and evaluates and summarizes the results for `run_kappa.py`. |
| `requirements.txt` | Lists the Python dependencies to install. |
| `run_kappa.py` | Entry point for curvature sensitivity experiments with a fixed iteration budget `N`. It calls `experiment_core.py`. |
| `run_until_accuracy.py` | Runs SD with objective evaluation at every iteration, records the first attainment of each error threshold, and stops at the smallest requested threshold. |
| `sd_python/__init__.py` | Exposes the package classes and functions used by the experiment scripts. The filename must be exactly `__init__.py`. |
| `sd_python/problems.py` | Defines the benchmark problems, constraints, scenario generators, dual oracles, curvature constants, and expected-objective/reference evaluations. |
| `sd_python/sd.py` | Implements fixed-budget SD, dual-vertex and anchor caches, cut construction, incumbent updates, and optional pruning. |
| `sd_python/master.py` | Transforms the cut model into the master problem, calls the interior-point solver, and checks and classifies the returned solution. |
| `sd_python/ipm.py` | Builds the master's matrices and implements the primal-dual Mehrotra interior-point solver. |
| `sd_python/evaluation.py` | Evaluates the stored candidates and incumbents after a fixed-budget run and computes objective errors and threshold crossings. The online runner performs its stopping evaluation directly. |
| `sd_python/csv_helpers.py` | Provides CSV reading, writing, grouping, and table-printing utilities used by `experiment_core.py`. |

## Installation

Use Python 3.10 or newer. After downloading or cloning the repository, open a terminal in its root directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Or on Windows, using Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Use `python3` instead of `python` if that is the command available on your system. All experiment commands below must be run from the repository root.

## Quick installation checks

Run two curvature variants on the newsvendor problem with 35 iterations each:

```bash
python run_kappa.py --N 35 --seed 12421 --reps 1 --problem newsvendor --factors 1.0,0.8 --outdir results/check_kappa
```

Check the online accuracy runner with one linear run and one quadratic run, each limited to 100 iterations:

```bash
python run_until_accuracy.py --mode baseline --seed 12421 --reps 1 --problem newsvendor --targets 1e-2,1e-3,1e-4,1e-5 --max-iterations 100 --outdir results/check_accuracy
```

These are short execution checks. They are not intended to establish convergence. In the second check, `censored_max_iterations` is an expected outcome if the error has not reached `1e-5` within 100 iterations. The full accuracy experiments below omit this iteration limit.

## Experiment 1: run until the accuracy criterion is met

### Error definition and stopping rule

At each iteration, the script evaluates the expected objective at the current incumbent, denoted by $\bar{x}_k$, and computes

$$
e_k = \frac{\max\{F(\bar{x}_k)-F^\star,\,0\}}{|F^\star|}.
$$

Here, $\bar{x}_k$ is the incumbent maintained by SD. The benchmark expected objective $F$ is evaluated analytically; $F^\star$ is the analytical or numerically computed optimal reference supplied with the instance. Small negative differences caused by rounding are clipped to zero; a significantly inconsistent reference triggers an error.

The script records the first iteration and elapsed time at which each threshold is attained:

| Relative error threshold | Percentage | Action |
| --- | --- | --- |
| `1e-2` | 1% | Record the first attainment and continue. |
| `1e-3` | 0.1% | Record the first attainment and continue. |
| `1e-4` | 0.01% | Record the first attainment and continue. |
| `1e-5` | 0.001% | Record the first attainment and stop the run. |

The stopping condition is **$e_k\le 10^{-5}$**. Intermediate thresholds are recorded within the same run: the algorithm is not restarted when a threshold is reached. Several thresholds can be attained in the same iteration. A recorded first attainment does not imply that the error remains below that threshold afterward.

This stopping rule uses the benchmark objective reference. It is not a stopping test based on statistical upper and lower bounds.

### Compare linear and quadratic cuts

Run all four problems with 20 consecutive seeds, from `12421` through `12440`:

```bash
python run_until_accuracy.py --mode baseline --seed 12421 --reps 20 --targets 1e-2,1e-3,1e-4,1e-5 --r 0.2 --amax 100 --master-policy python_like --outdir results/accuracy_baseline
```

For each problem and seed, `baseline` runs:

- Linear SD with $\kappa=0$.
- Quadratic SD with the problem's reference curvature $\kappa_{\mathrm{ref}}$.

Each variant starts its random generator with the same seed, so the variants share the same scenario sequence up to their respective stopping iterations. This command schedules 160 runs: four problems, 20 seeds, and two variants.

For a single problem and seed:

```bash
python run_until_accuracy.py --mode baseline --problem newsvendor --seed 12421 --reps 1 --targets 1e-2,1e-3,1e-4,1e-5 --outdir results/accuracy_newsvendor
```

There is no fixed iteration budget in these commands. Optional `--max-iterations` and `--max-wall-seconds` limits can end a run before it reaches the target; such runs are marked as censored. A solver failure or an interruption also produces a distinct status rather than a successful attainment.

## Experiment 2: sensitivity to the curvature parameter

For each benchmark, choose a fraction $f$ of its reference curvature:

$$
\kappa_{\mathrm{used}}=f\,\kappa_{\mathrm{ref}},
\qquad f\in\{1.0,0.8,0.6,0.4,0.2\}.
$$

For example, `0.8` means 80% of that problem's reference curvature. It is a multiplier, not an absolute curvature value. The code uses the convention $\kappa\|x-x_i\|^2/2$ in the quadratic cuts.

### Curvature comparison with stopping at `1e-5`

To compare the curvature fractions using the same online stopping rule as Experiment 1:

```bash
python run_until_accuracy.py --mode kappa --seed 12421 --reps 20 --factors 1.0,0.8,0.6,0.4,0.2 --targets 1e-2,1e-3,1e-4,1e-5 --r 0.2 --amax 100 --master-policy python_like --outdir results/accuracy_kappa
```

This schedules 400 runs: four problems, 20 seeds, and five curvature fractions. Each run records the intermediate thresholds and stops when its own relative error first reaches `1e-5`.

Use `--mode both` instead of `--mode kappa` to add the linear reference with $\kappa=0$. With the five fractions above, this produces six variants per problem and seed. Use a different `--outdir` when changing modes.

### Curvature comparison with a fixed budget

The separate `run_kappa.py` script uses a fixed budget:

```bash
python run_kappa.py --N 2500 --seed 12421 --reps 20 --factors 1.0,0.8,0.6,0.4,0.2 --r 0.2 --amax 100 --master-policy python_like --outdir results/kappa_N2500
```

For each problem and seed, all curvature variants use the same sampled scenarios. Each run completes `N` iterations unless the master cannot provide an accepted solution. Expected-objective errors and the four threshold crossings are evaluated afterward. **`run_kappa.py` does not stop when it reaches `1e-5`.**

Change `--N` to choose another budget. Add `--include-linear` to include the linear reference. To compare curvature fractions until a target accuracy is attained, use `run_until_accuracy.py --mode kappa` as shown above.

## Main command-line options

| Option | Meaning | Applies to |
| --- | --- | --- |
| `--seed` | First random seed; default `12421`. | Both scripts |
| `--reps` | Number of consecutive seeds; default `20`. | Both scripts |
| `--problem` | Case-insensitive substring filter; omit to run all four problems. | Both scripts |
| `--factors` | Comma-separated positive curvature fractions at most `1`. | `run_kappa.py`; online `kappa` and `both` modes |
| `--r` | Incumbent acceptance parameter; default `0.2`. | Both scripts |
| `--amax` | Anchor limit used by pruning; default `100`. | Both scripts |
| `--no-prune` | Disable anchor pruning. | Both scripts |
| `--master-policy` | Master acceptance policy; default `python_like`. | Both scripts |
| `--outdir` | Directory for the experiment's generated records. | Both scripts |
| `--mode` | `baseline`, `kappa`, or `both`; default `baseline`. | `run_until_accuracy.py` |
| `--targets` | Thresholds to record; stopping occurs at the smallest one. | `run_until_accuracy.py` |
| `--max-iterations` | Optional per-run iteration limit; default `0` means unlimited. | `run_until_accuracy.py` |
| `--max-wall-seconds` | Optional per-run time limit; default `0` means unlimited. | `run_until_accuracy.py` |
| `--N` | Iteration/scenario budget; default `2500`. | `run_kappa.py` |
| `--include-linear` | Also run the variant with $\kappa=0$. | `run_kappa.py` |

For the complete option lists:

```bash
python run_until_accuracy.py --help
python run_kappa.py --help
```

## Reading the results

Both scripts create their output directory automatically. Generated experiment records are not needed in the source repository and do not need to be committed to GitHub.

### Online accuracy experiments

| Output file | Contents |
| --- | --- |
| `configuration.json` | Parameters, selected problems, and stopping thresholds. |
| `runs.csv` | One row per run, including status, final iteration, objective error, elapsed time, and master diagnostics. |
| `first_hits.csv` | First attainment of each threshold, including `reached`, `first_k`, and `first_wall_seconds`. |
| `summary_by_variant.csv` | Counts and aggregate results for each method/curvature variant. |
| `summary_by_tolerance.csv` | Counts and aggregate first-attainment iterations and times for each threshold. |

The online runner also creates incremental event and trajectory records during execution. They are generated locally, not required input files.

In `runs.csv`, **`status=target_reached`** confirms that the final target was attained. Check `last_relative_error`, `iterations`, and `wall_seconds`. Censored, interrupted, and failed runs should not be counted as successful convergence.

Means in the online summary tables are computed over runs that attained the relevant target. Read the attainment counts alongside the means. Online times include expected-objective evaluations and logging performed during the run; objective-evaluation time is also recorded separately.

### Fixed-budget curvature experiments

The main outputs are `runs.csv`, `thresholds.csv`, `checkpoints.csv`, `summary_by_method.csv`, `summary_by_tolerance.csv`, and `kappa_comparison.csv`.

Check `complete` and `N_completed` in `runs.csv`. The field `final_sd_wall_s` measures the SD run, while `ex_post_evaluation_s` measures the subsequent objective evaluation. These timing conventions differ from those of the online stopping experiment.

The default `python_like` policy can accept approximate master solutions after its feasibility checks. Such events are counted in `master_approximate`; this counter is available in both experiment types.

## Reproducibility and rerunning experiments

Use a fresh `--outdir` when changing the configuration. Reusing the same directory with the same configuration skips combinations already recorded in `runs.csv`, including unsuccessful runs. To retry those combinations, select a new directory. An interrupted online trajectory is not resumed from its last iteration.

Record the code revision, Python and dependency versions, seeds, command-line options, and hardware when reporting results. Seeds control the scenario generation; numerical environments can affect solver behavior and measured times.
