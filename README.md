# SAGA

[![CI](https://github.com/ANRGUSC/saga/actions/workflows/ci.yml/badge.svg)](https://github.com/ANRGUSC/saga/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/anrg-saga.svg)](https://badge.fury.io/py/anrg-saga)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

SAGA: **S**cheduling **A**lgorithms **Ga**thered.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ANRGUSC/saga?quickstart=1)

## Introduction

SAGA – Scheduling Algorithms Gathered – is a Python toolkit/library for designing, comparing, and visualising DAG-based computational workflow-scheduler performance on heterogeneous compute networks (also known as dispersed computing).
It ships with a collection of scheduling algorithms, including classic heuristics (HEFT, CPOP), brute-force baselines, SMT-based optimisers, and more, all under one cohesive API.

The algorithms are all implemented in Python using a common interface.  Scripts for validating and comparing the performance of the algorithms are also provided.


[Tutorial: Change processor selection in five lines of Python](scripts/examples/placement_scores/README.md) using a custom score or one of five resource objectives.

## Prerequisites

### Python Version

This repository requires **Python 3.12 or newer** and is tested against 3.12 and 3.13. To ensure compatibility and ease of environment management, we recommend using **[uv](https://docs.astral.sh/uv/)**, a fast Python package and project manager.

To create a new virtual environment with Python 3.12 (uv will download Python 3.12 for you if it isn't already installed):

```bash
uv venv --python 3.12
source .venv/bin/activate
```

For more information on managing Python versions with uv, refer to the [uv documentation](https://docs.astral.sh/uv/guides/install-python/).

## Usage

### Installation

#### Local Installation

Clone the repository and install the requirements:

```bash
git clone https://github.com/ANRGUSC/saga.git
cd saga
uv sync
```

`uv sync` creates a `.venv` with the project and its development dependencies. Prefix commands with `uv run` to use it without activating it, for example `uv run pytest ./tests`. The rest of this README uses that form.

### Running the Tests

Unit tests generate random task graphs and networks to verify scheduler correctness. They also check the RandomVariable utilities used for stochastic scheduling.

#### Locally

You can run the tests using `pytest`:

```bash
uv run pytest ./tests
```

You may want to skip some of the tests that are too slow.
You can do this directly:
```bash
uv run pytest ./tests -k "not (branching and (BruteForceScheduler or SMTScheduler))"
```

or by setting a timeout for the tests:

```bash
uv run pytest ./tests --timeout=60
```

To run a specific test or scheduler-task combination, use the `-k` option. For example, to run the `HeftScheduler` tests on the `diamond` task graph:

```bash
uv run pytest ./tests -k "HeftScheduler and diamond"
```

### Linting and Type Checking

The CI pipeline also runs a linter and type checker. You can run these locally:

```bash
# Lint with ruff
uv run ruff check src/saga

# Check formatting with ruff
uv run ruff format --check src/saga

# Type check with mypy
uv run mypy src/saga --ignore-missing-imports
```

To auto-fix lint issues or reformat code:

```bash
uv run ruff check src/saga --fix
uv run ruff format src/saga
```

### Running the Algorithms

The algorithms are implemented as Python modules. The following example shows how to run the HEFT algorithm on a workflow:

```python
from saga.schedulers import HeftScheduler

scheduler = HeftScheduler()
network: Network = ...
task_graph: TaskGraph = ...
scheduler.schedule(network, task_graph)
```

### Local search and metaheuristic scheduling

`SteepestDescentScheduler()` deterministically evaluates every eligible single-task reassignment and applies the best strict improvement until no move improves makespan by more than EPS. It fixes the chronological order of the initial HEFT-style schedule, so this local optimum need not be globally optimal. With n tasks and m eligible processors per task, each pass evaluates n(m−1) candidates, including the final pass. There is no random seed or proposal limit. The neighborhood is a fixed-order restriction of the relocation moves in [Porto and Ribeiro (1995)](https://doi.org/10.1142/S012905339500004X), without tabu memory.

`SimulatedAnnealingScheduler`, `GeneticScheduler` and `ParticleSwarmScheduler` accept `seed` (default 0) and `evaluations` (default 1024 proposals after initialization). Import them from `saga.schedulers` and use the same interface as HEFT. Each constructs a deterministic HEFT-style insertion schedule with lexical ties, fixes its chronological task order and searches processor assignments. Every move recomputes earliest starts in this order. The initial assignment remains eligible. No method guarantees optimality or improvement over another HEFT implementation.

- [Orsila et al.](https://zakalwe.fi/~shd/publications/orsila_parameterizing_simulated_annealing_2006.pdf) motivate single-task moves and logistic acceptance normalized by initial cost. Geometric temperature steps span one nominal neighborhood each, with a fixed proposal budget and relative temperature range 0.04 to 0.0002 when at least two levels fit.
- [Daoud and Kharma](https://doi.org/10.1016/j.jpdc.2011.05.005) motivate heuristic seeding, rank selection with replacement and elitism. The fixed order permits two-cut processor crossover with single-gene relocation instead of task-list swaps. The two best individuals survive each generation.
- [Wang and Zuo](https://doi.org/10.1109/JAS.2021.1003982) motivate rounded resource coordinates. The swarm uses bounded position updates with personal and global attraction, without optimizing priorities or cloud leasing. Both population methods use up to 16 members.

These are adaptations. The methods share the [HEFT](https://doi.org/10.1109/71.993206) initial priority rule. Eligibility lists are sorted by node name, so processor labels can affect swarm distances. Committed jobs must be predecessor-closed and are treated as a frozen prefix per processor. Zero-speed links are unavailable. On sparse networks or with placement restrictions, greedy initialization may raise an error even if another initial assignment would be feasible.

### Examples

The repository contains several example scripts illustrating different algorithms and scenarios.
You can find them under [scripts/examples](./scripts/examples). To run an example, use:

```bash
uv run python scripts/examples/<example_name>/main.py
```

The table of contents in `scripts/examples/Readme.md` lists examples ranging from basic usage to dynamic networks and scheduler comparisons.


### Experiments
To reproduce the experiments from papers using SAGA, see the [experiments](./scripts/experiments) directory.

### Reference
A research paper that goes with this repo and that contains useful details is available online at [ArXiV](https://arxiv.org/pdf/2403.07120).


### Acknowledgements

This work was supported in part by Army Research Laboratory under Cooperative Agreement [W911NF-17-2-0196](https://www.usaspending.gov/award/ASST_NON_W911NF1720196_097).

This material is based upon work supported by the National Science Foundation under Award No. [2451267](https://www.nsf.gov/awardsearch/show-award?AWD_ID=2451267).

### Shared scheduling objectives

[Use one objective for greedy placement and complete schedules](scripts/examples/placement_scores/README.md#5-reuse-the-objective-on-complete-schedules) with `saga.objectives`.

### Compare local and population searches across objectives

Run `uv run python scripts/examples/search_objectives/main.py` for a
[reproducible comparison](scripts/examples/search_objectives/main.py).
Choose `GeneticScheduler(objective=energy(power, per_unit), seed=7, evaluations=64)`
or pass any finite deterministic function of a full schedule. The default
keeps the fast makespan decoder. Custom metrics evaluate isolated candidate
schedules, including any frozen prefix. Costs are minimized and may be negative.
The example reports seconds, joules, seconds per input and failure probability
for every optimization target. The fast node uses 3 J per work unit versus
1 J on the slow one. All-local makespans are 3 and 6 seconds respectively.

Steepest descent scans entire neighborhoods. The other three methods use
the same proposal budget after initialization. Fix a seed for repeatability,
then compare several seeds at equal budgets. Report wall time separately,
since metric evaluation may dominate search. The fixed HEFT order limits
the assignments and timings explored.

### Pareto analysis

Run `uv run python scripts/examples/pareto/fork_join.py` to reproduce the
[81-placement example](scripts/examples/pareto/fork_join.py) and write
`fork_join.pdf`. Both axes are minimized. Seven points are nondominated,
but only five minimize a weighted sum. A deadline of 8 recovers the best
on-time reliability, a point the weighted sweep cannot reach.

Use `saga.pareto.weighted_sum(metrics, weights, bounds)` with fixed,
increasing reference ranges. Omit bounds to combine raw costs. Select
among completed schedules with `minimize(plans, failure, [Limit(time, 8)])`.
This filters the supplied candidates and reports an empty feasible set.
It does not enforce feasibility during search. For two costs,
`supported_weights(points)` intersects linear inequalities using exact
fractions of the input values and normalizes over the entire supplied set.
These results describe the sampled frontier unless enumeration is exhaustive.

### Multiobjective list scheduling

Run `uv run python scripts/examples/pareto/moheft_demo.py` for the
[comparison with weighted HEFT and enumeration](scripts/examples/pareto/moheft_demo.py).
`MOHEFT(metrics=metrics, width=16).frontier(net, dag)` in `saga.schedulers`
returns one schedule per distinct nondominated vector it finds. Each step
extends retained schedules with the next HEFT-ranked task. When two
prefixes place the fork on different processors, the slower prefix may
later avoid a transfer. This adaptation retains additional dominance
fronts when space permits and uses crowding distance to spread the choices.

Use metrics defined on partial schedules. Increasing width consumes more
memory and can change which trade-offs survive. Width 81 explores every
assignment on this example. A fixed task order need not cover every
possible schedule on other graphs. The plot uses full-enumeration ranges
for the 11 greedy weights. This is a heuristic comparison, distinct from
optimizing a weighted sum exactly over all placements.

Like HEFT, `schedule()` returns one Schedule. It chooses the first solution in lexicographic metric order. Use `frontier()` to retain the alternatives.

### NSGA-II on processor assignments

Run `uv run python scripts/examples/pareto/nsga2_demo.py` for a [seeded comparison](scripts/examples/pareto/nsga2_demo.py) of NSGA-II, MOHEFT, exact enumeration and a weighted sweep. The example reports frontier coverage, two-dimensional hypervolume to a common reference of (10, 0.3), and elapsed seconds. Weighted selection uses already enumerated schedules, so its timing excludes generating them.

Import `NSGAII` from `saga.schedulers`. Use `NSGAII(metrics=(makespan(), failure), population=16, generations=20, seed=7).frontier(net, dag)` for all retained trade-offs, or `schedule()` for the lexicographically first one. The population contains distinct processor assignments in HEFT order. Each generation uses rank and crowding tournaments, one-point crossover (probability 0.9), single-coordinate mutation (0.2) and elitist replacement. Crossover and mutation rates are per child. This adaptation of [Deb et al.](https://doi.org/10.1109/4235.996017) shares the scalar search's processor-index representation and relocation move. It decodes with earliest-gap insertion. Bounded initialization can miss a feasible assignment on a sparse network. A fixed order and a finite population do not guarantee an exact frontier.

Try generations 0, 5 and 20 with the same seed to inspect progress. Then vary seeds, compare at equal budgets and report runtimes. Larger populations can preserve more alternatives but ranking costs quadratic time in population size for a fixed number of metrics.
