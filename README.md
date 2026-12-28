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

### Training and using GCNScheduler

The scheduler follows [Kiamari and Krishnamachari (GNNet 2022)](https://doi.org/10.1145/3565473.3569185). Train on a collection of (Network, TaskGraph) pairs. Evaluate on separate instances. Training is explicit and never runs inside schedule().

```python
from saga.learning import train_gcn
from saga.schedulers import HeftScheduler, GCNScheduler
from saga.utils.random_graphs import get_network, get_diamond_dag

examples = [(get_network(4), get_diamond_dag()) for _ in range(24)]
model = train_gcn(examples[:20], teacher=HeftScheduler(),
                  validation=examples[20:], epochs=5, seed=17)
model.save("diamond.npz")
scheduler = GCNScheduler.from_checkpoint("diamond.npz")
schedule = scheduler.schedule(get_network(4), get_diamond_dag())
```

This example exercises the API. Choose representative training graphs for the application. A checkpoint supports different DAG sizes but requires the same processor count. Processors are ordered by increasing speed and then by name. Use any deterministic SAGA teacher returning a complete schedule, or supply labels directly to fit_gcn. Checkpoint metadata identifies the teacher, seed, number of examples and selected epoch.

The NumPy model updates both task and arc embeddings. It jointly scales execution and transfer times by the largest finite cost per graph. It predicts processor labels, then uses earliest feasible insertion in lexicographic topological order. This decoder can change the teacher's local task order. The decoder respects eligibility and existing predecessor-closed partial schedules but does not backtrack on disconnected networks. The model requires finite positive processor speeds. No new package dependencies, default weights or automatic downloads are needed.

See the [cross-dataset experiment](scripts/experiments/gcn/README.md) for the four-teacher design.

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
