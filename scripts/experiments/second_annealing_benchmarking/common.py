"""Shared configuration for the local-search experiment.

HEFT and CPoP are deterministic and run once per instance. Parameter_Annealing and
Hill_Climbing are stochastic (random initial topological order plus random
perturbations), so each is run ``num_samples`` times per instance with distinct,
reproducible seeds.
"""

import logging
import os
import pathlib
import random
from typing import Callable, Dict, Optional, Set

import saga.schedulers.parameter_annealing as parameter_annealing_module
from saga import Network, Schedule, Scheduler, TaskGraph
from saga.schedulers.parameter_annealing import Parameter_Annealing
from saga.schedulers.parametric import ParametricScheduler
from saga.schedulers.parametric.components import (
    CPoPRanking,
    RandomTopological,
    UpwardRanking,
    insert_funcs,
)

try:  # hill_climbing.py placed next to parameter_annealing.py in saga/schedulers/
    from saga.schedulers.hill_climbing import Hill_Climbing
except ImportError:  # or the copy that sits in this folder
    from hill_climbing import Hill_Climbing

logging.basicConfig(level=logging.ERROR)

thisdir = pathlib.Path(__file__).parent.resolve()

SchedulerFactory = Callable[[int], Scheduler]
"""Builds a scheduler for a given sample seed. Deterministic schedulers ignore the seed."""


class SeededAnnealing(Parameter_Annealing):
    """Parameter_Annealing with a reproducible seed.

    The base scheduler draws from the global ``random`` module and from a module-level
    ``random_sorter`` created once with a fixed seed, so without this wrapper every
    sample would share the same initial order and results would depend on call order.
    Here both are reseeded at the start of every ``schedule`` call.
    """

    # Scheduler is a pydantic model, so the seed is a declared field, not set in __init__.
    seed: int = 0

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
        node_constraints: Optional[Dict[str, Set[str]]] = None,
    ) -> Schedule:
        random.seed(self.seed)
        parameter_annealing_module.random_sorter = RandomTopological(seed=self.seed)
        return super().schedule(
            network,
            task_graph,
            schedule=schedule,
            min_start_time=min_start_time,
            node_constraints=node_constraints,
        )


def heft(seed: int) -> Scheduler:
    return ParametricScheduler(
        initial_priority=UpwardRanking(), insert_task=insert_funcs["EFT_Insert"]
    )


def cpop(seed: int) -> Scheduler:
    return ParametricScheduler(
        initial_priority=CPoPRanking(), insert_task=insert_funcs["EFT_Insert_CP"]
    )


def parameter_annealing(seed: int) -> Scheduler:
    return SeededAnnealing(seed=seed)


def hill_climbing(seed: int) -> Scheduler:
    return Hill_Climbing(seed=seed)


saga_schedulers: Dict[str, SchedulerFactory] = {
    "HEFT": heft,
    "CPoP": cpop,
    "ParameterAnnealing": parameter_annealing,
    "HillClimbing": hill_climbing,
}

# Number of independent samples (seeds) per instance. Deterministic schedulers need one.
# Sample k of ParameterAnnealing and sample k of HillClimbing share a seed, so both start
# from the same random topological order. Each sample runs 300 full schedules.
num_samples: Dict[str, int] = {
    "HEFT": 1,
    "CPoP": 1,
    "ParameterAnnealing": 30,
    "HillClimbing": 30,
}

# Every instance's network is scaled so that the mean communication time over the mean
# computation time equals this value (see the priority-function experiment).
target_ccr: float = 1.0

exclude_datasets: Set[str] = {
    "bwa",
    "cycles",
    "epigenomics",
    "genome",
    "montage",
    "seismology",
    "soykb",
    "srasearch",
    "blast",
}

datadir = thisdir.joinpath("data", "benchmarking")
resultsdir = thisdir.joinpath("results", "benchmarking")
outputdir = thisdir.joinpath("output", "benchmarking")

num_processors = max(1, (os.cpu_count() or 1) - 3)

os.environ["SAGA_DATA_DIR"] = str(datadir)
