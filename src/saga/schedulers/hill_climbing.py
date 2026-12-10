import random
from typing import Dict, Optional, Set

from saga import Network, Schedule, Scheduler, TaskGraph
from saga.schedulers.parameter_annealing import get_perterbed_sort, sort_to_tasks
from saga.schedulers.parametric.components import RandomTopological

# Same number of neighbor evaluations as Parameter_Annealing (START_TEMP = 300, one
# evaluation per degree), so the two searches get an equal budget.
ITERATIONS: int = 300


class Hill_Climbing(Scheduler):
    """Scheduler that uses hill climbing over topological sorts of the task graph.

    It searches the same space, with the same neighbor function and the same greedy
    sort-to-schedule decoding, as ``Parameter_Annealing``. The only difference is the
    acceptance rule: a neighbor is accepted only if its makespan is no worse than the
    current one, so the search never moves uphill. Equal-makespan moves are accepted (as
    annealing does at delta == 0) so the search can drift across plateaus.

    Because it never accepts a worse sort, the current schedule is always the best one
    seen, and that is what it returns.

    Args:
        seed: Seeds the random initial topological sort and the neighbor choices, so a
            given (seed, instance) pair always yields the same schedule. ``schedule``
            calls ``random.seed(seed)`` because ``get_perterbed_sort`` draws from the
            global ``random`` module.
        iterations: Number of neighbors evaluated. Defaults to ``ITERATIONS``.
    """

    # Scheduler is a pydantic model, so these are declared fields, not set in __init__.
    seed: int = 0
    iterations: int = ITERATIONS

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
        node_constraints: Optional[Dict[str, Set[str]]] = None,
    ) -> Schedule:
        if schedule is not None:
            raise NotImplementedError(
                "Hill_Climbing builds every candidate from scratch and does not support "
                "extending an existing partial schedule."
            )

        random.seed(self.seed)
        initial_sort = RandomTopological(seed=self.seed).call(network, task_graph)

        current_sort = initial_sort
        current_schedule = sort_to_tasks(
            current_sort,
            set(),
            task_graph,
            Schedule(task_graph, network, node_constraints=node_constraints),
            network,
            min_start_time,
        )
        current_makespan = current_schedule.makespan

        for _ in range(self.iterations):
            new_sort = get_perterbed_sort(current_sort, task_graph)
            new_schedule = sort_to_tasks(
                new_sort,
                set(),
                task_graph,
                Schedule(task_graph, network, node_constraints=node_constraints),
                network,
                min_start_time,
            )
            new_makespan = new_schedule.makespan
            if new_makespan <= current_makespan:
                current_sort = new_sort
                current_schedule = new_schedule
                current_makespan = new_makespan

        return current_schedule
