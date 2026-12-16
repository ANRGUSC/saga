import pathlib
from typing import List, Optional
import numpy as np

from saga import (
    ConstraintViolation,
    Network,
    Schedule,
    ScheduledTask,
    Scheduler,
    TaskGraph,
    _finish_time,
)
from saga.schedulers.cpop import upward_rank

thisdir = pathlib.Path(__file__).resolve().parent


def heft_rank_sort(network: Network, task_graph: TaskGraph) -> List[str]:
    """Sort tasks based on their rank (as defined in the HEFT paper).

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        List[str]: The sorted list of tasks.
    """
    urank = upward_rank(network, task_graph)
    topological_sort = {
        node.name: i for i, node in enumerate(reversed(task_graph.topological_sort()))
    }
    rank = {node: (urank[node], topological_sort[node]) for node in urank}
    order = sorted(list(rank.keys()), key=lambda x: rank.get(x, 0.0), reverse=True)
    return order


class HeftScheduler(Scheduler):
    """Schedules tasks using the HEFT algorithm.

    Source: https://dx.doi.org/10.1109/71.993206
    """

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        """Schedule the tasks on the network.

        Args:
            network (nx.Graph): The network graph.
            task_graph (nx.DiGraph): The task graph.
            schedule (Optional[Schedule], optional): An existing partial schedule to
                extend. Defaults to None.
            min_start_time (float, optional): The minimum start time. Defaults to 0.0.

        Returns:
            Schedule: The resulting schedule.

        Raises:
            ConstraintViolation: If no node in the network is allowed to run a task.
            ValueError: If no eligible node gives a finite finish time.
        """
        schedule_order = heft_rank_sort(network, task_graph)
        schedule = schedule if schedule is not None else Schedule(task_graph, network)

        for task_name in schedule_order:
            if schedule.is_scheduled(task_name):
                continue

            allowed = schedule.allowed_nodes(task_name)
            candidates = (
                network.nodes
                if allowed is None
                else [node for node in network.nodes if node.name in allowed]
            )
            if not candidates:
                raise ConstraintViolation(
                    f"Task {task_name} has no allowed node in the network."
                )

            cost = task_graph.get_task(task_name).cost
            min_finish_time = np.inf
            best = None
            for node in candidates:
                start_time = schedule.get_earliest_start_time(
                    task=task_name,
                    node=node,
                    append_only=False,
                    current_moment=min_start_time,
                )
                finish_time = _finish_time(start_time, cost / node.speed)
                if finish_time < min_finish_time:
                    min_finish_time = finish_time
                    # Subtracting runtime from the rounded finish can move the start earlier.
                    best = (node, start_time)

            if best is None:
                raise ValueError(f"Task {task_name} has no finite finish time.")
            best_node, best_start_time = best
            new_task = ScheduledTask(
                node=best_node.name,
                name=task_name,
                start=best_start_time,
                end=min_finish_time,
            )
            schedule.add_task(new_task)

        return schedule
