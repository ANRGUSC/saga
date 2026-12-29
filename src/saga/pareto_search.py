"""Schedulers returning a set of schedules, separate from Scheduler.schedule."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from math import inf
from saga import ConstraintViolation, Network, Schedule, ScheduledTask, TaskGraph
from saga.objectives import Metric, checked
from saga.pareto import Point, dominates, frontier
from saga.schedulers.heft import heft_rank_sort


def rank_and_distance(points: Sequence[Point]) -> list[tuple[int, float]]:
    """Return (front index, negative crowding distance), smaller is better."""
    beaten: list[list[int]] = [[] for _ in points]
    count = [0] * len(points)
    for i, p in enumerate(points):
        for j in range(i):
            if dominates(p, points[j]):
                beaten[i].append(j)
                count[j] += 1
            elif dominates(points[j], p):
                beaten[j].append(i)
                count[i] += 1
    ranks = [0] * len(points)
    distance = [0.0] * len(points)
    current = [i for i, n in enumerate(count) if n == 0]
    level = 0
    while current:
        for axis in range(len(points[0])):
            order = sorted(current, key=lambda i: points[i][axis])
            span = points[order[-1]][axis] - points[order[0]][axis]
            if not span:
                continue
            distance[order[0]] = distance[order[-1]] = inf
            for left, i, right in zip(order, order[1:], order[2:]):
                distance[i] += (points[right][axis] - points[left][axis]) / span
        following = []
        for i in current:
            ranks[i] = level
            for j in beaten[i]:
                count[j] -= 1
                if not count[j]:
                    following.append(j)
        current = following
        level += 1
    return [(rank, -d) for rank, d in zip(ranks, distance)]


def domains(
    network: Network, graph: TaskGraph, pins: dict[str, set[str]] | None
) -> dict[str, list[str]]:
    result = {}
    for t in graph.tasks:
        allowed = pins.get(t.name) if pins is not None else None
        choices = sorted(
            n.name
            for n in network.nodes
            if n.speed > 0 and (allowed is None or n.name in allowed)
        )
        if not choices:
            raise ConstraintViolation(f"No eligible processor for {t.name}")
        result[t.name] = choices
    return result


def insert(schedule: Schedule, task: str, node: str) -> bool:
    """Insert in the earliest feasible gap. Return False for an unreachable input."""
    for edge in schedule.task_graph.in_edges(task):
        source = schedule.get_scheduled_task(edge.source).node
        if schedule.network.get_edge(source, node).speed <= 0:
            return False
    start = schedule.get_earliest_start_time(task, node)
    duration = (
        schedule.task_graph.get_task(task).cost / schedule.network.get_node(node).speed
    )
    schedule.add_task(
        ScheduledTask(name=task, node=node, start=start, end=start + duration)
    )
    return True


@dataclass(frozen=True)
class ParetoScheduler(ABC):
    """Return one witness per distinct nondominated vector found. All costs minimized."""

    metrics: Sequence[Metric]

    def __post_init__(self) -> None:
        if len(self.metrics) < 2:
            raise ValueError("Supply at least two metrics")

    def point(self, schedule: Schedule) -> Point:
        return tuple(checked(f(schedule)) for f in self.metrics)

    def witnesses(self, plans: Sequence[Schedule]) -> list[Schedule]:
        by_point = {self.point(s): s for s in plans}
        return [by_point[p] for p in frontier(by_point)]

    @abstractmethod
    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        *,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> list[Schedule]:
        """Search for feasible schedules under optional per-task restrictions."""


@dataclass(frozen=True)
class MOHEFT(ParetoScheduler):
    """Bounded list search adapted from Durillo et al., doi:10.1109/CloudCom.2012.6427573.

    Metrics must work on prefixes. Keep additional fronts if the first
    front fits, since prefix dominance need not survive later transfers.
    """

    width: int = 16

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.width < 1:
            raise ValueError("width must be positive")

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        *,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> list[Schedule]:
        choices = domains(network, task_graph, node_constraints)
        beam = [Schedule(task_graph, network, node_constraints=node_constraints)]
        for task in heft_rank_sort(network, task_graph):
            children = []
            for parent in beam:
                for node in choices[task]:
                    trial = parent.model_copy(deep=True)
                    if insert(trial, task, node):
                        children.append(trial)
            if not children:
                raise ConstraintViolation(f"No retained placement can reach {task}")
            if len(children) > self.width:
                priorities = rank_and_distance([self.point(s) for s in children])
                indices = sorted(range(len(children)), key=priorities.__getitem__)
                beam = [children[i] for i in indices[: self.width]]
            else:
                beam = children
        return self.witnesses(beam)
