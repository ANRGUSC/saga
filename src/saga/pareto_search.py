"""Shared Pareto selection and optional multi-result scheduler interface."""

from abc import abstractmethod
from collections.abc import Sequence
from pydantic import Field
from math import inf
from saga import ConstraintViolation, Network, Schedule, ScheduledTask, TaskGraph
from saga.objectives import Metric, checked
from saga.pareto import Point, dominates, frontier
from saga import Scheduler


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


def insert(schedule: Schedule, task: str, node: str, earliest: float = 0) -> bool:
    """Insert in the earliest feasible gap. Return False for an unreachable input."""
    for edge in schedule.task_graph.in_edges(task):
        source = schedule.get_scheduled_task(edge.source).node
        if schedule.network.get_edge(source, node).speed <= 0:
            return False
    start = schedule.get_earliest_start_time(task, node, current_moment=earliest)
    duration = (
        schedule.task_graph.get_task(task).cost / schedule.network.get_node(node).speed
    )
    schedule.add_task(
        ScheduledTask(name=task, node=node, start=start, end=start + duration)
    )
    return True


class ParetoScheduler(Scheduler):
    """Minimize a sequence of costs, with lexicographic preference for a single result."""

    metrics: tuple[Metric, ...] = Field(min_length=2)

    def point(self, schedule: Schedule) -> Point:
        """Evaluate all costs in the configured preference order."""
        return tuple(checked(f(schedule)) for f in self.metrics)

    def witnesses(self, plans: Sequence[Schedule]) -> list[Schedule]:
        """Keep one schedule per nondominated vector in lexicographic order."""
        by_point = {self.point(s): s for s in plans}
        return [by_point[p] for p in frontier(by_point)]

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Schedule | None = None,
        min_start_time: float = 0.0,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> Schedule:
        """Select the lexicographically first solution on the computed frontier.

        Args:
            network: Processors and links.
            task_graph: DAG to schedule.
            schedule: Optional predecessor-closed prefix, left unchanged.
            min_start_time: Earliest start for new tasks.
            node_constraints: Eligibility when creating a schedule.

        Returns:
            One schedule minimizing the first metric among the solutions found.
        """
        return self.frontier(
            network, task_graph, schedule, min_start_time, node_constraints
        )[0]

    @abstractmethod
    def frontier(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Schedule | None = None,
        min_start_time: float = 0.0,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> list[Schedule]:
        """Search for feasible schedules under optional task restrictions."""
        raise NotImplementedError


def priority_order(network: Network, graph: TaskGraph) -> list[str]:
    """Use HEFT ranks unless zero speeds make the mean delay undefined.

    Args:
        network: Processors and links, possibly with unavailable resources.
        graph: Workflow to order.

    Returns:
        HEFT order, or a deterministic topological order on sparse inputs.
    """
    import networkx as nx
    from saga.schedulers.heft import heft_rank_sort

    if any(n.speed <= 0 for n in network.nodes) or any(
        e.speed <= 0 for e in network.edges
    ):
        return list(nx.lexicographical_topological_sort(graph.graph))
    return heft_rank_sort(network, graph)
