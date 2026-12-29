"""HEFT-initialized assignment search with fixed chronological order."""

from typing import ClassVar
from abc import abstractmethod
from math import inf, isfinite
from pydantic import Field
import networkx as nx
from saga import (
    EPS,
    ConstraintViolation,
    Network,
    Schedule,
    ScheduledTask,
    Scheduler,
    TaskGraph,
)
from saga.objectives import Metric, checked
from ._population import Cost, Method, Vector, _solve


class _MappingScheduler(Scheduler):
    objective: Metric | None = Field(
        default=None,
        exclude_if=lambda x: x is None,
        description="Minimize a finite complete-schedule metric. Default: makespan.",
    )

    @abstractmethod
    def _optimize(self, initial: Vector, sizes: Vector, cost: Cost) -> Vector:
        """Return an assignment for the fixed-order decoder."""
        raise NotImplementedError

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Schedule | None = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        """Improve a HEFT-style mapping while preserving its chronological order.

        Args:
            network: Processor and link speeds.
            task_graph: Precedence graph to schedule.
            schedule: Optional predecessor-closed partial schedule to extend in place.
            min_start_time: Earliest start of any newly scheduled task.

        Returns:
            The best schedule found, retaining the initial mapping on ties.
        """
        result = schedule if schedule is not None else Schedule(task_graph, network)
        topo = list(nx.lexicographical_topological_sort(task_graph.graph))
        pending = [t for t in topo if not result.is_scheduled(t)]
        if not pending:
            return result
        nodes = sorted(n.name for n in network.nodes if n.speed > 0)
        if not nodes:
            raise ValueError("A positive-speed processor is required")
        domains = {}
        for t in pending:
            allowed = result.allowed_nodes(t)
            domains[t] = [p for p in nodes if allowed is None or p in allowed]
            if not domains[t]:
                raise ConstraintViolation(f"No eligible processor for {t}")
        fixed = {
            t: result.get_scheduled_task(t) for t in topo if result.is_scheduled(t)
        }
        if any(
            e.target in fixed and e.source not in fixed for e in task_graph.dependencies
        ):
            raise ValueError("Committed tasks must be predecessor-closed")
        # Treat zero-speed links as unavailable, including for control edges.
        links = {
            (u.name, v.name): network.get_edge(u.name, v.name).speed
            for u in network.nodes
            for v in network.nodes
        }

        def transfer(u: str, v: str, size: float) -> float:
            speed = links[u, v]
            return size / speed if speed > 0 else inf

        duration = {
            (t, p): task_graph.get_task(t).cost / network.get_node(p).speed
            for t in pending
            for p in domains[t]
        }
        incoming = {
            t: sorted((e.source, e.size) for e in task_graph.in_edges(t))
            for t in pending
        }
        # Rank using mean costs. Keep a topological tie-break for zero-cost edges.
        delays = [
            1 / e.speed
            for e in sorted(network.edges, key=lambda e: (e.source, e.target))
            if e.speed > 0
        ]
        unit = sum(delays) / len(delays) if delays else 0.0
        ranks: dict[str, float] = {}
        for t in reversed(pending):
            ranks[t] = sum(duration[t, p] for p in domains[t]) / len(domains[t]) + max(
                (ranks[e.target] + unit * e.size for e in task_graph.out_edges(t)),
                default=0.0,
            )
        # Frozen tasks form a prefix on each processor. Use insertion among new tasks.
        floor = {
            p: max(min_start_time, 0.0, max((s.end for s in result[p]), default=0.0))
            for p in nodes
        }
        slots: dict[str, list[tuple[float, float]]] = {p: [] for p in nodes}
        placed = {t: (s.node, s.start, s.end) for t, s in fixed.items()}
        for t in sorted(pending, key=lambda u: -ranks[u]):
            options = []
            for p in domains[t]:
                a = floor[p]
                for parent, size in incoming[t]:
                    q, _, end = placed[parent]
                    a = max(a, end + transfer(q, p, size))
                length = duration[t, p]
                for lo, hi in slots[p]:
                    if a + length <= lo:
                        break
                    a = max(a, hi)
                options.append((a + length, p, a))
            finish, p, start = min(options)
            if not isfinite(finish):
                raise ValueError("No reachable placement found during initialization")
            placed[t] = p, start, finish
            slots[p].append((start, finish))
            slots[p].sort()
        order = sorted(pending, key=lambda u: (placed[u][1], placed[u][2]))
        initial = tuple(domains[t].index(placed[t][0]) for t in order)
        sizes = tuple(len(domains[t]) for t in order)
        frozen = {t: (s.node, s.end) for t, s in fixed.items()}
        prefix = result.makespan

        def decode(x: Vector, commit: bool = False) -> float:
            # Only custom metrics need materialized trial schedules.
            target = (
                result
                if commit
                else (
                    result.model_copy(deep=True) if self.objective is not None else None
                )
            )
            free = floor.copy()
            done = frozen.copy()
            for t, index in zip(order, x):
                p = domains[t][index]
                a = free[p]
                for parent, size in incoming[t]:
                    q, end = done[parent]
                    a = max(a, end + transfer(q, p, size))
                if not isfinite(a):
                    return inf
                b = a + duration[t, p]
                done[t] = p, b
                free[p] = b
                if target is not None:
                    target.add_task(ScheduledTask(node=p, name=t, start=a, end=b))
            if not commit and target is not None and self.objective is not None:
                return checked(self.objective(target))
            return max(prefix, max(free.values()))

        best = self._optimize(initial, sizes, decode)
        decode(best, True)
        return result


class _RandomizedScheduler(_MappingScheduler):
    """Common controls for stochastic assignment methods."""

    method: ClassVar[Method]
    seed: int = Field(default=0, description="Seed of the private random generator.")
    evaluations: int = Field(
        default=1024, ge=1, description="Candidate evaluations after initialization."
    )

    def _optimize(self, initial: Vector, sizes: Vector, cost: Cost) -> Vector:
        return _solve(
            self.method, initial, sizes, cost, self.evaluations, self.seed, EPS
        )
