"""Schedule independent workflows released together at time zero."""

from collections.abc import Mapping, Sequence
from math import isfinite
from statistics import fmean

from saga import Network, Schedule, TaskGraph
from saga.schedulers.heft import heft_rank_sort
from saga.schedulers.parametric.components import GreedyInsert

_SOURCE = "__super_source__"
_SINK = "__super_sink__"


class WorkflowBatch:
    """Compose named DAGs while retaining each workflow's task identities.

    Use task_graph with ordinary SAGA schedulers, or schedule() for joint
    or workflow-priority HEFT insertion. Constraints use (workflow, task)
    keys so two workflows can restrict identically named tasks independently.
    """

    def __init__(
        self,
        workflows: Mapping[str, TaskGraph],
        *,
        node_constraints: Mapping[tuple[str, str], set[str]] | None = None,
    ) -> None:
        if not workflows:
            raise ValueError("Expected at least one workflow")
        self._names: dict[str, dict[str, str]] = {}
        tasks: list[tuple[str, float]] = []
        edges: list[tuple[str, str, float]] = []
        for key, graph in workflows.items():
            # Length prefix keeps names unique even if either part contains ':'.
            names = {
                t.name: f"{len(key)}:{key}:{t.name}"
                for t in graph.tasks
                if t.name not in (_SOURCE, _SINK)
            }
            if not names:
                raise ValueError(f"Workflow {key!r} has no tasks")
            self._names[key] = names
            tasks.extend(
                (names[t.name], t.cost) for t in graph.tasks if t.name in names
            )
            edges.extend(
                (names[e.source], names[e.target], e.size)
                for e in graph.dependencies
                if e.source in names and e.target in names
            )
        # Recreate shared zero-cost endpoints once for the combined graph.
        self.task_graph = TaskGraph.create(tasks, edges)
        self.node_constraints = {
            self.task_name(w, t): set(nodes)
            for (w, t), nodes in (node_constraints or {}).items()
        }

    def task_name(self, workflow: str, task: str) -> str:
        """Look up a local task in the combined graph."""
        try:
            return self._names[workflow][task]
        except KeyError as exc:
            raise ValueError(
                f"Unknown workflow/task pair {(workflow, task)!r}"
            ) from exc

    def schedule(
        self, network: Network, *, priority: Sequence[str] | None = None
    ) -> Schedule:
        """Use joint HEFT ranks or group insertions by workflow, highest first.

        Priority controls insertion order. A later workflow may fill an
        earlier gap without moving any task already placed.
        """
        order = heft_rank_sort(network, self.task_graph)
        if priority is not None:
            if len(priority) != len(self._names) or set(priority) != self._names.keys():
                raise ValueError("Priority must list each workflow exactly once")
            group = {
                task: i
                for i, key in enumerate(priority)
                for task in self._names[key].values()
            }
            group[_SOURCE] = -1
            group[_SINK] = len(priority)
            # Stable sort preserves HEFT order within each independent DAG.
            order.sort(key=group.__getitem__)

        result = Schedule(
            self.task_graph, network, node_constraints=self.node_constraints
        )
        insert = GreedyInsert()
        for task in order:
            insert.call(network, self.task_graph, result, task)
        return result

    def completion_times(self, schedule: Schedule) -> dict[str, float]:
        """Return the last real task finish in each workflow, excluding shared endpoints."""
        if (
            schedule.task_graph is not self.task_graph
            and schedule.task_graph != self.task_graph
        ):
            raise ValueError("Schedule belongs to another task graph")
        return {
            key: max(schedule.get_scheduled_task(t).end for t in names.values())
            for key, names in self._names.items()
        }

    def mean_flow_time(self, schedule: Schedule) -> float:
        """Mean time from the common release at zero to completion."""
        return fmean(self.completion_times(schedule).values())

    def max_slowdown(self, schedule: Schedule, baselines: Mapping[str, float]) -> float:
        """Worst ratio to a workflow's isolated runtime on the same network."""
        if baselines.keys() != self._names.keys() or any(
            not isfinite(t) or t <= 0 for t in baselines.values()
        ):
            raise ValueError("Supply one finite positive baseline per workflow")
        return max(
            end / baselines[key] for key, end in self.completion_times(schedule).items()
        )
