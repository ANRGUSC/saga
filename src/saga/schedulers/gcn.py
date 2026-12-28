"""GCNScheduler for deterministic task graphs."""

from pathlib import Path
from math import isfinite
import numpy as np
from pydantic import ConfigDict
from saga import (
    Network,
    TaskGraph,
    Schedule,
    ScheduledTask,
    Scheduler,
    ConstraintViolation,
)
from saga.learning import GCNModel, load_model
from saga.learning.features import encode
from saga.learning.models.gcn import forward


class GCNScheduler(Scheduler):
    """Predict assignments and insert tasks in lexicographic topological order.

    Source: M. Kiamari and B. Krishnamachari, GNNet 2022,
    https://doi.org/10.1145/3565473.3569185. This NumPy adaptation uses
    joint cost scaling, endpoint-conditioned edge updates and a deterministic
    decoder. Train a model before constructing the scheduler. No default
    weights or downloads are required.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: GCNModel

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "GCNScheduler":
        """Load a fitted scheduler without invoking training."""
        return cls(model=load_model(path))

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Schedule | None = None,
        min_start_time: float = 0.0,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> Schedule:
        """Extend a predecessor-closed schedule using the best eligible logit.

        Args:
            network: A network matching the model's processor count.
            task_graph: Directed acyclic computation graph.
            schedule: Optional existing schedule with its own constraints.
            min_start_time: Earliest permitted start for new tasks.
            node_constraints: Allowed node names when constructing a schedule.

        Returns:
            A SAGA schedule. Greedy decoding does not backtrack on sparse networks.
        """
        if len(network.nodes) != self.model.processors:
            raise ValueError(f"Checkpoint requires {self.model.processors} processors")
        result = (
            schedule
            if schedule is not None
            else Schedule(task_graph, network, node_constraints=node_constraints)
        )
        if not task_graph.tasks:
            return result
        f = encode(network, task_graph)
        scores, _ = forward(self.model.params, f.x, f.e, f.src, f.dst)
        for task, ranking in zip(f.tasks, np.argsort(-scores, axis=1, kind="stable")):
            if result.is_scheduled(task):
                continue
            allowed = result.allowed_nodes(task)
            for p in ranking:
                name = f.nodes[p]
                if allowed is not None and name not in allowed:
                    continue
                try:
                    start = result.get_earliest_start_time(
                        task, name, current_moment=min_start_time
                    )
                except ZeroDivisionError:
                    continue
                end = (
                    start
                    + task_graph.get_task(task).cost / network.get_node(name).speed
                )
                if not isfinite(end):
                    continue
                result.add_task(
                    ScheduledTask(name=task, node=name, start=start, end=end)
                )
                break
            else:
                raise ConstraintViolation(f"No feasible placement for {task}")
        return result
