"""Multiobjective list scheduling."""

from pydantic import Field
from saga import ConstraintViolation, Network, Schedule, TaskGraph
from saga.pareto_search import ParetoScheduler, domains, insert, rank_and_distance
from saga.schedulers.heft import heft_rank_sort


class MOHEFT(ParetoScheduler):
    """Bounded list search adapted from Durillo et al., doi:10.1109/CloudCom.2012.6427573.

    Metrics must work on prefixes. Keep additional fronts if the first front fits, since prefix dominance need not survive later transfers.
    """

    width: int = Field(default=16, ge=1)

    def frontier(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Schedule | None = None,
        min_start_time: float = 0.0,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> list[Schedule]:
        """Retain up to width alternatives at each task in HEFT order.

        Args:
            network: Processors and links.
            task_graph: DAG to schedule.
            schedule: Optional prefix with its own eligibility constraints.
            min_start_time: Earliest start for new tasks.
            node_constraints: Eligible processors per task for a new schedule.

        Returns:
            One witness for every distinct nondominated cost vector found.
        """
        start = (
            schedule
            if schedule is not None
            else Schedule(task_graph, network, node_constraints=node_constraints)
        )
        choices = domains(network, task_graph, start.node_constraints)
        beam = [start]
        for task in heft_rank_sort(network, task_graph):
            if start.is_scheduled(task):
                continue
            children = []
            for parent in beam:
                for node in choices[task]:
                    trial = parent.model_copy(deep=True)
                    if insert(trial, task, node, min_start_time):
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
