from saga import Network, Schedule, TaskGraph
from ._mapping import _MappingScheduler


class SimulatedAnnealingScheduler(_MappingScheduler):
    """Adapt Orsila et al. (2006) using single-task moves and normalized logistic acceptance. Geometric cooling uses a fixed budget instead of a rejection threshold.

    Source: https://zakalwe.fi/~shd/publications/orsila_parameterizing_simulated_annealing_2006.pdf
    """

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
        return self._search("annealing", network, task_graph, schedule, min_start_time)
