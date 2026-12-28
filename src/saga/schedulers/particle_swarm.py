from saga import Network, Schedule, TaskGraph
from ._mapping import _MappingScheduler


class ParticleSwarmScheduler(_MappingScheduler):
    """Adapt Wang and Zuo using rounded resource coordinates and fixed task order. Constriction coefficients follow Clerc and Kennedy (https://doi.org/10.1109/4235.985692).

    Source: https://doi.org/10.1109/JAS.2021.1003982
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
        return self._search("swarm", network, task_graph, schedule, min_start_time)
