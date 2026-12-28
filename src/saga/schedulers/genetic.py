from saga import Network, Schedule, TaskGraph
from ._mapping import _MappingScheduler


class GeneticScheduler(_MappingScheduler):
    """Adapt Daoud and Kharma (2011) using heuristic seeding, rank selection and elitism. HEFT replaces LDCP. Two-cut assignment crossover and relocation replace task-list swaps.

    Source: https://doi.org/10.1016/j.jpdc.2011.05.005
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
        return self._search("genetic", network, task_graph, schedule, min_start_time)
