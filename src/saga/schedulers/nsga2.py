"""NSGA-II for processor assignment, following Deb et al. (2002), doi:10.1109/4235.996017."""

from random import Random
from pydantic import Field
from saga import ConstraintViolation, Network, Schedule, TaskGraph
from saga.pareto_search import ParetoScheduler, domains, insert, rank_and_distance
from saga.schedulers._population import Vector, relocate
from saga.pareto_search import priority_order


class NSGAII(ParetoScheduler):
    """Use tournament selection and elitist survival on processor assignments in HEFT order."""

    population: int = Field(default=32, ge=2)
    generations: int = Field(default=20, ge=0)
    seed: int = 0
    crossover: float = Field(default=0.9, ge=0, le=1)
    mutation: float = Field(default=0.2, ge=0, le=1)

    def frontier(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Schedule | None = None,
        min_start_time: float = 0.0,
        node_constraints: dict[str, set[str]] | None = None,
    ) -> list[Schedule]:
        """Search processor assignments using a fixed topological priority order.

        Args:
            network: Compute and link speeds.
            task_graph: Workflow DAG.
            schedule: Optional predecessor-closed prefix, left unchanged.
            min_start_time: Earliest time for newly assigned tasks.
            node_constraints: Eligibility sets for a new schedule.

        Returns:
            One representative per nondominated vector in the final population.

        Raises:
            ConstraintViolation: No sampled initial assignment is reachable.
        """
        rng = Random(self.seed)
        start = (
            schedule
            if schedule is not None
            else Schedule(task_graph, network, node_constraints=node_constraints)
        )
        order = [
            name
            for name in priority_order(network, task_graph)
            if not start.is_scheduled(name)
        ]
        choices = domains(network, task_graph, start.node_constraints)
        sizes = tuple(len(choices[t]) for t in order)
        moving = [i for i, n in enumerate(sizes) if n > 1]

        def decode(x: Vector) -> Schedule | None:
            trial = start.model_copy(deep=True)
            for task, gene in zip(order, x):
                if not insert(trial, task, choices[task][gene], min_start_time):
                    return None
            return trial

        # Include co-located seeds when domains agree, then random assignments.
        parents: dict[Vector, Schedule] = {}
        for k in range(4 * self.population):
            if k < min(max(sizes, default=1), max(1, self.population // 2)):
                x = tuple(k % n for n in sizes)
            else:
                x = tuple(rng.randrange(n) for n in sizes)
            if x not in parents:
                plan = decode(x)
                if plan is not None:
                    parents[x] = plan
            if len(parents) == self.population or not moving:
                break
        if not parents:
            raise ConstraintViolation(
                "No feasible seed found in bounded initialization"
            )
        if not moving:
            return self.witnesses(list(parents.values()))

        for _ in range(self.generations):
            genes = list(parents)
            ranks = rank_and_distance([self.point(parents[g]) for g in genes])

            def tournament() -> Vector:
                i, j = rng.choices(range(len(genes)), k=2)
                return genes[i if ranks[i] <= ranks[j] else j]

            # The union deduplicates identical assignments. A bounded number of
            # attempts avoids stalling when the domain is smaller than the population.
            pool = parents.copy()
            for _ in range(self.population):
                child = tournament()
                if len(child) > 1 and rng.random() < self.crossover:
                    cut = rng.randrange(1, len(child))
                    child = child[:cut] + tournament()[cut:]
                if rng.random() < self.mutation:
                    child = relocate(child, sizes, moving, rng)
                if child not in pool:
                    plan = decode(child)
                    if plan is not None:
                        pool[child] = plan
            priority = rank_and_distance([self.point(plan) for plan in pool.values()])
            survivors = sorted(zip(priority, pool), key=lambda pair: pair[0])[
                : self.population
            ]
            parents = {x: pool[x] for _, x in survivors}
        return self.witnesses(list(parents.values()))
