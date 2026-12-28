"""Continuous-time, nonpreemptive makespan minimization using HiGHS."""

from itertools import combinations, product
from math import inf, isclose, isfinite
from typing import Optional

import networkx as nx
import numpy as np
from pydantic import Field
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from saga import (
    EPS,
    ConstraintViolation,
    Network,
    Schedule,
    ScheduledTask,
    Scheduler,
    TaskGraph,
)


class MILPScheduler(Scheduler):
    """Minimize makespan with fixed pairwise transfer times and no link contention.

    Args:
        time_limit: Optional HiGHS time limit in seconds. A limit never silently returns a suboptimal incumbent.
    """

    time_limit: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        """Solve for the assignment and processor order of all uncommitted tasks.

        Args:
            network: Processors and pairwise link speeds.
            task_graph: A directed acyclic task graph.
            schedule: Optional fixed tasks and per-task placement constraints.
            min_start_time: Earliest start time for newly assigned tasks.

        Returns:
            A complete schedule with optimal makespan within solver tolerances.

        Raises:
            ValueError: Invalid input or infeasible constraints.
            ConstraintViolation: A task has no eligible processor.
            TimeoutError: HiGHS hit the configured limit before proving optimality.
            RuntimeError: The solver failed or the schedule could not be reconstructed.
        """
        if schedule is None:
            schedule = Schedule(task_graph, network)
        if not task_graph.tasks:
            return schedule
        if not isfinite(min_start_time) or min_start_time < 0:
            raise ValueError("min_start_time must be finite and nonnegative")
        tasks = [task.name for task in task_graph.topological_sort()]
        fixed = {
            i: schedule.get_scheduled_task(i) for i in tasks if schedule.is_scheduled(i)
        }
        duration: dict[str, dict[str, float]] = {}
        for i in tasks:
            cost = task_graph.get_task(i).cost
            if not isfinite(cost) or cost < 0:
                raise ValueError(f"Invalid cost for {i}")
            allowed = schedule.allowed_nodes(i)
            duration[i] = {
                p.name: cost / p.speed
                for p in sorted(network.nodes)
                if p.speed > 0
                and (allowed is None or p.name in allowed)
                and (i not in fixed or fixed[i].node == p.name)
            }
            if not duration[i]:
                raise ConstraintViolation(f"No eligible processor for {i}")
            if i in fixed:
                # Committed execution intervals can contain observed durations.
                duration[i][fixed[i].node] = fixed[i].end - fixed[i].start

        delays: dict[tuple[str, str, str, str], float] = {}
        # Even a fully serialized extension cannot require more than the sum
        # of the longest eligible execution and transfer times after fixed work.
        horizon = max(min_start_time, schedule.makespan)
        horizon += sum(max(duration[i].values()) for i in tasks if i not in fixed)
        for dep in task_graph.dependencies:
            i, j = dep.source, dep.target
            longest = 0.0
            for p, q in product(duration[i], duration[j]):
                speed = network.get_edge(p, q).speed
                delay = dep.size / speed if speed > 0 else inf
                if delay < 0:
                    raise ValueError("Negative transfer time")
                delays[i, j, p, q] = delay
                if isfinite(delay):
                    longest = max(longest, delay)
            horizon += longest

        # A serial schedule on one common processor gives a tighter bound.
        if not fixed:
            for p in set.intersection(*(set(d) for d in duration.values())):
                serial = sum(d[p] for d in duration.values())
                serial += sum(
                    delays[e.source, e.target, p, p] for e in task_graph.dependencies
                )
                horizon = min(horizon, min_start_time + serial)
        if not isfinite(horizon):
            raise ValueError("No finite scheduling horizon")

        # Continuous columns: makespan, start times, finish times. All others binary.
        start = {i: k + 1 for k, i in enumerate(tasks)}
        finish = {i: k + 1 + len(tasks) for k, i in enumerate(tasks)}
        continuous = 1 + 2 * len(tasks)
        x = {
            (i, p): continuous + k
            for k, (i, p) in enumerate((i, p) for i in tasks for p in duration[i])
        }
        columns = continuous + len(x)
        lower: list[float] = []
        upper: list[float] = []
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        def row(coeffs: dict[int, float], lb: float, ub: float = inf) -> None:
            rows.extend([len(lower)] * len(coeffs))
            cols.extend(coeffs)
            data.extend(coeffs.values())
            lower.append(lb)
            upper.append(ub)

        for i in tasks:
            row({x[i, p]: 1 for p in duration[i]}, 1, 1)
            times = {x[i, p]: -v for p, v in duration[i].items()}
            row({finish[i]: 1, start[i]: -1, **times}, 0, 0)
            row({0: 1, finish[i]: -1}, 0)
            if i in fixed:
                row({start[i]: 1}, fixed[i].start, fixed[i].start)
            else:
                row({start[i]: 1}, min_start_time)

        # The base precedence row also handles zero-delay links. The conditional
        # lower bound is the transfer delay only if both endpoints are selected.
        for dep in task_graph.dependencies:
            row({start[dep.target]: 1, finish[dep.source]: -1}, 0)
        for (i, j, p, q), delay in delays.items():
            if not isfinite(delay) or delay > horizon:
                row({x[i, p]: 1, x[j, q]: 1}, -inf, 1)
            elif delay > 0:
                row(
                    {start[j]: 1, finish[i]: -1, x[i, p]: -delay, x[j, q]: -delay},
                    -delay,
                )

        # One ordering bit per incomparable pair that can share a processor.
        # The horizon bounds every finish, so each inactive inequality is redundant.
        for i, j in combinations(tasks, 2):
            common = duration[i].keys() & duration[j].keys()
            if not common or nx.has_path(task_graph.graph, i, j):
                continue
            y = columns
            columns += 1
            for p in common:
                both = {x[i, p]: -horizon, x[j, p]: -horizon}
                row({start[j]: 1, finish[i]: -1, y: -horizon, **both}, -3 * horizon)
                row({start[i]: 1, finish[j]: -1, y: horizon, **both}, -2 * horizon)

        objective = np.zeros(columns)
        objective[0] = 1
        binary = np.arange(columns) >= continuous
        matrix = coo_matrix((data, (rows, cols)), shape=(len(lower), columns))
        # HiGHS presolve can incorrectly declare tight fractional bounds
        # infeasible (e.g. seed 24 in test_matches_brute_force).
        result = milp(
            objective,
            integrality=binary,
            bounds=Bounds(0, np.where(binary, 1, horizon)),
            constraints=LinearConstraint(matrix, lower, upper),
            options={
                "presolve": False,
                "mip_rel_gap": 0.0,
                "time_limit": self.time_limit,
            },
        )
        if result.status == 1:
            raise TimeoutError(result.message)
        if result.status == 2:
            raise ValueError("No feasible schedule")
        if not result.success:
            raise RuntimeError(result.message)

        # Recompute times in processor order to avoid small solver residuals
        # causing overlaps or arrivals before all inputs are available.
        values = result.x
        order = nx.lexicographical_topological_sort(
            task_graph.graph, key=lambda i: (values[start[i]], values[finish[i]])
        )
        ready = {p.name: 0.0 for p in network.nodes}
        placed: dict[str, ScheduledTask] = {}
        for i in order:
            p = max(duration[i], key=lambda node: values[x[i, node]])
            begin = max(ready[p], 0.0 if i in fixed else min_start_time)
            for dep in task_graph.in_edges(i):
                prev = placed[dep.source]
                begin = max(begin, prev.end + delays[prev.name, i, prev.node, p])
            if i in fixed:
                if begin > fixed[i].start + EPS:
                    raise RuntimeError("Cannot preserve committed start time")
                placed[i] = fixed[i]
            else:
                placed[i] = ScheduledTask(
                    name=i, node=p, start=begin, end=begin + duration[i][p]
                )
            ready[p] = placed[i].end
        if not isclose(max(ready.values()), result.fun, rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("Reconstructed makespan differs from solver objective")
        for i in tasks:
            if i not in fixed:
                schedule.add_task(placed[i])
        return schedule
