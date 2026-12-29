"""Scalar minimization objectives for complete schedules and greedy insertion."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite, prod
from saga import Schedule, ScheduledTask

Score = Callable[[Schedule, ScheduledTask], float]
Metric = Callable[[Schedule], float]


def checked(value: float) -> float:
    if not isfinite(value):
        raise ValueError("Expected a finite schedule objective")
    return float(value)


@dataclass(frozen=True)
class Objective:
    """Evaluate schedules and optionally supply a cheaper, candidate-specific score.

    Without a placement scorer the metric must accept partial schedules.
    Pass score_placement to GreedyInsert and the object itself to search.
    """

    metric: Metric
    placement: Score | None = None

    def evaluate(self, schedule: Schedule) -> float:
        return checked(self.metric(schedule))

    __call__ = evaluate

    def score_placement(self, schedule: Schedule, candidate: ScheduledTask) -> float:
        if self.placement is not None:
            return checked(self.placement(schedule, candidate))
        trial = schedule.model_copy(deep=True)
        trial.add_task(candidate)
        return self.evaluate(trial)


def makespan() -> Objective:
    """Minimize the last finish time, including tasks placed earlier."""
    return Objective(lambda s: s.makespan, lambda s, c: s.makespan_if_added(c))


def throughput() -> Objective:
    """Minimize the bottleneck period in seconds per input (reciprocal throughput)."""
    return Objective(lambda s: s.bottleneck, lambda s, c: s.bottleneck_if_added(c))


def reliability_loss(probabilities: Mapping[tuple[str, str], float]) -> Objective:
    """Minimize probability of failure under independent, single task attempts."""

    def loss(s: Schedule) -> float:
        def success(t: ScheduledTask) -> float:
            if t.name in {"__super_source__", "__super_sink__"}:
                return 1.0
            p = probabilities[t.name, t.node]
            if not 0 <= p <= 1:
                raise ValueError("Success probabilities must be in [0, 1]")
            return p

        return 1.0 - prod(
            success(s.get_scheduled_task(name))
            for name in sorted(t.name for _, tasks in s.items() for t in tasks)
        )

    return Objective(loss)


def additive(score: Score) -> Objective:
    """Sum per-task charges on a schedule. Each charge may read its predecessors."""
    return Objective(
        lambda s: sum(score(s, t) for _, tasks in s.items() for t in tasks), score
    )


def energy(power: Mapping[str, float], per_unit: float) -> Objective:
    """Total active compute and communication energy, in joules."""
    from saga.schedulers.parametric.objectives import resolve_score

    return additive(resolve_score("energy", dict(power=power, per_unit=per_unit)))


def device_energy(
    device: str, power: Mapping[str, float], per_unit: float
) -> Objective:
    """Compute and transfer energy charged to one device."""
    from saga.schedulers.parametric.objectives import resolve_score

    return additive(
        resolve_score(
            "device_energy", dict(device=device, power=power, per_unit=per_unit)
        )
    )


def communication() -> Objective:
    """Total remote edge volume."""
    from saga.schedulers.parametric.objectives import resolve_score

    return additive(resolve_score("communication", {}))


def cost(rates: Mapping[str, float]) -> Objective:
    """Total bill under per-second execution pricing."""
    from saga.schedulers.parametric.objectives import resolve_score

    return additive(resolve_score("cost", dict(rates=rates)))


def peak_memory(memory: Mapping[str, float]) -> Objective:
    """Maximum concurrent working set, including overlapping processors."""
    from saga.schedulers.parametric.objectives import (
        resolve_score,
        peak_memory as memory_score,
    )

    return Objective(
        lambda s: memory_score(s, memory=memory),
        resolve_score("peak_memory", dict(memory=memory)),
    )
