"""Placement scores for GreedyInsert. Smaller finite values are preferred."""

from collections.abc import Callable, Mapping
from functools import partial
from inspect import signature
from math import isfinite
from typing import Any

from saga import Schedule, ScheduledTask

Score = Callable[[Schedule, ScheduledTask], float]
_registry: dict[str, Callable[..., float]] = {}


def register_objective(name: str) -> Callable[[Score], Score]:
    """Register a score in this process. Import the defining module before loading JSON."""

    def register(func: Score) -> Score:
        if not name.strip() or name in _registry:
            raise ValueError(f"Empty or duplicate objective name: {name!r}")
        _registry[name] = func
        return func

    return register


def resolve_score(score: str | Score, params: dict[str, Any]) -> Score:
    """Resolve names without importing or executing code from a configuration."""
    if not isinstance(score, str):
        if params:
            raise ValueError(
                "Use score_params with a registered name or bind the callable directly"
            )
        return score
    if score not in _registry:
        raise ValueError(f"Unknown objective {score!r}. Register it before use.")
    func = _registry[score]
    try:
        signature(func).bind(None, None, **params)
    except TypeError as error:
        raise ValueError(f"Invalid parameters for {score!r}: {error}") from error
    return partial(func, **params)


def evaluate(score: Score, schedule: Schedule, candidate: ScheduledTask) -> float:
    value = float(score(schedule, candidate))
    if not isfinite(value):
        raise ValueError(
            f"Expected a finite score for {candidate.name} on {candidate.node}"
        )
    return value


def _transfers(schedule: Schedule, candidate: ScheduledTask):
    for edge in schedule.task_graph.in_edges(candidate.name):
        source = schedule.get_scheduled_task(edge.source).node
        if source != candidate.node:
            yield source, edge.size


def communication(schedule: Schedule, candidate: ScheduledTask) -> float:
    """Incoming data volume crossing devices, counting each edge once."""
    return sum(size for _, size in _transfers(schedule, candidate))


def energy(
    schedule: Schedule,
    candidate: ScheduledTask,
    *,
    power: Mapping[str, float],
    per_unit: float,
) -> float:
    """Active compute joules plus incoming transfer joules at both endpoints."""
    return power[candidate.node] * (candidate.end - candidate.start) + (
        2 * per_unit * communication(schedule, candidate)
    )


def device_energy(
    schedule: Schedule,
    candidate: ScheduledTask,
    *,
    device: str,
    power: Mapping[str, float],
    per_unit: float,
) -> float:
    """Compute and incoming-edge transfer energy attributable to one device."""
    compute = (
        power[device] * (candidate.end - candidate.start)
        if candidate.node == device
        else 0.0
    )
    volume = sum(
        size
        for source, size in _transfers(schedule, candidate)
        if device in (source, candidate.node)
    )
    return compute + per_unit * volume


def cost(
    schedule: Schedule, candidate: ScheduledTask, *, rates: Mapping[str, float]
) -> float:
    """Incremental bill for continuous per-second execution pricing."""
    return rates[candidate.node] * (candidate.end - candidate.start)


def peak_memory(
    schedule: Schedule,
    candidate: ScheduledTask | None = None,
    *,
    memory: Mapping[str, float],
) -> float:
    """Peak aggregate working set across devices over half-open execution intervals."""
    events: dict[float, float] = {}

    def add(task: ScheduledTask) -> None:
        if (
            task.start == task.end
        ):  # Includes synthetic zero-cost source and sink tasks.
            return
        size = memory[task.name]
        events[task.start] = events.get(task.start, 0.0) + size
        events[task.end] = events.get(task.end, 0.0) - size

    for _, tasks in schedule.items():
        for task in tasks:
            add(task)
    if candidate is not None:
        add(candidate)
    peak = live = 0.0
    for time in sorted(events):
        live += events[time]
        peak = max(peak, live)
    return peak


_registry.update(
    energy=energy,
    device_energy=device_energy,
    communication=communication,
    cost=cost,
    peak_memory=peak_memory,
)
