# Change processor selection in five lines of Python

Run the Python blocks in order after installing SAGA from this checkout.
A placement score answers one question. Given the existing schedule and one
feasible placement, how expensive is that choice? Lower scores win.

## 1. Set up a fork and join

Tasks 1, 2 and 4 are pinned to A. Task 3 can stay on A or run on B.
Both devices process two work units per second. Task 3 receives one unit
of data and returns five to task 4.

```python
from saga import Network, TaskGraph
from saga.schedulers.parametric import ParametricScheduler
from saga.schedulers.parametric.components import GreedyInsert, UpwardRanking, CPoPRanking
from saga.schedulers.parametric.objectives import energy, register_objective

net = Network.create(nodes=[("A", 2), ("B", 2)], edges=[("A", "B", 1)])
dag = TaskGraph.create(
    tasks=[("1", 1), ("2", 3), ("3", 2), ("4", 1)],
    dependencies=[("1", "2", 1), ("1", "3", 1), ("2", "4", 5), ("3", "4", 5)],
)
pins = {i: {"A"} for i in ("1", "2", "4")}
```

## 2. Supply a score

Assume active power of 4 W on A and 2 W on B. The five lines below
define a compute-energy score and plug it into upward-rank scheduling.

```python
def compute_joules(schedule, candidate):
    watts = {"A": 4, "B": 2}
    return watts[candidate.node] * (candidate.end - candidate.start)
insert = GreedyInsert(score=compute_joules)
scheduler = ParametricScheduler(initial_priority=UpwardRanking(), insert_task=insert)
```

```python
result = scheduler.schedule(net, dag, node_constraints=pins)
assert result.get_scheduled_task("3").node == "B"
```

The candidate has a task name, node name, start and end. Read
`schedule.network`, `schedule.task_graph` and previously scheduled tasks
as needed. Treat both arguments as read-only. Return a finite scalar.
Negate a benefit to maximize it. Use node constraints for hard restrictions.

The score changes only the comparison between candidate processors.
For example, substitute `CPoPRanking()` for `UpwardRanking()` or use
`GreedyInsert(score=compute_joules, append_only=True)`. Existing critical-path
pinning still limits the candidates. Ties favor the first node in name order.
Sufferage takes the second-best score minus the best, so use comparable
units across tasks. A score cannot change the chosen start time on a given
processor or guarantee a globally optimal schedule.

## 3. Use one of five built-in models

Pass a name to `score` and the corresponding dictionary to `score_params`.
All rates are illustrative. Supply entries for every relevant node or task.

| Name | Example parameters | Quantity minimized |
|---|---|---|
| `energy` | `{"power": {"A": 4, "B": 2}, "per_unit": 0.25}` | Incremental computation and incoming transfers, charging both endpoints in joules |
| `device_energy` | `{"device": "A", "power": {"A": 4}, "per_unit": 0.25}` | Same calculation restricted to A, including sends to other nodes |
| `communication` | `{}` | Sum of incoming data sizes crossing nodes |
| `cost` | `{"rates": {"A": 0.02, "B": 0.05}}` | Active execution seconds times node price per second |
| `peak_memory` | `{"memory": {"1": 1, "2": 4, "3": 2, "4": 1}}` | Peak sum of concurrent task working sets across all nodes |

Energy excludes idle draw. Cost assumes continuous billing without minimum
durations. Memory counts each task during [start, end), excluding retained
edge buffers. It recomputes a sweep of interval endpoints for each candidate.

```python
params = {"power": {"A": 4, "B": 2}, "per_unit": 0.25}
greedy = GreedyInsert(score="energy", score_params=params)
def run(policy):
    scheduler = ParametricScheduler(initial_priority=UpwardRanking(), insert_task=policy)
    return scheduler.schedule(net, dag, node_constraints=pins)

assert run(greedy).get_scheduled_task("3").node == "B"
```

## 4. Account for a predictable future transfer

The incoming-only score compares 4 J locally against 2 + 0.5 = 2.5 J
remotely. The output must return to A, which adds another 2.5 J.
A custom score can anticipate this expense when the successor is pinned.

```python
@register_objective("pinned_return_v1")
def with_return(schedule, candidate):
    value = energy(schedule, candidate, **params)
    for edge in schedule.task_graph.out_edges(candidate.name):
        allowed = schedule.allowed_nodes(edge.target)
        if allowed and candidate.node not in allowed:
            value += 2 * edge.size * params["per_unit"]
    return value

policy = GreedyInsert(score="pinned_return_v1")
restored = GreedyInsert.model_validate_json(policy.model_dump_json())
assert run(restored).get_scheduled_task("3").node == "A"
```

The corrected comparison is 4 J versus 5 J. The full workflow uses 14 J
on A alone versus 15 J with offloading. To measure total energy, sum
the incoming-only energy charges over the final placements. Summing the
predictive scores would count a transfer again when its consumer is placed.

Use direct callables for in-process experiments. To save an insertion policy
as JSON, use a registered name and JSON-compatible parameters. Import
the registration module in each process before loading the policy. Names
are unique within a process. JSON stores the name and parameters only.
Version the function and any external data it reads. Reuse the original
`compare=` options by omitting `score`. Combining a score with a non-default
comparison raises a validation error.

## 5. Reuse the objective on complete schedules

A placement score ranks a proposed insertion. A metric evaluates the resulting
schedule. The two numbers can differ. For example, an extra 2 J might bring
the total to 14 J. An incoming-only score cannot anticipate an unscheduled
consumer. Use an explicit placement rule if the metric requires complete input.

```python
from saga.objectives import Objective, energy as energy_objective, throughput

joules = energy_objective(power={"A": 4, "B": 2}, per_unit=0.25)
plan = run(GreedyInsert(score=joules.score_placement))
assert joules.evaluate(plan) == 15
assert joules(run(restored)) == 14
assert throughput()(plan) == 1 / plan.throughput
waiting = Objective(lambda s: sum(t.start for _, group in s.items() for t in group))
assert waiting(run(GreedyInsert(score=waiting.score_placement))) >= 0
```

All objectives minimize finite costs. The factories in `saga.objectives`
include the five names above with the same keyword parameters, plus
`makespan()`, `throughput()` (seconds per input) and
`reliability_loss({("task", "node"): probability, ...})` (one minus the
product of independent success probabilities). Without an explicit placement
rule, Objective evaluates a copy of the schedule extended by the candidate.
`additive(charge)` sums independent per-task charges. Do not sum peak loads
or predictive charges. These Python objects are for in-process use.
