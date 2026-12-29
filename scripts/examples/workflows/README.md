# Scheduling several workflows on one network

Run `uv run python scripts/examples/workflows/batch.py` from the repository root.

Two workflows arrive at time zero on two identical processors. A forks
after its first task, then joins after both branches complete. Its task
durations are 1, 4, 2 and 1. B is a chain of two tasks of duration 2.
Transfers take zero time. Running each workflow alone with HEFT gives
reference times of 6 and 4.

| Insertion order | A finishes | B finishes | Batch makespan | Mean flow time | Maximum slowdown |
|---|---:|---:|---:|---:|---:|
| A first | 6 | 7 | 7 | 6.5 | 1.750 |
| B first | 7 | 4 | 7 | 5.5 | 1.167 |
| Joint HEFT | 6 | 6 | 6 | 6.0 | 1.500 |

Joint HEFT finishes the batch earliest. Giving B priority saves B two
time units at a cost of one for A. The mean flow time falls to (7 + 4)/2.
The worst slowdown also falls, from max(6/6, 6/4) to max(7/6, 4/4).
These are comparisons of three schedules. The example makes no claim of
optimal fairness.

## Using your own DAGs

Given two SAGA task graphs and a network, use the same task names in each
graph if convenient. The batch keeps the names distinct.

```python
from saga.workflows import WorkflowBatch

batch = WorkflowBatch({"A": graph_a, "B": graph_b})
joint = batch.schedule(network)
preferred = batch.schedule(network, priority=["B", "A"])
print(batch.completion_times(joint))
print(min([joint, preferred], key=batch.mean_flow_time).makespan)
task = preferred.get_scheduled_task(batch.task_name("B", "1"))
```

Priority specifies the order in which tasks are inserted. B's placements
are fixed first, then A can use idle gaps, including at time zero.
Both policies use HEFT upward ranks and earliest-finish insertion.

For eligibility restrictions pass, for example,
`node_constraints={("A", "1"): {"P1"}}` to the constructor. Both
`batch.schedule` policies enforce these restrictions. For other schedulers,
use `batch.task_graph` and pass `batch.node_constraints` explicitly through
a supported constraint interface. Passing the graph alone omits restrictions.

Flow time equals completion time because all workflows are released at zero.
For `batch.max_slowdown(schedule, baselines)`, supply one positive isolated
runtime per workflow on the same network with the same eligibility rules.
Keep the baseline policy fixed across comparisons. The shared synthetic
source and sink never count toward per-workflow completion.
