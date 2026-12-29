# Scheduling arriving workflows

[PR #88](https://github.com/ANRGUSC/saga/pull/88) studies independent workflows available at time zero. When workflows arrive over time, the scheduler must also decide which previous assignments it can revise. The [feature/dynamic branch](https://github.com/ANRGUSC/saga/tree/feature/dynamic/src/saga/schedulers/dynamic_task_graph) includes three approaches. A port should preserve their differences and compare them using the same placement heuristic.

## A controlled comparison

One processor executes workflow A, a chain of two tasks lasting three and five seconds. A arrives at zero. At time 1, workflow B arrives with one one-second task. A’s first task has already started. A’s second task is scheduled for time 3 but has yet to begin.

| Policy at time 1 | Order after time 3 | A finishes | B finishes |
| --- | --- | --- | --- |
| Preserve assignments | A2 then B | 8 | 9 |
| Revise pending work, B first | B then A2 | 9 | 4 |

Both finish the batch at time 9. Preserving assignments gives flow times 8 and 8, measured from each release. Giving the short job priority gives flow times 9 and 3. The mean falls from 8 to 6. Relative to isolated runtimes 8 and 1, the maximum slowdown falls from 8 to 3.

The second row illustrates a permitted decision under a short-job priority rule. Reconsidering work alone does not force this improvement. An upward-rank HEFT policy could choose A2 again.

## Three policies to preserve

Preserve all existing placements. Insert the new workflow into available gaps at or after its release. In the example, B must wait for A2.

Revise all pending work. Keep completed and running tasks fixed, then jointly schedule the remaining work and new arrivals. In this proposal, preemption refers to changing future reservations. Running tasks continue uninterrupted.

Revise only the last k workflows. Define the window to include the newest arrival. With distinct arrival times and k = 1, earlier assignments stay fixed. If the window covers the full history, all pending work is eligible for revision.

---

# Porting the existing policies

The legacy branch uses NetworkX graphs and per-processor task lists. Current SAGA exposes Network, TaskGraph and Schedule. Retain the original branch as a reference for behavior and use a common arrival trace to compare policies.

## Proposed integration

Audit the legacy entry points before porting. The HEFT variants import DWScheduler, while the branch’s scheduler.py defines ResidualScheduler. Check which historical revision and wrapper reproduce the intended experiments. Verify the behavior of each policy independently.

Keep stable workflow and task identifiers across arrivals. Reuse the name mapping and completion accounting from PR #88 where appropriate. Preserve processor eligibility. Rebuild synthetic endpoints when combining graphs so an old shared sink cannot delay a new workflow.

At each timestamp, record completions, collect simultaneous arrivals and decide which pending tasks can move. For a reproducible first experiment, process arrivals before dispatching tasks scheduled to start at that exact timestamp. Specify a stable tie order for a last-k window that cuts across a simultaneous group.

Keep committed tasks in the calendar, remove only movable reservations and use the current time as the lower bound for new placements. Respect transfers from committed predecessors. Verify that any scheduler used for this step honors partial schedules and start-time bounds.

## What to measure

| Metric | Definition |
| --- | --- |
| Flow time | Last task finish minus workflow release |
| Maximum slowdown | Worst flow time divided by the corresponding isolated runtime |
| Batch completion | Latest finish across workflows, measured from time zero |
| Schedule changes | Previously placed tasks with a changed processor or start time |
| Scheduling overhead | Wall-clock planning time per arrival event |

## Acceptance tests

Reproduce the two schedules on page 1 with controlled priorities. Test simultaneous arrivals against a static batch under matching rules. Check the two window extremes, repeated local names and arrivals during running tasks. Every task must execute exactly once with no early starts, broken precedence, forbidden placements or processor overlaps.

Compare the policies first with HEFT. Extend to other heuristics only after the shared validation checks pass. Report waiting separately from time between first execution and completion.
