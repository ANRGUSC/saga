# Feasibility of periodic DAG schedules

The [age-of-information example in PR #84](https://github.com/ANRGUSC/saga/pull/84) combines single-input makespan and bottleneck time. Both are useful bounds. A recurring execution can attain each bound separately and still fail to attain the pair. A periodic evaluator would make that distinction explicit.

## A three-task counterexample

Consider the chain A, B, C with one second of computation per task and zero transfer time. A and C run on processor P1. B runs on P2. A single input finishes in three seconds. Per input, P1 needs two seconds and P2 needs one, so the bottleneck interval is two seconds.

| Repetition interval | Task start offsets A, B, C | Latency | Result |
| --- | --- | --- | --- |
| 2 seconds | 0, 1, 2 | 3 seconds | Collision on P1 |
| 2 seconds | 0, 1, 3 | 4 seconds | Feasible |
| 3 seconds | 0, 1, 2 | 3 seconds | Feasible |

To finish in three seconds, precedence forces all three tasks to run back to back. At time 2, C of the first input and A of the second both need P1 for the entire next second. There is no slack to move either while preserving both targets.

Delaying C to time 3 separates the tasks. In steady state A runs on P1 in even seconds and C in odd seconds. This schedule sustains one input every two seconds at a latency of four. Alternatively, increasing the interval to three seconds preserves the original latency.

## Consequences for freshness

With a fresh sample at every start, constant latency L and delivery interval I, mean age is L + I/2 and peak age is L + I. The impossible pair gives an optimistic mean of 4 seconds. The two feasible schedules above give means of 5 and 4.5 seconds respectively. Both have peak age 6 seconds.

The faster of the two feasible streams has the higher mean age. A schedule evaluator should therefore report both latency and interval so a caller can choose the trade-off appropriate for its objective.

---

# Checking an infinite repetition

Start with a fixed placement, a positive interval I and a start offset for each task and transfer in one input. Copy j starts each operation at its offset plus j times I. Offsets may exceed I. Assume deterministic durations, one operation at a time per resource and no dependencies between successive inputs.

## Finite feasibility test

Check the graph, eligibility and precedence constraints for one input. Treat a remote dependency as an explicit transfer, starting after its producer and finishing before its consumer. Group operations by processor or communication link, with a documented policy for traffic in opposite directions.

For each positive-duration operation, reject durations greater than I because consecutive copies overlap. Reduce its start modulo I. Split any interval crossing the period boundary into two pieces. Use half-open intervals so adjacent operations may share an endpoint. Ignore zero-duration markers for occupancy.

Sort the pieces on each resource by start time and detect overlaps. These pieces represent every phase of the infinite repetition, including collisions between copies many periods apart. Keep the original operation identifiers and period shifts to reconstruct a concrete conflict. Sorting takes O(n log n) time for n operations.

## Proposed result and tests

Report the interval, reciprocal throughput, latency from input release to the last output and any conflicting operations. Compute latency from the original offsets. Reducing them modulo I loses the input’s elapsed time.

| Test | Expected result |
| --- | --- |
| Fork–join placement (2,2,2,2) | Accept I = 3.5 and L = 3.5 with a serial execution |
| Fork–join placement (1,2,2,2) | Accept I = 3 and L = 4.5 with staggered transfers |
| Three-task chain | Detect the collision and accept both repairs on page 1 |
| Boundary cases | Check endpoint ties, wraparound and long offsets |

For the second fork–join test, run task 1 on P1 from 0 to 1. Transfer its two outputs consecutively from 1 to 1.5 and from 1.5 to 2. On P2, run tasks 2, 3 and 4 in intervals [1.5,3], [3,4] and [4,4.5]. The next input begins at 3 and reaches P2 at 4.5, exactly when the previous input finishes.

## Separate validation from search

A failed check rules out the supplied offsets. A scheduler can propose offsets by delaying conflicting operations and propagating precedence constraints. If that search fails, report that no schedule was found. A proof of infeasibility requires an exhaustive argument or an exact solver under stated assumptions.
