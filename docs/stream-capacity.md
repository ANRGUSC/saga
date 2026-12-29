# Multiple streams and admission control

A stream that fits on a network in isolation can overload a shared processor or link when another stream is active. A useful first extension to SAGA would identify the resource that rules out a requested rate and report how much additional traffic the existing placements could support under the load bounds.

## From one schedule to a shared resource budget

Fix one placement per stream. Let L(r,k) be the seconds of service on resource r per input of stream k, and let λ(k) be its rate in inputs per second. Each resource supplies one second of service per second. Its utilization must therefore satisfy

U(r) = Σₖ λ(k) L(r,k) ≤ 1  for every processor and shared link.

This calculation needs each resource’s load. Two streams with the same isolated throughput can have different bottlenecks and interfere very differently.

## Two streams on two processors

Stream A forks after its first task and joins after its two branches finish. B is a chain of two tasks. For each input, A uses six seconds on P1 and two on P2. B uses four seconds on P2 alone. Transfers take negligible time. The two constraints are 6λA ≤ 1 and 2λA + 4λB ≤ 1.

![Resource bounds for streams A and B](stream-capacity.svg)

At the corner (1/6, 1/6), one input of each stream arrives every six seconds. A concrete schedule for synchronized arrivals puts A’s first, second and final tasks on P1 in intervals [0,1], [1,5] and [5,6]. P2 runs B’s two tasks in [0,2] and [4,6], with A’s other branch in [2,4]. Repeating this schedule attains the corner.

The shaded region is a necessary load bound. A point inside it can still miss deadlines because of bursts, dependencies or scheduling decisions. The corner above has a separate constructive justification.

---

# A small extension to SAGA

SAGA’s [Schedule implementation](https://github.com/ANRGUSC/saga/blob/828ae1e8b10d5705881764044ba43cda03417f60/src/saga/__init__.py#L680-L731) already accumulates processor busy time and transfer time per input. It groups both directions of a physical link under one key and omits local transfers. A first implementation should preserve those conventions.

## Proposed interface for fixed placements

Create a StreamCollection from one complete schedule per stream on the same network. Snapshot each load profile at construction. Reject missing or unknown stream names, negative or nonfinite rates and incompatible networks. Zero means an inactive stream.

| Proposed operation | Result |
| --- | --- |
| utilization(rates) | Processor and link loads as fractions of capacity |
| overloaded_resources(rates) | Resources above capacity and their excess loads |
| within_capacity(rates) | Whether every load satisfies the resource bound |
| max_additional_rate(k, rates) | Extra rate for k with all other rates fixed |

For a baseline within capacity, divide each remaining fraction 1 − U(r) by the service time L(r,k) of the target stream. The smallest ratio over resources it uses is the additional rate bound. Skip resources with zero demand. Report an already overloaded baseline explicitly.

## Additional rate versus total rate

With A at 0.15 and B at 0.10 inputs per second, P1 is 90% busy and P2 is 70% busy. B uses only P2, so B can add at most 0.30 / 4 = 0.075 inputs per second. Its total bound is 0.175. A request for 0.20 would load P2 to 110%.

## Implementation and validation

Expose read-only load snapshots on Schedule in src/saga/__init__.py. Keep aggregation in src/saga/streams.py, tests in tests/test_streams.py and the worked example in scripts/examples/streams/. The existing MaxTP scheduler could supply each placement independently.

Test the single-stream reciprocal bottleneck, the two-stream corner, overload, zero rates and opposite-direction transfers sharing one link. Verify that a caller cannot change the schedule’s internal load counters through the public interface.

## Further work

[Issue #87](https://github.com/ANRGUSC/saga/issues/87) covers periodic scheduling feasibility. [Issue #89](https://github.com/ANRGUSC/saga/issues/89) covers decisions when workflows arrive over time. Joint placement, weighted rate allocation, queue stability and deadline-aware admission would require separate evaluation.
