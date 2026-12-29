# Model selection and task placement

A task may have several implementations, such as a fast detector and a more accurate one. The scheduler must decide which model to run and where to run it. For a single input, a useful starting objective is to maximize application quality subject to an end-to-end deadline.

## What changes in SAGA

At revision 828ae1e, a task has one compute cost and each dependency has one data size. The usual duration is task cost divided by processor speed. Machine eligibility restricts where a task can run. Selecting a model can change all three inputs to placement.

For a fixed DAG, let m be the vector of model choices and s a feasible schedule for those choices. Maximize Q(m, s) subject to makespan(s) ≤ D. The application supplies Q. A detector’s measured accuracy may be appropriate for a single decision. For several stages, end-to-end quality can depend on interactions between choices.

## Worked example • a detector with two implementations

A fixed preprocessing task takes 1 ms on an edge device. Detection can run locally or on a server four times as fast. Sending the input to the server takes 6 ms. Assume negligible return time, idle processors and a 10 ms deadline. All numbers are illustrative.

| Detector | Quality | Local finish | Server finish | Meets deadline |
| --- | --- | --- | --- | --- |
| Lightweight | 0.78 | 5 ms | 8 ms | Either |
| Accurate | 0.94 | 11 ms | 9.5 ms | Server only |

The accurate detector takes 10 ms locally. On the server it takes 2.5 ms, so the result arrives at 1 + 6 + 2.5 = 9.5 ms. Minimizing latency selects the lightweight detector locally. Maximizing quality under the deadline selects the accurate detector on the server.

If transfer time rises to 7 ms, the accurate detector misses the deadline on both machines. The lightweight detector becomes the best feasible choice. This switch is a useful regression test for an implementation.

## Related applications

[VESPER](https://anrg.usc.edu/www/papers/VESPER_IEECO_2019.pdf) motivates the detector example. [JOVE](https://arxiv.org/abs/2610.03296) illustrates model choice across a reasoning DAG where quality must be learned. The proposed first experiment assumes known quality and one input. It leaves learning, verification and streaming capacity for separate studies.

---

# Two implementation options

Start with a small comparison using existing schedulers. A separate design decision would be needed before changing scheduling interfaces or adding a new package.

## A. Search over ordinary task graphs

For each assignment of models, construct a standard TaskGraph with the corresponding task costs and edge sizes. Intersect the selected models’ eligible machines with existing task restrictions. Skip assignments with an empty intersection and use a scheduler that honors the remaining restrictions.

Run the same placement policy on each graph. Check the returned schedule against the deadline, evaluate application quality and retain the best feasible candidate. Return both the selected models and the schedule so the result can be reproduced. Report explicitly when no candidate meets the deadline.

With three tasks and two models per task this takes eight scheduler calls. Three possible processors per task give 216 model and placement combinations even before task ordering. Exhaustive model enumeration with HEFT finds the best candidate HEFT returned. A different placement for a rejected model could still meet the deadline.

## B. Select the model during placement

A joint list scheduler would evaluate eligible processor and model pairs at each insertion. It must estimate the impact on successors, including transfers whose size depends on both endpoint models. HEFT ranks also need a rule for tasks whose implementations are undecided.

This approach would affect scheduling, validation and resource accounting. Measured runtimes for each task, model and machine could capture accelerators whose speedups differ across models. A single processor speed cannot represent every such profile.

## Suggested boundary for a future prototype

| Component | Responsibility |
| --- | --- |
| Model specification | Named alternatives, compute costs, output sizes and eligibility |
| Graph construction | Build a fresh graph and constraints without modifying the input |
| Search and scoring | Enumerate small cases, call a scheduler and compare feasible results |
| Evaluation | Check against exact placement enumeration on tiny DAGs |

First reproduce the detector example, confirm that one mode per task recovers the original schedule under fixed tie-breaking, and test infeasible deadlines. Compare against exact placement on a small fork–join graph before deciding whether native joint search justifies changes to SAGA.
