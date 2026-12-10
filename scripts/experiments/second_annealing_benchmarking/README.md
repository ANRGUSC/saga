# Local-Search Experiment: Annealing vs Hill Climbing vs HEFT / CPoP

How often do the two randomized searches beat the deterministic baselines?

| Name | Description | Samples per instance |
| --- | --- | --- |
| `HEFT` | Upward rank, EFT insertion | 1 |
| `CPoP` | CPoP rank, EFT insertion with critical path pinned | 1 |
| `ParameterAnnealing` | Random topological order, perturbed by simulated annealing (300 steps) | 30 |
| `HillClimbing` | Same search space, neighbor function and decoding, 300 steps, never accepts a worse neighbor | 30 |

`hill_climbing.py` defines `Hill_Climbing(seed)`. It reuses `sort_to_tasks` and `get_perterbed_sort` from `parameter_annealing.py`, so the only difference from annealing is the acceptance rule (equal-makespan moves are accepted by both). Put it next to `parameter_annealing.py` in `saga/schedulers/`, or leave the copy in this folder: `common.py` tries the first and falls back to the second.

Seeds depend only on (dataset, instance, sample index), so sample *k* of annealing and sample *k* of hill climbing start from the same random topological order. `run.py` is resumable at sample granularity.

`analyze.py` writes `win_probability.{pdf,png}`: for each dataset, the probability that a sample's makespan is strictly below HEFT's (left panel) and CPoP's (right panel) on the same instance, for both searchers. The probability is averaged over instances, with a 95% bootstrap interval resampled over instances. A hatched segment stacked on each bar shows the share of samples that exactly tie the baseline (within a 1e-9 relative tolerance). It also writes `per_instance.csv` and `summary.csv`/`summary.md`.

```bash
uv run python prepare.py
uv run python run.py
uv run python analyze.py --min-samples 30   # once the run has finished
```