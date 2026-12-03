# Parameter-Annealing Experiment

How does the simulated-annealing scheduler (`Parameter_Annealing`) compare with HEFT and CPoP?

| Name | Description | Samples per instance |
| --- | --- | --- |
| `HEFT` | Upward rank, EFT insertion | 1 |
| `CPoP` | CPoP rank, EFT insertion with critical path pinned | 1 |
| `ParameterAnnealing` | Random topological order, perturbed by simulated annealing, HEFT-style greedy node choice | 100 |

Datasets are the same as in the priority-function experiment (`in_trees`, `out_trees`, `chains`, and the four RIoTBench sets), each scaled to `target_ccr` (default 1.0). The wfcommons datasets are excluded.

`SeededAnnealing` in `common.py` reseeds the global `random` module and the module-level `random_sorter` at the start of every call, so each sample is reproducible and samples differ from one another. Seeds are derived from dataset, instance and sample index, and `run.py` is resumable at sample granularity.

`analyze.py` writes `per_instance.csv`, `summary.csv`/`summary.md`, and two bar charts: raw mean makespan per dataset, and makespan normalized to HEFT per instance. Annealing is shown as mean ± standard deviation of its samples; HEFT and CPoP as single values.

Each annealing sample runs 300 full schedules (`START_TEMP`), so 100 samples per instance is expensive. Lower `num_samples["ParameterAnnealing"]` in `common.py` for a quick pass.

```bash
uv run python prepare.py
uv run python run.py
uv run python analyze.py
```
