import logging
import pathlib
import random
import zlib
from multiprocessing import Pool
from typing import Dict, List, Optional, Set, Tuple

import filelock
import pandas as pd
from common import (
    datadir,
    exclude_datasets,
    num_processors,
    num_samples,
    resultsdir,
    saga_schedulers,
    SchedulerFactory,
)
from tqdm import tqdm

from saga.schedulers.data import Dataset

# Global variables for worker processes
_worker_resultsdir: pathlib.Path
_worker_schedulers: Dict[str, SchedulerFactory]


def _init_worker(results_dir: pathlib.Path, schedulers: Dict[str, SchedulerFactory]):
    """Initialize worker process with shared state."""
    global _worker_resultsdir, _worker_schedulers
    _worker_resultsdir = results_dir
    _worker_schedulers = schedulers


def _sample_seed(dataset_name: str, instance_name: str, sample: int) -> int:
    """Stable seed for one sample of one instance, independent of PYTHONHASHSEED."""
    return zlib.crc32(f"{dataset_name}/{instance_name}/{sample}".encode())


def _evaluate_instance(args: Tuple[str, str]) -> List[Dict]:
    """Evaluate a single instance with all schedulers.

    Each scheduler runs ``num_samples[name]`` times (once for HEFT and CPoP). The seed of
    sample k depends only on (dataset, instance, k), so ParameterAnnealing and
    HillClimbing sample k start from the same random topological order. Each sample is
    its own CSV row, and finished samples are skipped on a rerun.
    """
    dataset_name, instance_name = args
    dataset = Dataset(name=dataset_name)
    instance = dataset.get_instance(instance_name)
    savepath = _worker_resultsdir.joinpath(f"{dataset_name}.csv")
    lock_path = savepath.with_suffix(".csv.lock")

    finished: Set[Tuple[str, str, str, int]] = set()
    with filelock.FileLock(lock_path):
        if savepath.exists():
            finished_df = pd.read_csv(savepath)
            finished = set(
                zip(
                    finished_df["Dataset"],
                    finished_df["Instance"],
                    finished_df["Scheduler"],
                    finished_df["Sample"],
                )
            )

    results = []
    for scheduler_name, factory in _worker_schedulers.items():
        for sample in range(num_samples.get(scheduler_name, 1)):
            if (dataset_name, instance_name, scheduler_name, sample) in finished:
                continue
            seed = _sample_seed(dataset_name, instance_name, sample)
            scheduler = factory(seed)
            schedule = scheduler.schedule(
                network=instance.network, task_graph=instance.task_graph
            )
            result = {
                "Dataset": dataset_name,
                "Instance": instance_name,
                "Scheduler": scheduler_name,
                "Sample": sample,
                "Seed": seed,
                "Makespan": schedule.makespan,
            }
            results.append(result)

            with filelock.FileLock(lock_path):
                result_df = pd.DataFrame([result])
                if savepath.exists():
                    result_df.to_csv(savepath, mode="a", header=False, index=False)
                else:
                    result_df.to_csv(savepath, index=False)

            logging.info(
                "  %s/%s/%s/%d: %.4f",
                dataset_name,
                instance_name,
                scheduler_name,
                sample,
                schedule.makespan,
            )

    return results


def evaluate_dataset(
    resultsdir: pathlib.Path,
    dataset_name: str,
    schedulers: Optional[Dict[str, SchedulerFactory]] = None,
    overwrite: bool = False,
    num_workers: int = num_processors,
    shuffle: bool = True,
    seed: int = 42,
):
    """Evaluate a dataset using multiprocessing (resumable at sample granularity)."""
    savepath = resultsdir.joinpath(f"{dataset_name}.csv")
    savepath.parent.mkdir(exist_ok=True, parents=True)

    if overwrite and savepath.exists():
        savepath.unlink()

    schedulers = schedulers or saga_schedulers
    dataset = Dataset(name=dataset_name)
    work_items = [(dataset_name, name) for name in dataset.instances]
    logging.info("Dataset %s has %d instances.", dataset_name, len(work_items))

    if shuffle:
        random.Random(seed).shuffle(work_items)

    with Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(resultsdir, schedulers),
    ) as pool:
        list(
            tqdm(
                pool.imap_unordered(_evaluate_instance, work_items),
                total=len(work_items),
                desc=f"Evaluating {dataset_name}",
                unit="instance",
            )
        )


def main():
    datasets = [path.name for path in datadir.iterdir() if path.is_dir()]
    for dataset in datasets:
        if dataset in exclude_datasets:
            logging.info("Skipping excluded dataset %s", dataset)
            continue
        evaluate_dataset(resultsdir, dataset, overwrite=False)


if __name__ == "__main__":
    main()
