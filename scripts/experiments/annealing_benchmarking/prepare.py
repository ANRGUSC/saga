import random
from multiprocessing import Pool
from typing import Callable, List, Optional, Tuple

from common import exclude_datasets, num_processors, target_ccr

from saga import TaskGraph
from saga.schedulers.data import Dataset, ProblemInstance
from saga.schedulers.data.random import (
    gen_in_trees,
    gen_out_trees,
    gen_parallel_chains,
    gen_random_networks,
)
from saga.schedulers.data.riotbench import (
    get_etl_task_graphs,
    get_fog_networks,
    get_predict_task_graphs,
    get_stats_task_graphs,
    get_train_task_graphs,
)


def _network_weight(*_: object) -> float:
    """Node and link speeds for random networks, floored at 0.1 (the library default clips
    at 1e-9, which occasionally yields a dead link that dominates the makespan)."""
    return min(max(random.gauss(1, 1 / 3), 0.1), 2)


def _random_dataset(
    dataset_name: str,
    gen_task_graph: Callable[[], TaskGraph],
    ccr: Optional[float],
    overwrite: bool,
    num_instances: int = 100,
    min_nodes: int = 3,
    max_nodes: int = 5,
) -> Dataset:
    dataset = Dataset(name=dataset_name)
    existing_instances = set(dataset.instances) if not overwrite else set()
    for i in range(num_instances):
        instance_name = f"{dataset_name}_{i}"
        if instance_name in existing_instances:
            continue
        network = gen_random_networks(
            num=1,
            num_nodes=random.randint(min_nodes, max_nodes),
            get_node_weight=_network_weight,
            get_edge_weight=_network_weight,
        )[0]
        task_graph = gen_task_graph()
        if ccr is not None:
            network = network.scale_to_ccr(task_graph, ccr)
        dataset.save_instance(
            ProblemInstance(name=instance_name, network=network, task_graph=task_graph)
        )
    return dataset


def in_trees_dataset(ccr: Optional[float] = None, overwrite: bool = False) -> Dataset:
    return _random_dataset(
        "in_trees",
        lambda: gen_in_trees(
            num=1,
            num_levels=random.randint(2, 4),
            branching_factor=random.randint(2, 3),
        )[0],
        ccr,
        overwrite,
    )


def out_trees_dataset(ccr: Optional[float] = None, overwrite: bool = False) -> Dataset:
    return _random_dataset(
        "out_trees",
        lambda: gen_out_trees(
            num=1,
            num_levels=random.randint(2, 4),
            branching_factor=random.randint(2, 3),
        )[0],
        ccr,
        overwrite,
    )


def chains_dataset(ccr: Optional[float] = None, overwrite: bool = False) -> Dataset:
    return _random_dataset(
        "chains",
        lambda: gen_parallel_chains(
            num=1,
            num_chains=random.randint(2, 5),
            chain_length=random.randint(2, 5),
        )[0],
        ccr,
        overwrite,
    )


def riotbench_dataset(
    get_task_graphs: Callable[[int], List[TaskGraph]],
    name: str,
    num_instances: int = 100,
    overwrite: bool = False,
    ccr: Optional[float] = None,
) -> Dataset:
    """Generate a riotbench dataset (fog networks, scaled to the target CCR)."""
    dataset = Dataset(name=name)
    existing_instances = set(dataset.instances) if not overwrite else set()
    instance_names = {f"{name}_{i}" for i in range(num_instances)}
    new_instances = instance_names - existing_instances
    if not new_instances:
        return dataset
    networks = get_fog_networks(num=len(new_instances))
    task_graphs = get_task_graphs(len(new_instances))
    for i, instance_name in enumerate(sorted(new_instances)):
        network, task_graph = networks[i], task_graphs[i]
        if ccr is not None:
            network = network.scale_to_ccr(task_graph, ccr)
        dataset.save_instance(
            ProblemInstance(name=instance_name, network=network, task_graph=task_graph)
        )
    return dataset


def _prepare_dataset_task(task: Tuple[str, dict]) -> Tuple[str, int]:
    task_type, kwargs = task
    if task_type == "in_trees":
        ds = in_trees_dataset(**kwargs)
    elif task_type == "out_trees":
        ds = out_trees_dataset(**kwargs)
    elif task_type == "chains":
        ds = chains_dataset(**kwargs)
    elif task_type == "riotbench_etl":
        ds = riotbench_dataset(get_etl_task_graphs, name="etl", **kwargs)
    elif task_type == "riotbench_predict":
        ds = riotbench_dataset(get_predict_task_graphs, name="predict", **kwargs)
    elif task_type == "riotbench_stats":
        ds = riotbench_dataset(get_stats_task_graphs, name="stats", **kwargs)
    elif task_type == "riotbench_train":
        ds = riotbench_dataset(get_train_task_graphs, name="train", **kwargs)
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    print(f"Generated dataset {ds.name} with {ds.size} instances.")
    return ds.name, ds.size


def prepare_datasets(overwrite: bool = False, num_workers: int = num_processors):
    tasks: List[Tuple[str, dict]] = [
        ("in_trees", {"overwrite": overwrite, "ccr": target_ccr}),
        ("out_trees", {"overwrite": overwrite, "ccr": target_ccr}),
        ("chains", {"overwrite": overwrite, "ccr": target_ccr}),
    ]
    for riotbench_name in ["etl", "predict", "stats", "train"]:
        tasks.append(
            (f"riotbench_{riotbench_name}", {"overwrite": overwrite, "ccr": target_ccr})
        )

    tasks = [
        (name, kwargs)
        for name, kwargs in tasks
        if not any(excluded in name for excluded in exclude_datasets)
    ]

    with Pool(processes=num_workers) as pool:
        results = pool.map(_prepare_dataset_task, tasks)
    print(f"\nPrepared {len(results)} datasets.")


def main():
    prepare_datasets(overwrite=False)


if __name__ == "__main__":
    main()
