"""Bounded search in a product of finite processor domains.

Each coordinate indexes the eligible nodes for one task. The caller supplies
a feasible incumbent and a deterministic scalar evaluator. Ties retain
the incumbent, including when the entire population has the same score.
"""

from collections.abc import Callable
from random import Random
from math import exp
from typing import Literal

Method = Literal["annealing", "genetic", "swarm"]
Vector = tuple[int, ...]
Cost = Callable[[Vector], float]


def relocate(x: Vector, sizes: Vector, moving: list[int], rng: Random) -> Vector:
    """Change one mutable processor index, preserving its eligible domain.

    Args:
        x: Current assignment.
        sizes: Number of eligible processors per task.
        moving: Indices with at least two choices.
        rng: Scheduler-local random generator.

    Returns:
        A new assignment differing at one coordinate.
    """
    i = rng.choice(moving)
    return x[:i] + ((x[i] + rng.randrange(1, sizes[i])) % sizes[i],) + x[i + 1 :]


def _solve(
    method: Method,
    start: Vector,
    sizes: Vector,
    cost: Cost,
    budget: int,
    seed: int,
    eps: float,
) -> Vector:
    rng = Random(seed)
    moving = [i for i, n in enumerate(sizes) if n > 1]
    if not moving:
        return start

    def move(x: Vector) -> Vector:
        return relocate(x, sizes, moving, rng)

    initial = cost(start)
    # A user-supplied objective may legitimately be zero or negative.
    scale = abs(initial) if abs(initial) > eps else 1.0
    best = start
    minimum = initial

    def evaluate(x: Vector) -> float:
        nonlocal best, minimum
        v = cost(x)
        if v < minimum - eps:
            minimum, best = v, x
        return v

    if method == "annealing":
        # Orsila et al. (2006): random reassignment and normalized logistic acceptance.
        # The fixed evaluation budget replaces their rejection-based stopping rule.
        current, value = start, initial
        length = sum(n - 1 for n in sizes)
        last = max(1, (budget - 1) // length)
        for k in range(budget):
            trial = move(current)
            score = evaluate(trial)
            temperature = 0.04 * 0.005 ** ((k // length) / last)
            delta = score - value
            if delta <= eps or rng.random() < 1 / (
                1 + exp(min(700.0, (delta / scale) / (0.5 * temperature)))
            ):
                current, value = trial, score
        return best
    # Diversify around the seed while including globally sampled placements.
    count = min(16, budget + 1)
    pop = [(initial, start)]
    for j in range(1, count):
        if j % 4 == 0:
            z = tuple(rng.randrange(n) for n in sizes)
        else:
            z = start
            for _ in range(rng.randint(1, min(6, len(moving)))):
                z = move(z)
        pop.append((evaluate(z), z))
    left = budget - count + 1
    if method == "genetic":
        # Daoud & Kharma (2011): seeded population, elitism and rank selection.
        # With fixed task order, crossover exchanges processor genes only.
        weights = list(range(count, 0, -1))
        while left:
            pop.sort(key=lambda pair: pair[0])
            new = pop[:2]
            for _ in range(min(left, count - 2)):
                (_, a), (_, b) = rng.choices(pop, weights, k=2)
                i, j = sorted(rng.sample(range(len(start) + 1), 2))
                z = a[:i] + b[i:j] + a[j:]
                if rng.random() < 0.5:
                    z = move(z)
                new.append((evaluate(z), z))
                left -= 1
            pop = new
        return best
    # Wang & Zuo: round resource positions. No priority or VM-leasing variables.
    pos = [[float(v) for v in x] for _, x in pop]
    velocity = [[rng.uniform(-1, 1) for n in sizes] for _ in pop]
    personal = [x.copy() for x in pos]
    for k in range(left):
        idx = k % count
        x, v = pos[idx], velocity[idx]
        for j in moving:
            v[j] = (
                0.729 * v[j]
                + 1.49445 * rng.random() * (personal[idx][j] - x[j])
                + 1.49445 * rng.random() * (best[j] - x[j])
            )
            x[j] = min(float(sizes[j] - 1), max(0.0, x[j] + v[j]))
        z = tuple(round(u) for u in x)
        score = evaluate(z)
        if score < pop[idx][0] - eps:
            personal[idx] = x.copy()
            pop[idx] = (score, z)
    return best
