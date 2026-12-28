from saga import EPS
from ._mapping import _MappingScheduler
from ._population import Cost, Vector


class SteepestDescentScheduler(_MappingScheduler):
    """Apply deterministic best-improvement descent over single-task reassignments.

    Unlike the tabu search of Porto and Ribeiro (1995), this restricted neighborhood preserves chronological order, uses no tabu memory and stops at a local optimum. Equal minima favor the first move in task and eligible-node order.

    Source: https://doi.org/10.1142/S012905339500004X
    """

    def _optimize(self, initial: Vector, sizes: Vector, cost: Cost) -> Vector:
        current = initial
        value = cost(initial)
        while True:
            best, minimum = current, value
            for i, size in enumerate(sizes):
                for p in range(size):
                    if p == current[i]:
                        continue
                    trial = current[:i] + (p,) + current[i + 1 :]
                    score = cost(trial)
                    if score < minimum:
                        best, minimum = trial, score
            if value - minimum <= EPS:
                return current
            current, value = best, minimum
