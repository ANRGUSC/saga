from ._mapping import _RandomizedScheduler


class SimulatedAnnealingScheduler(_RandomizedScheduler):
    """Adapt Orsila et al. (2006) using single-task moves and normalized logistic acceptance. Geometric cooling uses a fixed budget instead of a rejection threshold.

    Source: https://zakalwe.fi/~shd/publications/orsila_parameterizing_simulated_annealing_2006.pdf
    """

    method = "annealing"
