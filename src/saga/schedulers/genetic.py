from ._mapping import _RandomizedScheduler


class GeneticScheduler(_RandomizedScheduler):
    """Adapt Daoud and Kharma (2011) using heuristic seeding, rank selection and elitism. HEFT replaces LDCP. Two-cut assignment crossover and relocation replace task-list swaps.

    Source: https://doi.org/10.1016/j.jpdc.2011.05.005
    """

    method = "genetic"
