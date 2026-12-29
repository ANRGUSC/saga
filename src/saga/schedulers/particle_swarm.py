from ._mapping import _RandomizedScheduler


class ParticleSwarmScheduler(_RandomizedScheduler):
    """Adapt Wang and Zuo using rounded resource coordinates and fixed task order. Constriction coefficients follow Clerc and Kennedy (https://doi.org/10.1109/4235.985692).

    Source: https://doi.org/10.1109/JAS.2021.1003982
    """

    method = "swarm"
