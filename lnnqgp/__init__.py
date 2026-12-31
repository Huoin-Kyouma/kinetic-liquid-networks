"""Kinetic Liquid Networks (lnnqgp): learning far-from-equilibrium plasma collision dynamics across flow geometries."""

__version__ = "1.0.0"

from .flows import Flow, bjorken, gubser, synthetic
from .kinetic import Hierarchy, tau_R
from .llqcd import LLQCD
from .models import Model, build, n_params, simulate

__all__ = [
    "__version__",
    "Flow",
    "bjorken",
    "gubser",
    "synthetic",
    "Hierarchy",
    "tau_R",
    "LLQCD",
    "Model",
    "build",
    "n_params",
    "simulate",
]
