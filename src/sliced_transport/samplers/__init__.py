# SPDX-License-Identifier: MIT
"""Samplers of projection parameters theta (directions, frames, ...).

i.i.d. Monte Carlo (:class:`SphereIID`, :class:`StiefelIID`), orthogonal
Monte Carlo (:class:`SphereOrthogonal`) and quasi-Monte Carlo directions
(:mod:`sliced_transport.samplers.qmc`) with precomputed fixed sets (:func:`load_qmc_set`).
"""

from ._qmc_data import available_qmc_sets, load_qmc_set
from ._qmc_points import generate_qmc_set
from .base import ProjectionSampler, Sampler
from .qmc import (
    EnergyQMC,
    EqualAreaQMC,
    FixedQMC,
    GaussianQMC,
    SphereOrthogonal,
    SpiralQMC,
    StiefelQMC,
    random_rotation,
)
from .sphere import SphereIID, StiefelIID

__all__ = ["EnergyQMC", "EqualAreaQMC", "FixedQMC", "GaussianQMC", "ProjectionSampler", "Sampler", "SphereIID",
           "SphereOrthogonal", "SpiralQMC", "StiefelIID", "StiefelQMC", "available_qmc_sets", "generate_qmc_set",
           "load_qmc_set",
           "random_rotation"]
