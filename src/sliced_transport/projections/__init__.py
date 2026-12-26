# SPDX-License-Identifier: MIT
"""Projections X (n, d) -> 1D coordinates (L, n) on a line or a circle.

Every projection can be used in two ways: *sliced* (``sliced_cost(...,
projection=P)``: the 1D costs of the coordinates) and *lifted*
(``lifted_sliced_ot(..., projection=P, ground_cost=c)``: the 1D plans priced
in the original space by a ground cost).
"""

from .base import Projection
from .convolution import ConvLayer, Convolution, conv_layers
from .gaussian import GaussianBusemann, GaussianBusemann1D, GaussianMix, GaussianSMix
from .generalized import Circular, HierarchicalHybrid
from .linear import Linear
from .manifold import (
    Lorentz,
    Mahalanobis,
    Poincare,
    SPDAffineInvariant,
    SPDLogCholesky,
    SPDLogEuclidean,
)
from .sphere import SphereToCircle, Stereographic

__all__ = ["Circular", "ConvLayer", "Convolution", "GaussianBusemann", "GaussianBusemann1D", "GaussianMix",
           "GaussianSMix", "HierarchicalHybrid", "Linear", "Lorentz", "Mahalanobis", "Poincare", "Projection",
           "SPDAffineInvariant", "SPDLogCholesky", "SPDLogEuclidean", "SphereToCircle", "Stereographic",
           "conv_layers"]
