# SPDX-License-Identifier: MIT
"""sliced_transport: sliced optimal transport for numpy, torch and jax."""

from . import (
    adaptive,
    backends,
    costs,
    distances,
    gmm,
    gromov,
    kernels,
    lifted,
    optimal,
    projections,
    protocols,
    quantile_estimators,
    reducers,
    regularized,
    samplers,
    streaming,
    unbalanced,
)
from ._version import __version__ as __version__
from .adaptive import AutoProjections, ProjectionEstimate
from .amortized import AmortizedOT
from .backends import check_values
from .barycenter import sliced_wasserstein_barycenter
from .cdf import CDFStream, cdf_sliced_wasserstein
from .costs import Convex, Orlicz, Power
from .distances import (
    convolution_sliced_wasserstein,
    energy_based_sliced_wasserstein,
    expected_sliced_transport,
    linear_spherical_sliced_ot,
    min_swgg,
    sliced_orlicz_wasserstein,
    spherical_sliced_wasserstein,
    spherical_sliced_wasserstein_uniform,
    stereographic_sliced_wasserstein,
)
from .fast import fast_sliced_wasserstein
from .gmm import GaussianMixture, encode_gaussians
from .gromov import SlicedGromovResult, lifted_gromov_wasserstein, sliced_gromov_wasserstein, solve_gromov_line
from .kernels import pairwise_sliced_wasserstein, sliced_wasserstein_embedding, sliced_wasserstein_kernel
from .lifted import BuresWasserstein, Euclidean, LiftedCost, SphereGeodesic
from .maps import SliceMatchingMap
from .metric import (
    SlicedResult,
    estimate_n_projections,
    sliced_cost,
    sliced_cost_details,
    sliced_cost_from_projections,
    sliced_wasserstein,
)
from .multimarginal import sliced_multimarginal_wasserstein
from .optimal import (
    OptimizedSlices,
    max_k_sliced_wasserstein,
    max_sliced_wasserstein,
    optimal_sliced_wasserstein,
    optimize_slices,
)
from .plan import SlicedPlan, lifted_sliced_ot, sliced_barycentric, sliced_plan
from .potentials import circle_potentials, line_potentials, sliced_potentials
from .projections import Linear, Projection, SphereToCircle
from .protocols import Solver
from .quantile_estimators import (
    KLL,
    GridQuantile,
    KernelQuantile,
    KMeansQuantile,
    LinearQuantile,
    Reservoir,
    SplineQuantile,
    StoreAll,
    TrimmedQuantile,
)
from .reducers import Max, Mean, Min, Reducer, SmallestK, Softmax, Softmin
from .regularized import (
    sliced_reference_plan,
    sliced_regularized_ot,
    sparse_sliced_regularized_ot,
    sqeuclidean_cost,
)
from .samplers import (
    EnergyQMC,
    EqualAreaQMC,
    FixedQMC,
    GaussianQMC,
    Sampler,
    SphereIID,
    SphereOrthogonal,
    SpiralQMC,
    StiefelIID,
    StiefelQMC,
    available_qmc_sets,
    generate_qmc_set,
    load_qmc_set,
)
from .search import OptimizedLiftedSlice, optimize_lifted_slice
from .sketch import SlicedSketch, sketch_sliced_wasserstein, sliced_sketch
from .slicer import LearnedSlicer
from .solvers import (
    CircleSolver,
    LinearCircleSolver,
    LineSolver,
    PartialCircleSolver,
    PartialLineSolver,
    Plan1D,
    Solve1DResult,
    UnbalancedLineSolver,
    quantile,
    semidiscrete_w2_uniform_circle,
    solve_circle,
    solve_line,
)
from .streaming import SlicedStream, stream_sliced_cost, stream_sliced_plan, stream_sliced_wasserstein
from .unbalanced import (
    lifted_partial_ot,
    lifted_unbalanced_ot,
    sliced_partial_ot,
    sliced_unbalanced_ot,
    unbalanced_sliced_ot,
)
from .vertical import fourier_mean_embedding, vertical_sliced_wasserstein
from .workflow import Lifted, Sliced

__all__ = [
    "AmortizedOT",
    "OptimizedLiftedSlice",
    "SliceMatchingMap",
    "circle_potentials",
    "line_potentials",
    "optimize_lifted_slice",
    "sliced_potentials",
    "sliced_wasserstein_barycenter",
    "Lifted",
    "Sliced",
    "distances",
    "energy_based_sliced_wasserstein",
    "expected_sliced_transport",
    "min_swgg",
    "spherical_sliced_wasserstein",
    "spherical_sliced_wasserstein_uniform",
    "stereographic_sliced_wasserstein",
    "linear_spherical_sliced_ot",
    "LinearCircleSolver",
    "GridQuantile",
    "KLL",
    "KernelQuantile",
    "KMeansQuantile",
    "LinearQuantile",
    "SplineQuantile",
    "TrimmedQuantile",
    "Reservoir",
    "SlicedStream",
    "StoreAll",
    "quantile_estimators",
    "stream_sliced_cost",
    "SlicedSketch",
    "sliced_sketch",
    "sketch_sliced_wasserstein",
    "CDFStream",
    "cdf_sliced_wasserstein",
    "fast_sliced_wasserstein",
    "stream_sliced_plan",
    "stream_sliced_wasserstein",
    "streaming",
    "AutoProjections",
    "BuresWasserstein",
    "CircleSolver",
    "Convex",
    "Softmax",
    "EnergyQMC",
    "EqualAreaQMC",
    "Euclidean",
    "FixedQMC",
    "GaussianMixture",
    "GaussianQMC",
    "LearnedSlicer",
    "LiftedCost",
    "LineSolver",
    "Linear",
    "Max",
    "Mean",
    "Min",
    "OptimizedSlices",
    "Orlicz",
    "Plan1D",
    "Power",
    "Projection",
    "ProjectionEstimate",
    "Reducer",
    "Sampler",
    "SlicedPlan",
    "SlicedResult",
    "SmallestK",
    "Softmin",
    "Solve1DResult",
    "Solver",
    "SphereGeodesic",
    "SphereIID",
    "SphereOrthogonal",
    "SphereToCircle",
    "SpiralQMC",
    "StiefelIID",
    "StiefelQMC",
    "PartialCircleSolver",
    "PartialLineSolver",
    "fourier_mean_embedding",
    "vertical_sliced_wasserstein",
    "SlicedGromovResult",
    "UnbalancedLineSolver",
    "adaptive",
    "available_qmc_sets",
    "backends",
    "check_values",
    "convolution_sliced_wasserstein",
    "costs",
    "encode_gaussians",
    "estimate_n_projections",
    "generate_qmc_set",
    "gmm",
    "gromov",
    "kernels",
    "lifted",
    "lifted_gromov_wasserstein",
    "lifted_partial_ot",
    "lifted_sliced_ot",
    "lifted_unbalanced_ot",
    "load_qmc_set",
    "max_k_sliced_wasserstein",
    "max_sliced_wasserstein",
    "optimal",
    "optimal_sliced_wasserstein",
    "optimize_slices",
    "pairwise_sliced_wasserstein",
    "projections",
    "protocols",
    "quantile",
    "reducers",
    "regularized",
    "samplers",
    "semidiscrete_w2_uniform_circle",
    "sliced_barycentric",
    "sliced_cost",
    "sliced_cost_details",
    "sliced_cost_from_projections",
    "sliced_gromov_wasserstein",
    "sliced_multimarginal_wasserstein",
    "sliced_orlicz_wasserstein",
    "sliced_partial_ot",
    "sliced_plan",
    "sliced_reference_plan",
    "sliced_regularized_ot",
    "sliced_unbalanced_ot",
    "sliced_wasserstein",
    "sliced_wasserstein_embedding",
    "sliced_wasserstein_kernel",
    "solve_circle",
    "solve_gromov_line",
    "solve_line",
    "sparse_sliced_regularized_ot",
    "sqeuclidean_cost",
    "unbalanced",
    "unbalanced_sliced_ot",
]


def __getattr__(name):
    if name == "nonlinear":
        import importlib
        return importlib.import_module(".nonlinear", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
