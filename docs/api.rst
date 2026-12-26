API reference
=============

.. currentmodule:: sliced_transport

Import the package as below. Names written with a module, such as ``projections.Circular``, are
used as ``st.projections.Circular``::

    import sliced_transport as st

This page follows the order of :doc:`user_guide/workflow`: the distances, then the pieces to
build one, then the other methods and the 1D solvers.

**What can change between versions.** The names on this page are public: a change to one of them is listed in the
`changelog <https://github.com/sliced-transport/python-sliced-transport/blob/main/CHANGELOG.md>`_. The parts marked as experimental can
change in any version, and names that start with ``_`` are private. The numbers drawn from a seed can also change, so save
``theta`` to :ref:`keep the same numbers <same-numbers>`. Load a pickled object with the version of PST that saved it.

Build a distance
----------------

See :doc:`user_guide/workflow`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   Sliced
   Lifted

Ready-made distances
--------------------

Each function returns the distance between two point clouds, or to the uniform distribution on the sphere; see :ref:`the table <ready-made>`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_wasserstein
   fast_sliced_wasserstein
   energy_based_sliced_wasserstein
   spherical_sliced_wasserstein
   spherical_sliced_wasserstein_uniform
   linear_spherical_sliced_ot
   stereographic_sliced_wasserstein
   min_swgg
   expected_sliced_transport
   optimal_sliced_wasserstein
   max_sliced_wasserstein
   max_k_sliced_wasserstein
   sliced_orlicz_wasserstein
   convolution_sliced_wasserstein

Projections
-----------

The first choice; see :doc:`user_guide/projections`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   Linear
   SphereToCircle
   projections.Stereographic
   projections.Circular
   projections.Mahalanobis
   projections.Convolution
   projections.ConvLayer
   projections.conv_layers
   projections.Lorentz
   projections.Poincare
   projections.SPDLogEuclidean
   projections.SPDLogCholesky
   projections.SPDAffineInvariant
   projections.GaussianBusemann
   projections.GaussianBusemann1D
   projections.GaussianMix
   projections.GaussianSMix
   projections.HierarchicalHybrid

Reducers
--------

The second choice: how the projections are combined.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   Mean
   Max
   Min
   Softmax
   Softmin
   SmallestK

Ground costs of the lifted version
----------------------------------

Costs ``c(x, y)`` between points of the original space, for the third argument of
:class:`Lifted`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   Euclidean
   SphereGeodesic
   BuresWasserstein
   lifted.MahalanobisDistance
   lifted.LorentzDistance
   lifted.PoincareDistance
   lifted.LogEuclideanDistance
   lifted.AffineInvariantDistance
   lifted.HybridDistance

Number of projections
---------------------

See :doc:`user_guide/accuracy`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   AutoProjections
   estimate_n_projections
   ProjectionEstimate

Transport plans
---------------

See :doc:`user_guide/plans`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_plan
   lifted_sliced_ot
   sliced_barycentric
   SlicedPlan
   optimize_lifted_slice
   OptimizedLiftedSlice
   sliced_potentials

Amortized OT (experimental)
---------------------------

See :doc:`user_guide/amortized`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   AmortizedOT

Learned slicers (experimental)
------------------------------

See :doc:`user_guide/learned`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   LearnedSlicer

Sliced barycenters
------------------

See :doc:`user_guide/barycenters`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_wasserstein_barycenter

Sliced multi-marginal OT
------------------------

See :doc:`user_guide/multimarginal`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_multimarginal_wasserstein

Iterative distribution transfer (IDT)
-------------------------------------

See :doc:`user_guide/transfer`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   SliceMatchingMap

Sliced costs
------------

The functions under the distances above, with every option; see :doc:`user_guide/sliced`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_cost
   sliced_cost_details
   sliced_cost_from_projections
   SlicedResult

Samplers
--------

How the random directions, or the parameters of another projection, are drawn.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   SphereIID
   StiefelIID
   SphereOrthogonal

Quasi-Monte Carlo samplers
--------------------------

Low-discrepancy directions (Nguyen, Bariletto and Ho, ICLR 2024); see
:doc:`user_guide/qmc`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   GaussianQMC
   EqualAreaQMC
   SpiralQMC
   EnergyQMC
   FixedQMC
   StiefelQMC
   load_qmc_set
   available_qmc_sets
   generate_qmc_set
   samplers.random_rotation

Optimized directions
--------------------

Tools under Optimal SW (OSW) and Max-SW; see :doc:`user_guide/optimal`, which also describes the
nonlinear, torch-only variants of ``sliced_transport.nonlinear``.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   optimize_slices
   OptimizedSlices
   optimal.Sphere
   optimal.Orthonormal
   optimal.SpectralBall
   optimal.gaussian_frame

Sliced partial and unbalanced OT
--------------------------------

See :doc:`user_guide/unbalanced`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_partial_ot
   sliced_unbalanced_ot
   unbalanced_sliced_ot
   lifted_partial_ot
   lifted_unbalanced_ot
   PartialLineSolver
   PartialCircleSolver
   UnbalancedLineSolver

Sliced Gromov-Wasserstein (experimental)
----------------------------------------

See :doc:`user_guide/gromov`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_gromov_wasserstein
   lifted_gromov_wasserstein
   SlicedGromovResult
   solve_gromov_line

Sliced-regularized OT
---------------------

See :doc:`user_guide/regularized`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   sliced_regularized_ot
   sparse_sliced_regularized_ot
   sliced_reference_plan
   sqeuclidean_cost

Gaussian mixtures
-----------------

See :ref:`the guide <gaussian-mixtures>`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   GaussianMixture
   encode_gaussians
   gmm.sliced_mixture_wasserstein
   gmm.lifted_sliced_mixture_transport
   gmm.mixture_map
   gmm.MixtureMap
   gmm.optimize_mixture_slice
   gmm.OptimizedMixtureSlice
   gmm.bures_wasserstein_matrix

Sliced kernels and embeddings
-----------------------------

See :doc:`user_guide/kernels`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   pairwise_sliced_wasserstein
   sliced_wasserstein_kernel
   SlicedSketch
   sliced_sketch
   sketch_sliced_wasserstein
   vertical_sliced_wasserstein
   fourier_mean_embedding
   sliced_wasserstein_embedding

Streaming sliced OT
-------------------

Stream-SW, with quantile sketches, see :doc:`user_guide/streaming`:

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   SlicedStream
   stream_sliced_cost
   stream_sliced_plan
   stream_sliced_wasserstein
   KLL
   Reservoir
   StoreAll

With distribution functions, see :doc:`user_guide/streaming_cdf`:

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   CDFStream
   cdf_sliced_wasserstein

1D transport
------------

See :doc:`user_guide/line` and :doc:`user_guide/circle`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   solve_line
   solve_circle
   quantile
   TrimmedQuantile
   GridQuantile
   LinearQuantile
   KernelQuantile
   SplineQuantile
   KMeansQuantile
   semidiscrete_w2_uniform_circle
   line_potentials
   circle_potentials
   LineSolver
   CircleSolver
   LinearCircleSolver
   Solve1DResult
   Plan1D

1D costs
--------

For the ``cost`` argument of the 1D solvers and of :func:`sliced_cost`. A number ``p`` is
:class:`Power`. The last three are the functions of the Orlicz norm; see :doc:`user_guide/orlicz`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   Power
   Convex
   Orlicz
   costs.PowerN
   costs.ExpN
   costs.HuberN

Write your own piece
--------------------

Protocols of the pieces and the backend op set, for your own reducers, projections, samplers,
solvers and ground costs; see :doc:`user_guide/extending`.

.. autosummary::
   :toctree: api/generated
   :nosignatures:

   Projection
   Sampler
   Solver
   Reducer
   LiftedCost
   protocols.GapFunctional
   protocols.SliceConstraint
   protocols.QuantileEstimator
   protocols.QuantileRule
   protocols.QuantileSketch
   backends.get_backend
   check_values
   reducers.as_reducer
   costs.as_cost
   lifted.as_lifted
