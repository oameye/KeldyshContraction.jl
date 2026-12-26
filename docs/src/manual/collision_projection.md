# Moment and linear-response projection

The projection layer sits downstream of the canonical collision compiler. It does not change the
collision IR and does not assume a phase-space measure, trap model, quadrature rule, or moment
closure.

After exact occupation-space linearization and evaluation at a supplied background,

```math
\delta C = \sum_{s,a} c_{s,a}\,\delta n_a,
```

`CollisionProjectionBasis` stores two explicit bases:

- a left basis of observables or test functions ``\phi_i``;
- a right basis of perturbations ``\psi_j``.

The bases are deliberately distinct. The core does not assume a self-dual moment basis.

`CollisionPerturbationClosure` supplies the right-basis amplitudes ``\psi_j(a)`` on the exact
occupation variation channels. `CollisionProjectionFunctional` supplies the left projection of one
closed response channel. The projected collision matrix is therefore

```math
K_{ij}
=\sum_{s,a}
\mathcal P_i\!\left[s,a,c_{s,a}\psi_j(a)\right].
```

This is the finite-dimensional collision contribution required by the later collective-mode
problem. Trapped-gas closure and the streaming part of the kinetic operator remain explicit
downstream physics.

The coefficients ``c_{s,a}`` inherit the scope of `OccupationBackground`: each occupation atom
was replaced by one scalar before any phase-space integration. A functional that integrates over
the routed momenta is therefore exact only for a momentum-independent background.

For a momentum-dependent background (such as a Maxwell-Boltzmann or Bose-Einstein distribution),
use `OccupationBackground(f, V, Val(:momentum))` (aliased as `MomentumOccupationBackground`),
`MomentumPerturbationClosure`, and `MomentumProjectionFunctional`. Evaluating a linearized
collision kernel or spectral self-energy kernel with a momentum-dependent `OccupationBackground`
preserves the momentum routing and returns callable integrands (`OccupationLinearizationIntegrand`,
`OccupationPolynomialIntegrand`) over numeric `basis_momenta`. `project` (or
`projected_collision_matrix`) then supplies each sector's `ClosedCollisionResponseIntegrand` to
`MomentumProjectionFunctional`, so phase-space integration is performed after pointwise evaluation
at numeric loop momenta.

The formal moment layer of the kinetics manual is the single-row special case of this
construction. `CollisionMomentProjection` attaches one test function, `NumberMoment` or
`EnergyMoment`, to a collision object, and `moment_weight` returns its exact per-sector weight
``\phi(s)``: one for the particle number, the external quasiparticle energy for the energy
moment. A left functional that multiplies each closed response channel by
`moment_weight(projection, sector)` reproduces that moment as one row of ``K_{ij}``. The
functional form is more general: it receives the variation channel and the response as well,
and it does not require the left and right bases to coincide. The representation also does not require a
future finite-width projected operator to be frequency independent; a later backend may construct
``M(\Omega)`` using the same explicit left/right basis semantics.

```@docs
KeldyshContraction.LinearMomentum
KeldyshContraction.momentum
KeldyshContraction.evaluate_linear_momentum
KeldyshContraction.MomentumOccupationBackground
KeldyshContraction.OccupationPolynomialIntegrand
KeldyshContraction.OccupationLinearizationIntegrand
KeldyshContraction.LinearizedCollisionIntegrandKernel
KeldyshContraction.SpectralSelfEnergyIntegrandKernel
KeldyshContraction.CollisionProjectionBasis
KeldyshContraction.CollisionPerturbationClosure
KeldyshContraction.MomentumPerturbationClosure
KeldyshContraction.ClosedCollisionResponseIntegrand
KeldyshContraction.CollisionProjectionFunctional
KeldyshContraction.MomentumProjectionFunctional
KeldyshContraction.ProjectedCollisionMatrix
KeldyshContraction.matrix(::KeldyshContraction.ProjectedCollisionMatrix)
KeldyshContraction.left_projection_basis
KeldyshContraction.right_perturbation_basis
KeldyshContraction.perturbation_amplitude
KeldyshContraction.project_collision_channel
KeldyshContraction.project_collision_integrand
KeldyshContraction.projected_collision_matrix
KeldyshContraction.CollectiveModePole
KeldyshContraction.FrequencyDependentProjectedOperator
KeldyshContraction.mode_frequency
KeldyshContraction.mode_damping
KeldyshContraction.complex_pole
KeldyshContraction.pole_residual
KeldyshContraction.is_stable_mode
KeldyshContraction.collective_mode_poles
KeldyshContraction.solve_collective_mode_pole
```
