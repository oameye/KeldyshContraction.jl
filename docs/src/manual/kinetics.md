```@meta
CurrentModule = KeldyshContraction
```

# [Kinetic reduction and linear response](@id kinetics-manual)

The kinetic compiler turns a perturbative action or self-energy into a canonical
Boltzmann-type collision kernel, linearizes it around any occupation background, projects the
linearized operator onto moments or collective-mode matrices, and compiles kernels into fast
numerical evaluators. For the underlying Kadanoff–Baym derivation, see
[Quantum kinetic theory](@ref kinetics-theory).

## Direct collision compilation and asymptotic limits

Call [`collision_kernel`](@ref) directly on a local [`QExpr`](@ref), [`Action`](@ref), or
[`DiagramExpr`](@ref) self-energy to compile a canonical [`CollisionKernel`](@ref) in one
step. Pass `pinch=RegularPinch()` when a dissipative sector contains
causal-frequency pinches and you want the finite regular collision branch. Extract low-density
or classical wave-kinetic limits with [`dilute_limit`](@ref) and [`classical_limit`](@ref).

```@example kinetics
using KeldyshContraction
using KeldyshContraction: dilute_limit, classical_limit

@qfields ϕ::Boson
@params g γ
Sg = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)
Sγ = lindblad_action(ϕ^2 => γ)

Cg2 = collision_kernel(Sg, 2)
Cγ1 = collision_kernel(Sγ, 1)
(length(Cg2), length(Cγ1), length(dilute_limit(Cg2)), length(classical_limit(Cg2)))
```

```@docs
collision_kernel
CollisionKernel
ReducedFrequencyCollision
AffineCollision
OffsetComponent
DistributionComponent
regular_branch
pinch_branch
StrictPinch
RegularPinch
AllPinch
dilute_limit
classical_limit
```

## Open background protocol, evaluation, linearization, and projection

Background occupation distributions dispatch through the open [`BackgroundStyle`](@ref) trait
([`PointwiseBackground`](@ref) vs [`MomentumBackground`](@ref), via [`background_style`](@ref)
and [`background_value`](@ref)). Plain numbers (`1.0`), `Dict` maps, plain momentum functions
(`p -> n(p)`), and user-defined distribution structs work directly in [`evaluate`](@ref) and
[`linearize`](@ref).

Project collision kernels onto built-in moments ([`NumberMoment`](@ref), [`EnergyMoment`](@ref))
or finite-dimensional Galerkin matrices using [`project`](@ref) (including the concise pair
shorthand `project(lin, (:n => Returns(1.0),))`).

```@example kinetics
using KeldyshContraction: NumberMoment, linearize, project

lin = linearize(Cγ1, 1.0)
num_proj = project(Cγ1, NumberMoment())
K_mat = project(lin, (:n => Returns(1.0),))
matrix(K_mat)
```

```@docs
BackgroundStyle
PointwiseBackground
MomentumBackground
background_style
background_value
evaluate
linearize
LinearizedCollisionKernel
BackgroundLinearizedCollisionKernel
LinearizedCollisionIntegrandKernel
project
CollisionMomentProjection
ProjectedCollisionMatrix
NumberMoment
EnergyMoment
```

## Collective-mode poles and numeric compilation

Solve the secular problem for complex collective-mode poles ``\Omega = \omega - i\gamma``
via [`collective_mode_poles`](@ref). Compile momentum-space self-energies, Boltzmann
collision kernels on a [`MomentumGrid`](@ref), or real-time contour self-energies into fast
numeric evaluators with [`compile`](@ref), or export standalone Julia source via
[`emit_code`](@ref).

```@example kinetics
using KeldyshContraction: MomentumGrid, emit_code

kgrid = MomentumGrid(collect(range(-2.0, 2.0; length=9)))
rhs! = compile(Cg2; grid=kgrid, dispersion=k -> 0.5 * k^2, params=(g=0.5,), width=0.25)
u0 = [exp(-0.5 * p[1]^2) for p in kgrid.points]
du0 = rhs!(u0)
Σ1 = self_energy(Sg, 1)
(length(du0), occursin("eval_self_energy", emit_code(Σ1)))
```

```@docs
collective_mode_poles
CollectiveModePole
MomentumGrid
radial_momentum_grid
NonlocalCollisionKernel
compile
CompiledPlan
CompiledCollision
CompiledContourSelfEnergy
CompiledNonlocalCollision
CompiledFiniteWidthCollision
emit_code
```
