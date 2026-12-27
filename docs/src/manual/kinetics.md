```@meta
CurrentModule = KeldyshContraction
```

# [Kinetic reduction and linear response](@id kinetics-manual)

The kinetic compiler turns a perturbative action or dressed propagator into a canonical
Boltzmann-type collision kernel, linearizes it around any occupation background, and projects
the linearized operator onto moments or collective-mode matrices. For the underlying
Kadanoff–Baym derivation, see [Quantum kinetic theory](@ref kinetics-theory).

## Direct collision compilation

Call [`collision_kernel`](@ref) directly on a local [`QExpr`](@ref) action at perturbation
order `O` to compile a canonical [`CollisionKernel`](@ref) in one step. Pass
`resolved_only=true` when a dissipative sector contains genuine causal-frequency pinches or
unresolved finite-Trotter terms and you explicitly want the finite regular collision branch.

```@example kinetics
using KeldyshContraction

@qfields ϕ::Boson
@params g γ
Sg = coherent_action((g // 2) * bar(ϕ)^2 * ϕ^2)
Sγ = lindblad_action(ϕ^2, γ)

Cg2 = collision_kernel(Sg, 2)
Cγ1 = collision_kernel(Sγ, 1)
(Cg2, Cγ1)
```

```@docs
collision_kernel
CollisionKernel
dilute_limit
classical_limit
regular_branch
pinch_branch
```

## Inspecting intermediate stages

Each intermediate stage of the homogeneous zeroth-gradient kinetic pipeline remains public for
derivations and diagnostics: [`kinetic_expression`](@ref), [`off_shell_collision`](@ref),
[`spectral_dispersive`](@ref), [`reduce_frequencies`](@ref), [`reduce_occupations`](@ref),
[`quotient_momenta`](@ref), and [`resolved_only`](@ref).

```@docs
kinetic_expression
off_shell_collision
spectral_dispersive
reduce_frequencies
reduce_occupations
quotient_momenta
resolved_only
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
lin = linearize(Cγ1, 1.0)
num_proj = project(Cγ1, KeldyshContraction.NumberMoment())
K_mat = project(lin, (:n => Returns(1.0),))
KeldyshContraction.matrix(K_mat)
```

```@docs
BackgroundStyle
PointwiseBackground
MomentumBackground
background_style
background_value
evaluate
linearize
project
NumberMoment
EnergyMoment
```

## Collective-mode poles

Combine a projected collision matrix with a streaming operator and overlap matrix to solve the
secular problem for complex collective-mode poles ``\Omega = \omega - i\gamma`` via
[`collective_mode_poles`](@ref).

```@docs
CollectiveModePole
collective_mode_poles
MomentumGrid
MomentumQuadrature
compile
CompiledPlan
CompiledCollision
ext_vars
loop_vars
param_vars
emit_code
```
