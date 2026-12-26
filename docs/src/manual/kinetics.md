```@meta
CurrentModule = KeldyshContraction
```

# [Kinetic reduction and linear response](@id kinetics-manual)

The kinetic compiler turns a perturbative two-point function into a canonical Boltzmann-type
collision kernel, linearizes it around a supplied occupation background, and projects the
linearized operator onto moments or collective-mode matrices. For the underlying Kadanoff–Baym
derivation, see [Quantum kinetic theory](@ref kinetics-theory).

## Direct collision compilation

For a selected perturbative [`DressedPropagator`](@ref) sector `G`, [`collision_kernel`](@ref)
runs the full homogeneous zeroth-gradient compiler and returns a [`CollisionKernel`](@ref).

```@example kinetics
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :g)

G2 = DressedPropagator(L, Val(2), Val(5))
C = collision_kernel(G2)
```

```@docs
collision_kernel
CollisionKernel
```

## Inspecting intermediate stages

The high-level call is the exact composition of the public compiler stages below. Stepping
through them exposes the off-shell Kadanoff–Baym expression, spectral/dispersive integrand,
and frequency-reduction diagnostics. If a sector contains genuine causal-frequency pinches or
unresolved finite-Trotter terms, [`collision_kernel`](@ref) refuses to hide them; call
[`resolved_only`](@ref) explicitly when you intend to retain only the regular branch.

```@example kinetics
ΣW = wigner_transform(SelfEnergy(fourier_transform(G2)); gradient_order=Val(0))
KΣ = KeldyshContraction.kinetic_expression(ΣW)
I = KeldyshContraction.off_shell_collision(KΣ)
SD = KeldyshContraction.spectral_dispersive(I)
R = KeldyshContraction.reduce_frequencies(SD)
C_explicit = collision_kernel(KeldyshContraction.quotient_momenta(KeldyshContraction.reduce_occupations(R)))
C == C_explicit
```

```@docs
kinetic_expression
off_shell_collision
spectral_dispersive
reduce_frequencies
reduce_occupations
quotient_momenta
resolved_only
```

## Background evaluation, linearization, and projection

Linearize a [`CollisionKernel`](@ref) (or finite-width collision) with [`linearize`](@ref),
evaluate symbolic kernels, non-local vertices, flavor polynomials, or backgrounds with
[`evaluate`](@ref), and project onto moments or finite-dimensional matrices with
[`project`](@ref).

Use `OccupationBackground(f, V)` for pointwise backgrounds and
`OccupationBackground(f, V, Val(:momentum))` to preserve loop-momentum dependence for
downstream quadrature. Built-in moment descriptors [`NumberMoment`](@ref) and
[`EnergyMoment`](@ref) represent ``\dot N = \int C`` and ``\dot E = \int \varepsilon_k C``.

```@example kinetics
bg = KeldyshContraction.OccupationBackground(_ -> 1.0, Float64)
lin = KeldyshContraction.linearize(C, bg)
num_proj = KeldyshContraction.project(C, KeldyshContraction.NumberMoment())
```

```@docs
OccupationBackground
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
```
