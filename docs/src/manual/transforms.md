```@meta
CurrentModule = KeldyshContraction
```

# [Fourier and Wigner transforms](@id transforms-manual)

Coordinate-space diagrams are converted to momentum space with exact momentum conservation and
derivative lowering before entering the Wigner and kinetic stages. For the Wigner–Moyal
definitions, see [Quantum kinetic theory](@ref kinetics-theory).

## Fourier and Wigner transformation

[`propagator`](@ref) and [`self_energy`](@ref) on a [`QExpr`](@ref) already return momentum-space
diagrams directly (so [`fourier_transform`](@ref) is an identity on them). When working with
coordinate-space propagators, apply [`fourier_transform`](@ref) to a [`DressedPropagator`](@ref)
before extracting [`SelfEnergy`](@ref) so endpoint derivatives are lowered to momentum
polynomials before amputation.

Pass `gradient_order=Val(0)` to [`wigner_transform`](@ref) for homogeneous kinetics (used by
[`collision_kernel`](@ref)) or `gradient_order=Val(1)` for first-order gradient tracking.
Inspect routed line momenta with [`momentum`](@ref).

```@example transforms
using KeldyshContraction

@qfields ϕ::Boson
@params g
S = coherent_action((g // 2) * bar(ϕ)^2 * ϕ^2)
Σ1 = self_energy(S, 1)
fourier_transform(Σ1) === Σ1
```

```@docs
fourier_transform
wigner_transform
momentum
shift_momentum
ward_reduce
```

## First-gradient Moyal and Kadanoff–Baym jet calculus

For spatially or temporally inhomogeneous systems, encode the local value and phase-space
gradients of any two-point function in a [`WignerJet`](@ref). Jets support full first-order
arithmetic (`+`, `-`, `*`, `/`, `inv`, `real`, `imag`, `conj`), so an off-shell Dyson
propagator `GR = inv(M + (im / 2) * Γ)` computes exact gradients automatically. Combine jets
with [`poisson_bracket`](@ref), [`moyal_star`](@ref), and [`kadanoff_baym_lhs`](@ref).

```@example transforms
using KeldyshContraction: WignerJet, kadanoff_baym_lhs

M = WignerJet(1.3, [0.4, -0.2], [0.7, 0.3])
Σ_re = WignerJet(0.5, [-0.15, 0.25], [0.1, -0.35])
Γ = WignerJet(0.6, [0.12, 0.08], [-0.09, 0.14])
F0 = 2.75

GR = inv(M + (im / 2) * Γ)
lhs = kadanoff_baym_lhs(M + Σ_re, Σ_re, (-im * F0) * (-2 * imag(GR)), (-im * F0) * Γ, real(GR))
abs(lhs) < 1e-14
```

```@docs
WignerJet
poisson_bracket
moyal_star
hermitian_part
keldysh_ansatz
kadanoff_baym_lhs
```
