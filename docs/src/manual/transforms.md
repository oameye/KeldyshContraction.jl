```@meta
CurrentModule = KeldyshContraction
```

# [Fourier and Wigner transforms](@id transforms-manual)

Coordinate-space diagrams are converted to momentum space with exact momentum conservation and
derivative lowering before entering the Wigner and kinetic stages. For the Wigner–Moyal
definitions, see [Quantum kinetic theory](@ref kinetics-theory).

## Fourier and Wigner transformation

Always apply [`fourier_transform`](@ref) to a [`DressedPropagator`](@ref) before extracting
[`SelfEnergy`](@ref): coordinate-space amputation discards external propagators before
endpoint derivatives are lowered to momentum polynomials, so `fourier_transform(::SelfEnergy)`
is intentionally rejected. For 2PI effective actions, call `fourier_transform(Γ2, target)`
directly.

Pass `gradient_order=Val(0)` to [`wigner_transform`](@ref) for homogeneous kinetics (used by
[`collision_kernel`](@ref)) or `gradient_order=Val(1)` to retain an
[`InhomogeneousWignerContext`](@ref). Inspect routed line momenta with [`momentum`](@ref).

```@example transforms
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :g)

G1 = DressedPropagator(L, Val(1), Val(3))
ΣF = SelfEnergy(fourier_transform(G1))
ΣW = wigner_transform(ΣF; gradient_order=Val(0))
```

```@docs
fourier_transform
wigner_transform
momentum
```

## First-gradient Moyal and Vlasov calculus

For spatially or temporally inhomogeneous systems, encode the local value and phase-space
gradients of a two-point function in a [`WignerPhaseSpaceJet`](@ref). Combine jets using
[`moyal_poisson_bracket`](@ref) and [`moyal_star_product`](@ref), or assemble the Vlasov drift
and Kadanoff–Baym left-hand side directly with [`vlasov_drift_term`](@ref) and
[`kadanoff_baym_gradient_lhs`](@ref).

```@docs
InhomogeneousWignerContext
WignerPhaseSpaceJet
moyal_poisson_bracket
moyal_star_product
vlasov_drift_term
kadanoff_baym_gradient_lhs
```
