```@meta
CurrentModule = KeldyshContraction
```

# [Fourier and Wigner transforms](@id transforms-manual)

Coordinate-space diagrams are converted to momentum space with exact momentum conservation and
derivative lowering before entering the Wigner and kinetic stages. For the Wigner–Moyal
definitions, see [Quantum kinetic theory](@ref kinetics-theory).

## Fourier, Wigner, and Ward transforms

[`propagator`](@ref) and [`self_energy`](@ref) return momentum-space [`DiagramExpr`](@ref)
diagrams by default (`representation=MomentumRep`); pass `representation=CoordinateRep` when
working in position space and apply [`fourier_transform`](@ref) to route momenta and lower
endpoint derivatives. Pass `gradient_order=Val(0)` to [`wigner_transform`](@ref) for
homogeneous kinetics or `Val(1)` / `Val(2)` for gradient expansions. Check gauge-invariance
identities algebraically with [`ward_reduce`](@ref).

```@example transforms
using KeldyshContraction

@qfields ϕ::Boson
@params g
S = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)
Σ1 = self_energy(S, 1)
Σ1_w0 = wigner_transform(Σ1; gradient_order=Val(0))
length(Σ1_w0)
```

```@docs
fourier_transform
wigner_transform
CoordinateRep
MomentumRep
WignerRep
ward_reduce
```

## Moyal and Kadanoff–Baym jet calculus

For spatially or temporally inhomogeneous systems, encode the local value, phase-space
gradients, and optional second-order Hessians of any scalar or matrix two-point function in a
[`WignerJet`](@ref). Jets support exact arithmetic (`+`, `-`, `*`, `/`, `inv`, `real`, `imag`,
`conj`), non-commutative [`moyal_star`](@ref) products (with [`CanonicalSignature`](@ref) or
[`MinkowskiSignature`](@ref)), and [`kadanoff_baym_lhs`](@ref) gradient cancellation checks.

```@example transforms
using KeldyshContraction: moyal_star, kadanoff_baym_lhs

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
AbstractMetricSignature
CanonicalSignature
MinkowskiSignature
moyal_star
moyal_star_jet
kadanoff_baym_lhs
WignerGradientExpansion
wigner_gradient_expand
FDTAnsatz
fdt_ansatz
```
