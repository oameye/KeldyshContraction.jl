```@meta
CurrentModule = KeldyshContraction
```

# [2PI effective action and condensates](@id twopi-and-condensates-manual)

Self-consistent approximations derive self-energies, four-point kernels, and condensate
equations of motion from the closed vacuum functional ``\Gamma_2[\varphi, G]``. For the
formal derivation, see [Perturbation theory and 2PI](@ref perturbation-theory).

## 2PI effective action and functional derivatives

Build closed two-particle-irreducible vacuum skeletons with [`twopi_action`](@ref) (declare
anomalous lines with `pairing=[(ψ, ψ)]` in [`keldysh_action`](@ref)).
Call [`self_energy`](@ref) and [`bethe_salpeter`](@ref) on it, with a line
[`Propagator`](@ref) as target. For a pair target `(ψ, ψ)` or `(c_up, c_dn)` the self-energy is a
2×2 block matrix, `Σ[1, 1]` normal and `Σ[1, 2]` anomalous. [`vary`](@ref) gives the plain
functional derivative.

```@example twopi
using KeldyshContraction

@qfields ϕ::Boson
@params g
S = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)

Γ2 = twopi_action(S, 1:2)
Σ_2pi = self_energy(Γ2, Propagator(ϕ))
Λ_bs = bethe_salpeter(Γ2, Propagator(ϕ), Propagator(ϕ))
(length(Σ_2pi), length(Λ_bs))
```

```@docs
twopi_action
bethe_salpeter
vary
VariationMode
Propagator
```

## Symmetry breaking and condensates

Expand an action around a spacetime-uniform bosonic condensate ``\psi \to \varphi + \delta\psi``
using [`shift`](@ref) with a [`@cfields`](@ref) background. Isolate individual fluctuation
degrees with [`sector`](@ref) and derive the Gross–Pitaevskii equation of motion directly
with [`one_point_eom`](@ref).

```@example twopi
@cfields φ
S_shifted = shift(S, ϕ => φ)
S_cubic = sector(S_shifted, 3)
eom = one_point_eom(S_shifted, φ)
```

```@docs
shift
OnePointEOM
one_point_eom
```
