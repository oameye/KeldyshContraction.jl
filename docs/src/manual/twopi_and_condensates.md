```@meta
CurrentModule = KeldyshContraction
```

# [2PI effective action and condensates](@id twopi-and-condensates-manual)

Self-consistent approximations derive self-energies, four-point kernels, and condensate
equations of motion from the closed vacuum functional ``\Gamma_2[\varphi, G]``. For the
formal derivation, see [Perturbation theory and 2PI](@ref perturbation-theory).

## 2PI effective action and functional derivatives

Build closed two-particle-irreducible vacuum skeletons with [`twopi_action`](@ref) (pass
`anomalous=true` or a custom [`PropagatorRule`](@ref) to include anomalous pairings).
Differentiate directly with [`δ`](@ref) (or [`vary`](@ref)) against propagator handles
[`Propagator`](@ref) and [`Anomalous`](@ref) (or bare field families), project onto the
physical Keldysh manifold with [`physical_project`](@ref), or call [`self_energy`](@ref)
(including Nambu-Gor'kov pair targets `(ψ, ψ)` or `(c_up, c_dn)`) and
[`bethe_salpeter`](@ref) directly.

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
NambuSelfEnergy
nambu_self_energy
NormalBlock
AnomalousBlock
AnomalousBarBlock
NormalTransposeBlock
δ
vary
VariationMode
Line
line_value
AbstractLineModel
Propagator
G
G0
Anomalous
F
AnomalousBar
Fbar
physical_project
```

## Symmetry breaking and condensates

Expand an action around a spacetime-uniform bosonic condensate ``\psi \to \varphi + \delta\psi``
using [`shift`](@ref) with a [`@cfields`](@ref) background. Isolate individual fluctuation
degrees with [`sector`](@ref) and derive the Gross–Pitaevskii equation of motion directly
with [`one_point_eom`](@ref).

```@example twopi
using KeldyshContraction: sector, shift

@cfields φ
S_shifted = shift(S, ϕ => φ)
S_cubic = sector(S_shifted, 3)
eom = one_point_eom(S_shifted, φ)
```

```@docs
shift
OnePointEOM
one_point_eom
contract_vacuum
```
