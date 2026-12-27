```@meta
CurrentModule = KeldyshContraction
```

# [2PI effective action and condensates](@id twopi-and-condensates-manual)

Self-consistent approximations derive self-energies, four-point kernels, and condensate
equations of motion from the closed vacuum functional ``\Gamma_2[\varphi, G]``. For the
formal derivation, see [Perturbation theory and 2PI](@ref perturbation-theory).

## 2PI effective action and functional derivatives

Build the closed vacuum skeletons with [`twopi_action`](@ref) (pass `anomalous=true` to
include Nambu–Gor'kov anomalous pairings ``\langle\psi\psi\rangle`` and
``\langle\bar\psi\bar\psi\rangle``). For [`QExpr`](@ref) actions this returns a
[`SymbolicTwoPIAction`](@ref) that retains edge-level internal indices and vertex tensors for
exact functional differentiation via [`self_energy`](@ref) ([`SymbolicTwoPISelfEnergy`](@ref)),
[`nambu_self_energy`](@ref) ([`SymbolicNambuSelfEnergy`](@ref)), and
[`bethe_salpeter`](@ref) ([`BetheSalpeterKernel`](@ref)).

When inspecting formal full-propagator diagrams before physical projection (where ``G_{qq}``
lines are still present), call [`differentiate`](@ref) followed by [`physical_project`](@ref)
on a [`TwoPIEffectiveAction`](@ref).

```@example twopi
using KeldyshContraction

@qfields ϕ::Boson
@params g
S = coherent_action((g // 2) * bar(ϕ)^2 * ϕ^2)

Γ2 = twopi_action(S, 2)
Σ_2pi = self_energy(Γ2, ϕ)
Σ_nambu = nambu_self_energy(Γ2, ϕ)
Λ_bs = bethe_salpeter(Γ2, ϕ, ϕ)
(KeldyshContraction.order(Σ_2pi), length(Λ_bs))
```

```@docs
twopi_action
nambu_self_energy
bethe_salpeter
TwoPIEffectiveAction
NambuSelfEnergy
BetheSalpeterKernel
SymbolicTwoPIAction
SymbolicTwoPISelfEnergy
SymbolicNambuSelfEnergy
differentiate
δ
G
G0
F
Fbar
HandleKind
PropagatorHandle
physical_project
```

## Symmetry breaking and condensates

Expand an action around a spacetime-uniform bosonic condensate ``\psi \to \varphi + \delta\psi``
using [`shift`](@ref) with a [`@cfields`](@ref) background. Extract individual fluctuation
degrees (Bogoliubov quadratic, Beliaev–Landau cubic, quartic) with [`fluctuation_sector`](@ref)
and derive the Gross–Pitaevskii equation of motion directly with [`one_point_eom`](@ref).

```@example twopi
@cfields φ
S_shifted = KeldyshContraction.shift(S, ϕ => φ)
S_cubic = KeldyshContraction.fluctuation_sector(S_shifted, 3)
eom = KeldyshContraction.one_point_eom(S_shifted, φ)
```

```@docs
shift
fluctuation_sector
one_point_eom
```
