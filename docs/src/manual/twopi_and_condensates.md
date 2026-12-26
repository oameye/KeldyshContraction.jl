```@meta
CurrentModule = KeldyshContraction
```

# [2PI effective action and condensates](@id twopi-and-condensates-manual)

Self-consistent approximations derive self-energies, four-point kernels, and condensate
equations of motion from the closed vacuum functional ``\Gamma_2[\varphi, G]``. For the
formal derivation, see [Perturbation theory and 2PI](@ref perturbation-theory).

## 2PI effective action and functional derivatives

Build the closed vacuum skeletons with [`TwoPIEffectiveAction`](@ref) (pass `anomalous=true` to
include Nambu–Gor'kov anomalous pairings ``\langle\psi\psi\rangle`` and
``\langle\bar\psi\bar\psi\rangle``).

For everyday work, [`SelfEnergy`](@ref), [`NambuSelfEnergy`](@ref), and
[`BetheSalpeterKernel`](@ref) differentiate ``\Gamma_2`` and project onto the physical Keldysh
manifold in one step. When inspecting formal full-propagator diagrams before physical
projection (where ``G_{qq}`` lines are still present), call [`differentiate`](@ref) followed by
[`physical_project`](@ref).

```@example twopi
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :g)

Γ2 = TwoPIEffectiveAction(L, Val(1), Val(2))
Σ_2pi = SelfEnergy(Γ2)
Λ_bs = BetheSalpeterKernel(Γ2)
(KeldyshContraction.order(Σ_2pi), KeldyshContraction.order(Λ_bs))
```

```@docs
TwoPIEffectiveAction
NambuSelfEnergy
BetheSalpeterKernel
differentiate
physical_project
```

## Symmetry breaking and condensates

To expand around a spacetime-uniform bosonic condensate ``\psi \to \varphi + \delta\psi``,
call [`shift_field`](@ref) with `quantum=true` so the quantum background component
``\varphi_q`` remains available for variation. Extract the pure background part with
[`classical_lagrangian`](@ref) and individual fluctuation degrees (Bogoliubov ``L_2``,
Beliaev–Landau ``L_3``, quartic ``L_4``) with [`fluctuation_sector`](@ref). Call
[`one_point_eom`](@ref) on either the shifted Lagrangian or a [`TwoPIEffectiveAction`](@ref) to
differentiate with respect to a quantum [`BackgroundField`](@ref) and evaluate at
``\varphi_q = 0``, or impose ``\varphi_q = 0`` directly with
[`set_quantum_background_zero`](@ref).

```@example twopi
L_shifted = KeldyshContraction.shift_field(L, ϕ => :φ)
L3 = KeldyshContraction.fluctuation_sector(L_shifted, 3; physical_background=true)
φq_bar = bar(KeldyshContraction.BackgroundField(:φ, Quantum))
eom = KeldyshContraction.one_point_eom(L_shifted, φq_bar)
```

```@docs
BackgroundField
shift_field
classical_lagrangian
fluctuation_sector
set_quantum_background_zero
one_point_eom
```
