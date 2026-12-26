```@meta
CurrentModule = KeldyshContraction
```

# [Internal symmetries and large-N](@id internal-indices-manual)

When fields carry internal flavor, color, or spin indices with diagonal propagators, contract
internal indices symbolically in the dimension ``N`` rather than declaring ``N`` separate field
families. See [Perturbation theory and 2PI](@ref perturbation-theory) for the large-``N``
power-counting convention.

## Symmetry models and index tensors

Choose an internal symmetry model matching the interaction tensor structure:

- [`ONModel`](@ref) for ``O(N)`` symmetric real or complex vector interactions.
- [`SUNModel`](@ref) for ``U(N)`` / ``SU(N)`` direct-plus-exchange interactions (including
  mixed flavored/flavorless models via the `flavored` keyword).
- [`PauliSpinModel`](@ref) for spin-``1/2`` Pauli couplings.

Standalone index algebra is also available directly via [`KroneckerDelta`](@ref),
[`LeviCivita`](@ref), and [`PauliMatrix`](@ref).

```@docs
ONModel
SUNModel
PauliSpinModel
KroneckerDelta
LeviCivita
PauliMatrix
```

## Diagram contraction and large-N filtering

Pass any [`DressedPropagator`](@ref), [`SelfEnergy`](@ref), [`TwoPIEffectiveAction`](@ref),
non-local Fourier propagator/self-energy, or standalone index expression to
[`contract_indices`](@ref). With a negative `coupling_power` on the symmetry model, extract
leading-order (LO) and next-to-leading-order (NLO) terms using [`filter_large_n`](@ref).

```@example indices
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :λ)

Σ1 = SelfEnergy(L, Val(1), Val(3))
iΣ1 = KeldyshContraction.contract_indices(Σ1, KeldyshContraction.ONModel(:N; coupling_power=-1))
lo_Σ1 = KeldyshContraction.filter_large_n(iΣ1; max_subleading=0)
```

```@docs
contract_indices
filter_large_n
```
