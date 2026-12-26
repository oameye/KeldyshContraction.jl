# Symbolic internal indices

Keldysh 1PI and 2PI diagrams often carry internal flavor, color, or spin indices (such as
`O(N)` scalar fields, `U(N)`/`SU(N)` vector fields, or spin-1/2 Pauli couplings) where
propagators are diagonal in internal space. Instead of enumerating `N` separate `FieldFamily`
objects, `KeldyshContraction` provides symbolic index primitives and diagrammatic index
contraction that evaluate exact factors in symbolic or concrete `N`.

## Index primitives and contraction

Internal indices belong to a named symmetry space (`:flavor`, `:spin`, or `:pauli`).
Products of `KroneckerDelta`, `LeviCivita`, and `PauliMatrix` factors form an `IndexTensor`
with exact `FlavorPolynomial` coefficients in the symbolic dimension `N`.

```julia
import KeldyshContraction as KC

a, b, c = KC.InternalIndex(:a), KC.InternalIndex(:b), KC.InternalIndex(:c)
KC.contract_indices(KC.KroneckerDelta(a, b) * KC.KroneckerDelta(b, c), [b])
KC.contract_indices(KC.IndexTensor(KC.KroneckerDelta(a, a)), [a])
```

```@docs
KeldyshContraction.InternalIndex
KeldyshContraction.FlavorPolynomial
KeldyshContraction.flavor_dimension
KeldyshContraction.flavor_coefficient
KeldyshContraction.leading_large_n
KeldyshContraction.evaluate_flavor
KeldyshContraction.KroneckerDelta
KeldyshContraction.LeviCivita
KeldyshContraction.PauliMatrix
KeldyshContraction.IndexTensor
KeldyshContraction.FlavorTrace
KeldyshContraction.contract_indices
```

## Pauli traces and Fierz identities

Spin-1/2 Pauli traces and Fierz completeness relations are evaluated symbolically on `:spin`
and `:pauli` index spaces:

```julia
using LinearAlgebra: tr

tr((KC.PauliMatrix(:i), KC.PauliMatrix(:j)))
tr((KC.PauliMatrix(:i), KC.PauliMatrix(:j), KC.PauliMatrix(:k)))
KC.fierz_pauli(:α, :β, :γ, :δ)
KC.sun_fierz(:i, :j, :k, :l)
```

```@docs
KeldyshContraction.pauli_trace
KeldyshContraction.fierz_pauli
KeldyshContraction.sun_fierz
```

## Diagrammatic index contraction and large-N expansion

Attach an internal symmetry model (`ONModel`, `SUNModel`, or `PauliSpinModel`) to any
`DressedPropagator`, `SelfEnergy`, or `TwoPIEffectiveAction` using
`contract_indices`. `ONModel` uses the normalized totally symmetric quartic tensor
(dividing by `3` so `N = 1` reduces to `1`), whereas `SUNModel` uses the unnormalized
`direct + sgn * exchange` convention (`N + 1` for bosons and `N - 1` for fermions at
1-loop). With `coupling_power = -1` (for the standard `1/N` coupling normalization),
`large_n_order` and `filter_large_n` extract leading-order (LO) and next-to-leading-order
(NLO) contributions directly from 1PI and 2PI diagrams.

```julia
using KeldyshContraction
import KeldyshContraction as KC

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
L = InteractionLagrangian(
    -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)),
    :λ,
)
Σ1 = SelfEnergy(DressedPropagator(L, Val(1), Val(3)))
iΣ1 = KC.contract_indices(Σ1, KC.ONModel(:N; coupling_power=-1))
lo_Σ1 = KC.filter_large_n(iΣ1; max_subleading=0)
```

```@docs
KeldyshContraction.ONModel
KeldyshContraction.SUNModel
KeldyshContraction.PauliSpinModel
KeldyshContraction.IndexedDiagramTerm
KeldyshContraction.IndexedDiagrams
KeldyshContraction.IndexedSelfEnergy
KeldyshContraction.IndexedDressedPropagator
KeldyshContraction.IndexedTwoPIEffectiveAction
KeldyshContraction.IndexedNonLocalFourierContribution
KeldyshContraction.IndexedNonLocalFourierDiagrams
KeldyshContraction.IndexedNonLocalFourierDressedPropagator
KeldyshContraction.IndexedNonLocalFourierSelfEnergy
KeldyshContraction.indexed_terms
KeldyshContraction.contract_internal_indices
KeldyshContraction.large_n_factor
KeldyshContraction.large_n_order
KeldyshContraction.filter_large_n
```

## Non-local Hartree-Fock and mixed flavored/flavorless models

`contract_internal_indices` also composes directly with 1-loop bilocal `transfer_kernel`
propagators and self-energies (`NonLocalFourierDressedPropagator` and
`NonLocalFourierSelfEnergy`). For a bilocal density-density interaction
`V(x - y) (ψ†_a(x) ψ_a(x)) (ψ†_b(y) ψ_b(y))` under `SUNModel` (or bosonic `ONModel`), the
Hartree contribution (`V(0)`) receives the closed-loop factor `N δ_{ab}` while the Fock
exchange contribution (`V(k - q)`) receives `δ_{ab}` (with the bosonic `+1` or fermionic
`-1` sign already carried by the diagrammatic contraction). Evaluating with
`evaluate_nonlocal_contribution` yields `N V(0) + V(k - q)` for bosons and
`N V(0) - V(k - q)` for fermions (for example `2 V(0) - V(k - q)` for spin-1/2 electrons).
Fermionic bilocal vertices require `SUNModel` or `PauliSpinModel(:exchange)`.

In mixed multi-species models such as Yukawa or Holstein-Frohlich couplings
`(g / √N) χ bar(ψ_a) ψ_a`, pass `flavored=[ψ]` and `coupling_power=-1//2` to `SUNModel` or
`ONModel`. Flavorless bosonic mediator lines carry no flavor index (`1`), while flavored
fermion lines carry `δ_{ab}`, giving `O(N^0)` leading-order RPA boson polarization bubbles
and `O(N^-1)` next-to-leading-order Migdal fermion self-energies.
