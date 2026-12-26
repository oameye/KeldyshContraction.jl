# # [Non-local Hartree–Fock and large-N expansion](@id large-n-and-nonlocal-example)
#
# Momentum-dependent interactions ``V(x - y)`` and internal ``O(N)`` or ``SU(N)`` flavor
# symmetries compose directly in `KeldyshContraction.jl`. Here we derive the one-loop
# Hartree–Fock self-energy for both bosons and fermions with ``N`` flavors, then extract
# leading-order (LO) and next-to-leading-order (NLO) diagrams of an ``O(N)`` scalar
# theory [Berges2004](@cite).

using KeldyshContraction
import KeldyshContraction as KC

# ## Bilocal density-density interaction
#
# Define a symmetric momentum-transfer kernel ``V(p) = 1 / (1 + p^2)`` representing a
# screened interaction potential:

V = KC.transfer_kernel(:V, p -> 1.0 / (1.0 + p^2))

# Build the bilocal bosonic RAK density-density vertex
# ``V(x - y)\,(\bar\phi_a(x)\phi_a(x))\,(\bar\phi_b(y)\phi_b(y))`` using `NonLocalVertex`:

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
L_nl_b = NonLocalVertex(
    V, -(1 // 2) * (bar(c) * q + bar(q) * c), bar(c) * c + bar(q) * q; parameter=:g
)

# `DressedPropagator` on a `NonLocalVertex` works directly in momentum space so Hartree
# (`V(0)`) and Fock exchange (`V(k - q)`) contributions remain distinct after amputation:

G_nl_b = DressedPropagator(L_nl_b, Val(1), Val(3))
Σ_nl_b = SelfEnergy(G_nl_b)

# ## Flavor contraction under SU(N)
#
# Attaching `SUNModel(:N)` multiplies the closed Hartree tadpole loop by ``N`` while
# keeping weight ``1`` on the Fock exchange line:

iΣ_nl_b = KC.contract_indices(Σ_nl_b, KC.SUNModel(:N))
_, contribs_b = first(KC.component(iΣ_nl_b, :retarded))

# Evaluating each routed contribution at numeric external momentum ``k = 1.0``, loop
# momentum ``q = 0.0``, and ``N = 2`` flavors confirms the exact bosonic Hartree + Fock
# weights ``N\,V(0) + V(k - q)``:

k, q_mom, N_val = 1.0, 0.0, 2.0
vals_b = [KC.evaluate(V, contrib, [k, q_mom], N_val) for contrib in contribs_b]
(
    sum_evaluated=sum(vals_b),
    expected=N_val * (1.0 / (1.0 + 0.0^2)) + 1.0 / (1.0 + (k - q_mom)^2),
)

# ## Fermionic spin-1/2 Hartree–Fock
#
# Repeating the same construction for a fermionic field in the Larkin–Ovchinnikov basis
# flips the exchange sign automatically via Grassmann permutation parity, giving
# ``N\,V(0) - V(k - q)`` (for spin-1/2 electrons, ``2\,V(0) - V(k - q)``):

@qfields ψ::Fermion
ψ1, ψ2 = ψ[One], ψ[Two]
bψ1, bψ2 = bar(ψ1), bar(ψ2)

L_nl_f = NonLocalVertex(
    V, -(1 // 2) * (bψ1 * ψ2 + bψ2 * ψ1), bψ1 * ψ1 + bψ2 * ψ2; parameter=:g
)
Σ_nl_f = SelfEnergy(DressedPropagator(L_nl_f, Val(1), Val(3)))
iΣ_nl_f = KC.contract_indices(Σ_nl_f, KC.SUNModel(:N))
_, contribs_f = first(KC.component(iΣ_nl_f, :retarded))
vals_f = [KC.evaluate(V, contrib, [k, q_mom], N_val) for contrib in contribs_f]
vals_f

# ## Large-N expansion of O(N) scalar theory
#
# For a local ``O(N)`` quartic interaction with standard ``1/N`` coupling normalization
# (`coupling_power=-1`), `filter_large_n` separates leading-order (``\mathcal{O}(N^0)``)
# Hartree contributions from next-to-leading-order (``\mathcal{O}(N^{-1})``) corrections:

elastic = -(
    (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
)
L_loc = InteractionLagrangian(elastic, :λ)

Σ1 = SelfEnergy(L_loc, Val(1), Val(3))
Σ2 = SelfEnergy(L_loc, Val(2), Val(5))

model_on = KC.ONModel(:N; coupling_power=-1)
iΣ1 = KC.contract_indices(Σ1, model_on)
iΣ2 = KC.contract_indices(Σ2, model_on)

lo_Σ1 = KC.filter_large_n(iΣ1; max_subleading=0)
nlo_Σ2 = KC.filter_large_n(iΣ2; max_subleading=1)
(
    one_loop_lo=length(KC.component(lo_Σ1, :retarded)),
    two_loop_nlo=length(KC.component(nlo_Σ2, :retarded)),
)
