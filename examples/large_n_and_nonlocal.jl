# # [Non-local Hartree–Fock and large-N expansion](@id large-n-and-nonlocal-example)
#
# For a contact interaction, the direct (Hartree) and exchange (Fock) self-energies share
# the same constant coupling and merge into a single numerical factor. Once the interaction
# has a finite range ``V(x - y)``, the two channels separate sharply: the Hartree diagram
# evaluates the potential at zero momentum transfer ``V(0)``, whereas the Fock exchange
# diagram probes ``V(k - q)``. Moreover, bosons and fermions carry opposite exchange signs,
# and only the closed Hartree loop picks up a factor of the flavor number ``N``
# [Berges2004, Kamenev2011](@cite).
#
# In this example we construct a screened finite-range potential ``V(p) = 1 / (1 + p^2)``,
# derive the one-loop ``SU(N)`` Hartree–Fock self-energy for both bosons and spin-1/2
# fermions, and connect the result to the large-``N`` suppression of exchange in an
# ``O(N)`` theory.

using KeldyshContraction
import KeldyshContraction as KC

# ## Screened finite-range interaction
#
# Represent the momentum-transfer potential ``V(p) = 1 / (1 + p^2)`` symbolically with
# `transfer_kernel`:

V = KC.transfer_kernel(:V, p -> 1.0 / (1.0 + p^2))

# Build the bilocal bosonic density–density vertex
# ``V(x - y)\,(\bar\phi_a(x)\phi_a(x))\,(\bar\phi_b(y)\phi_b(y))`` in the RAK basis with
# `NonLocalVertex`:

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
L_nl_b = NonLocalVertex(
    V, -(1 // 2) * (bar(c) * q + bar(q) * c), bar(c) * c + bar(q) * q; parameter=:g
)

# Because `DressedPropagator` on a `NonLocalVertex` works directly in momentum space, the
# direct momentum transfer ``0`` (Hartree) and exchange momentum transfer ``k - q`` (Fock)
# remain distinct after amputating the external legs into `Σ_nl_b`:

G_nl_b = DressedPropagator(L_nl_b, Val(1), Val(3))
Σ_nl_b = SelfEnergy(G_nl_b);

# ## Bosonic SU(N) Hartree–Fock weights
#
# Now assign ``N`` internal flavors using `SUNModel(:N)`. Contracting internal indices
# multiplies the closed Hartree tadpole loop by ``N`` while leaving weight ``1`` on the
# open Fock exchange line:

iΣ_nl_b = KC.contract_indices(Σ_nl_b, KC.SUNModel(:N))
_, contribs_b = first(KC.component(iΣ_nl_b, :retarded))

# Evaluate each routed contribution numerically at external momentum ``k = 1.0``, loop
# momentum ``q = 0.0``, and ``N = 2`` flavors. Here ``V(0) = 1`` and ``V(1) = 1/2``, so
# the bosonic Hartree + Fock combination gives ``2\,V(0) + V(1) = 2.5``:

k, q_mom, N_val = 1.0, 0.0, 2.0
vals_b = [KC.evaluate(V, contrib, [k, q_mom], N_val) for contrib in contribs_b]
(
    contributions=vals_b,
    total=sum(vals_b),
    expected=N_val * (1.0 / (1.0 + 0.0^2)) + 1.0 / (1.0 + (k - q_mom)^2),
)

# ## Fermionic exchange sign for spin-1/2 electrons
#
# Repeat the exact same bilocal density–density construction for a fermionic field ``\psi``
# in the Larkin–Ovchinnikov basis:

@qfields ψ::Fermion
ψ1, ψ2 = ψ[One], ψ[Two]
bψ1, bψ2 = bar(ψ1), bar(ψ2)

L_nl_f = NonLocalVertex(
    V, -(1 // 2) * (bψ1 * ψ2 + bψ2 * ψ1), bψ1 * ψ1 + bψ2 * ψ2; parameter=:g
)
Σ_nl_f = SelfEnergy(DressedPropagator(L_nl_f, Val(1), Val(3)))
iΣ_nl_f = KC.contract_indices(Σ_nl_f, KC.SUNModel(:N))
_, contribs_f = first(KC.component(iΣ_nl_f, :retarded))

# Evaluating at the same kinematics ``(k = 1.0, q = 0.0)`` for spin-1/2 electrons
# (``N = 2``), Grassmann permutation parity flips the Fock exchange sign automatically,
# giving ``2\,V(0) - V(1) = 1.5``:

vals_f = [KC.evaluate(V, contrib, [k, q_mom], N_val) for contrib in contribs_f]
(
    contributions=vals_f,
    total=sum(vals_f),
    expected=N_val * (1.0 / (1.0 + 0.0^2)) - 1.0 / (1.0 + (k - q_mom)^2),
)

# ## Large-N suppression of Fock exchange
#
# That factor-of-``N`` contrast between Hartree and Fock explains why exchange drops out in
# the large-``N`` limit. Taking the local interaction limit with standard ``\lambda / N``
# coupling scaling (`ONModel(:N; coupling_power = -1)`), the one-loop self-energy keeps the
# closed Hartree loop at ``\mathcal{O}(N^0)`` while suppressing the Fock exchange to
# ``\mathcal{O}(N^{-1})``:

elastic = -(
    (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
)
L_loc = InteractionLagrangian(elastic, :λ)

model_on = KC.ONModel(:N; coupling_power=-1)
iΣ1 = KC.contract_indices(SelfEnergy(L_loc, Val(1), Val(3)), model_on)
KC.component(iΣ1, :retarded)

# Calling `filter_large_n` with `max_subleading = 0` strips the ``\mathcal{O}(N^{-1})``
# exchange piece and isolates the exact leading-order ``\mathcal{O}(N^0)`` Hartree tadpole:

lo_Σ1 = KC.filter_large_n(iΣ1; max_subleading=0)
KC.component(lo_Σ1, :retarded)

# For the two-loop ``\mathcal{O}(N^{-1})`` sunset diagram that restores scattering and
# thermalization at next-to-leading order, see
# [Real ϕ⁴ sunset kinetics and O(N) thermalization](@ref phi4-thermalization-example).
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
