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
# In this example we combine a symbolic non-local `Kernel` with open `SU(N)` internal
# indices in a single `QExpr`, evaluate the one-loop Hartree–Fock self-energy for both
# bosons and spin-1/2 fermions at a screened potential ``V(p) = 1 / (1 + p^2)``, and connect
# the result to the large-``N`` suppression of exchange.

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Kernel

# ## Screened finite-range interaction and SU(N) flavor space
#
# Declare a symbolic dimension `N`, internal indices `(a, b) in N`, discrete spacetime
# sites `x, y`, and a symmetric non-local potential `V = Kernel(:V; symmetric=true)`:

@dims N
@indices (a, b) in N
@coords x y
V = Kernel(:V; symmetric=true)
v_screened(p) = 1.0 / (1.0 + p^2)

# ## Bosonic SU(N) Hartree–Fock self-energy
#
# Write the bilocal bosonic density–density Hamiltonian
# ``\frac{1}{2} V(x - y)\,\bar\phi_a(x)\bar\phi_b(y)\phi_b(y)\phi_a(x)``, rotate it with
# `coherent_action`, and compute its one-loop momentum-space self-energy in two lines:

@qfields ϕ::Boson
S_nl_b = coherent_action(
    (1 // 2) * V(x - y) * bar(ϕ[a](x)) * bar(ϕ[b](y)) * ϕ[b](y) * ϕ[a](x)
)
Σ_nl_b = self_energy(S_nl_b, 1)
Σ_nl_b

# Evaluate the retarded component numerically at external momentum ``k = 1.5``, loop
# momentum ``q = 0.5`` (so ``k - q = 1.0``), and ``N = 2`` flavors. Here ``V(0) = 1`` and
# ``V(1) = 1/2``, so the bosonic Hartree + Fock combination gives
# ``\frac{i}{2}(2\,V(0) + V(1)) = 1.25i``:

k, q_mom = 1.5, 0.5
val_b = evaluate(Σ_nl_b, (k, q_mom), N => 2; kernels=(V=v_screened,))
(evaluated=val_b, expected=(im / 2) * (2 * v_screened(0.0) + v_screened(k - q_mom)))

# ## Fermionic exchange sign for spin-1/2 electrons
#
# Repeat the exact same bilocal density–density construction for a fermionic field ``\psi``:

@qfields ψ::Fermion
S_nl_f = coherent_action(
    (1 // 2) * V(x - y) * bar(ψ[a](x)) * bar(ψ[b](y)) * ψ[b](y) * ψ[a](x)
)
Σ_nl_f = self_energy(S_nl_f, 1)

# Evaluating at the same kinematics for spin-1/2 electrons (``N = 2``), Grassmann
# permutation parity flips the Fock exchange sign automatically, giving
# ``-\frac{i}{2}(2\,V(0) - V(1)) = -0.75i``:

val_f = evaluate(Σ_nl_f, (k, q_mom), N => 2; kernels=(V=v_screened,))
(evaluated=val_f, expected=(-im / 2) * (2 * v_screened(0.0) - v_screened(k - q_mom)))

# ## Large-N suppression of Fock exchange
#
# That factor-of-``N`` contrast between Hartree and Fock explains why exchange drops out in
# the large-``N`` limit. Scaling the interaction by ``1/N`` puts the closed Hartree loop at
# ``\mathcal{O}(N^0)`` while suppressing Fock exchange to ``\mathcal{O}(N^{-1})``:

S_nl_largeN = coherent_action(
    (1 / (2 * N)) * V(x - y) * bar(ψ[a](x)) * bar(ψ[b](y)) * ψ[b](y) * ψ[a](x)
)
Σ_largeN = self_energy(S_nl_largeN, 1)
Σ_lo = filter_large_n(Σ_largeN; dim=N, max_subleading=0)

# Evaluating `Σ_lo` confirms that only the ``\mathcal{O}(N^0)`` Hartree contribution
# ``-\frac{i}{2} V(0) = -0.5i`` survives:

(
    leading_order=KC.large_n_order(Σ_largeN; dim=N),
    hartree_only=evaluate(Σ_lo, (k, q_mom), N => 2; kernels=(V=v_screened,)),
)

# For the two-loop ``\mathcal{O}(N^{-1})`` sunset diagram that restores scattering and
# thermalization at next-to-leading order, see
# [Real ϕ⁴ sunset kinetics and O(N) thermalization](@ref phi4-thermalization-example).
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
