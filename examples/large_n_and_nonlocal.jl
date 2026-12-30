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
# In this example we combine a symbolic non-local `@kernels` potential with open
# `FundamentalSpace(N)` internal indices in a single `QExpr`, derive the one-loop
# Hartree–Fock self-energy for both bosons and spin-1/2 fermions, and inspect the exact
# ``\mathcal{O}(N^0)`` Hartree versus ``\mathcal{O}(N^{-1})`` Fock separation.

using KeldyshContraction
using KeldyshContraction: FundamentalSpace

# ## Screened finite-range interaction and SU(N) flavor space
#
# Declare a symbolic dimension `N`, internal indices `a, b` in `FundamentalSpace(N)`,
# discrete spacetime sites `x, y`, and a symmetric non-local potential `V`:

@dims N
@indices a b::FundamentalSpace(N)
@coords x y
@kernels V(symmetric=true)

# ## Bosonic SU(N) Hartree–Fock self-energy
#
# Write the bilocal bosonic density–density Lagrangian
# ``-\frac{1}{2} V(x - y)\,\bar\phi_a(x)\bar\phi_b(y)\phi_b(y)\phi_a(x)``, rotate it with
# `keldysh_action`, and compute its one-loop momentum-space self-energy in two lines:

@qfields ϕ::Boson
S_nl_b = keldysh_action(
    -(1 // 2) * V(x - y) * bar(ϕ[a](x)) * bar(ϕ[b](y)) * ϕ[b](y) * ϕ[a](x)
)
Σ_nl_b = self_energy(S_nl_b, 1)
Σ_nl_b

# Substituting `N => 2` shows the two separated channels directly: the direct Hartree
# tadpole weighted by ``N = 2`` at zero momentum transfer ``V(0)`` and the bosonic Fock
# exchange graph weighted by ``+1`` at transfer momentum ``V(k - q)``:

substitute(Σ_nl_b[Retarded], N => 2)

# ## Fermionic exchange sign for spin-1/2 electrons
#
# Repeat the exact same bilocal density–density construction for a fermionic field ``\psi``:

@qfields ψ::Fermion
S_nl_f = keldysh_action(
    -(1 // 2) * V(x - y) * bar(ψ[a](x)) * bar(ψ[b](y)) * ψ[b](y) * ψ[a](x)
)
Σ_nl_f = self_energy(S_nl_f, 1)

# Substituting `N => 2` for spin-1/2 electrons shows Grassmann permutation parity flipping
# the Fock exchange sign automatically relative to the closed Hartree loop:

substitute(Σ_nl_f[Retarded], N => 2)

# ## Large-N suppression of Fock exchange
#
# Scaling the interaction by ``1/N`` places the closed Hartree loop at ``\mathcal{O}(N^0)``
# while suppressing Fock exchange to ``\mathcal{O}(N^{-1})``:

S_nl_largeN = keldysh_action(
    -(1 / (2 * N)) * V(x - y) * bar(ψ[a](x)) * bar(ψ[b](y)) * ψ[b](y) * ψ[a](x)
)
Σ_largeN = self_energy(S_nl_largeN, 1)
Σ_largeN[Retarded]

# Inspecting the exact weights in `Σ_largeN[Retarded]` confirms that the closed Hartree loop stays
# ``\mathcal{O}(1)`` while the exchange diagram scales explicitly as ``1/N``. For the
# two-loop ``\mathcal{O}(N^{-1})`` sunset diagram that restores scattering and
# thermalization at next-to-leading order, see
# [Real ϕ⁴ sunset kinetics and O(N) thermalization](@ref phi4-thermalization-example).
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
