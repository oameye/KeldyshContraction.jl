# # [Real ϕ⁴ sunset kinetics and O(N) thermalization](@id phi4-thermalization-example)
#
# Real scalar ``\phi^4`` theory and its ``O(N)`` vector generalization are the classic
# testing ground for nonequilibrium 2PI quantum field theory and thermalization
# [Berges2004, Kamenev2011](@cite). A central result of the large-``N`` expansion is that
# leading order (``\mathcal{O}(N^0)``) retains only the local Hartree tadpole, which shifts
# the effective mass without scattering particles and therefore cannot thermalize an
# out-of-equilibrium state. Genuine scattering and relaxation enter only at next-to-leading
# order (``\mathcal{O}(N^{-1})``) through the two-loop sunset diagram.
#
# In this example we construct the self-conjugate real scalar action on the
# Schwinger–Keldysh contour, compile the two-loop sunset collision kernel, and promote the
# scalar directly to an ``O(N)`` vector field with symbolic dimension ``N`` to reproduce the
# exact large-``N`` separation between collisionless LO dynamics and thermalizing NLO
# dynamics.

using KeldyshContraction
import KeldyshContraction as KC

# ## Self-conjugate real ϕ⁴ Keldysh action
#
# Unlike a complex Schrödinger field, a real scalar obeys ``\bar\phi = \phi``, so every
# Wick pairing between two ``\phi`` fields is allowed. Declare a self-conjugate bosonic
# field directly with `@qfields ϕ::Boson(real=true)` and let `coherent_action` perform the
# symmetric RAK rotation ``\phi_\pm = (\phi_c \pm \phi_q)/\sqrt{2}``:

@qfields ϕ::Boson(real=true)
@params λ

S_phi4 = coherent_action((λ // 24) * ϕ^4)
(self_conjugate=KC.is_self_conjugate(ϕ), terms=length(S_phi4.terms))

# ## Two-loop sunset collision kernel
#
# At first order, the local Hartree tadpole shifts the effective mass squared without
# generating collisional damping. At second order, the nonlocal two-loop sunset self-energy
# acquires a nonzero spectral width and drives equilibration. Compiling `S_phi4` directly at
# `order = 2` yields the canonical strict-quasiparticle sunset collision kernel:

C2 = collision_kernel(S_phi4, 2)
C2

# Alongside the ``2 \leftrightarrow 2`` elastic channels, notice the ``1 \leftrightarrow 3``
# number-changing channels permitted because a real scalar carries zero ``U(1)`` charge.
#
# ## O(N) large-N expansion: collisionless LO vs thermalizing NLO
#
# Now promote ``\phi`` to an ``N``-component ``O(N)`` vector by declaring a symbolic
# dimension `N`, binding internal indices `(a, b) in N`, and writing the ``\lambda / (4N)``
# quartic interaction directly as a single `QExpr`:

@dims N
@indices (a, b) in N

S_on = coherent_action((λ / (4 * N)) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))

# Computing the one-loop self-energy directly via `self_energy(S_on, 1)` contracts the
# internal flavor indices symbolically, producing the exact factor
# ``\frac{i}{2}(1 + 2/N)\,\delta_{ab}``:

Σ1_on = self_energy(S_on, 1)
Σ1_on

# Filtering to leading order (`max_subleading = 0`) drops the ``\mathcal{O}(N^{-1})`` Fock
# correction and isolates the pure ``\mathcal{O}(N^0)`` collisionless Hartree tadpole:

lo_Σ1 = filter_large_n(Σ1_on; dim=N, max_subleading=0)
(full_order=KC.large_n_order(Σ1_on; dim=N), lo_Σ1=lo_Σ1)

# Now compute the two-loop 2PI effective action and differentiate it with respect to ``\phi``
# to obtain the 7 physical Keldysh sunset diagrams:

Γ2_on = twopi_action(S_on, 2)
Σ2_on = self_energy(Γ2_on, ϕ)
(sunset_diagrams=length(Σ2_on), leading_power=KC.large_n_order(Σ2_on; dim=N))

# Every sunset diagram carries ``\mathcal{O}(N^{-1})`` (planar single-loop contraction) plus
# ``\mathcal{O}(N^{-2})`` (non-planar contraction). Applying `filter_large_n` keeps the
# leading ``\mathcal{O}(N^{-1})`` thermalizing sunset while discarding the ``1/N^2`` piece:

nlo_sunset = filter_large_n(Σ2_on; dim=N, max_subleading=0)
(nlo_sunset=nlo_sunset, nlo_power=KC.large_n_order(nlo_sunset; dim=N))

# Together, `lo_Σ1` (``\mathcal{O}(N^0)``) and `nlo_sunset` (``\mathcal{O}(N^{-1})``)
# reproduce the hierarchy of [Berges2004](@cite): collisionless Hartree dynamics at LO and
# collisional thermalization turning on at NLO.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
