# # [Electron–phonon 2PI Migdal and RPA scaling](@id yukawa-migdal-rpa-example)
#
# In coupled electron–phonon (Yukawa or Holstein–Fröhlich) systems, ``N``-flavor fermionic
# matter ``\psi_\sigma`` interacts with a real bosonic mediator ``\varphi`` through the
# cubic contour action
#
# ```math
# S_{\mathrm{int}} = -\frac{g}{\sqrt{N}} \int dt\,d^d x\,
# \left(\varphi_+ \bar\psi_{+,\sigma} \psi_{+,\sigma} - \varphi_- \bar\psi_{-,\sigma} \psi_{-,\sigma}\right)
# ```
#
# [Migdal1958, Kamenev2011, Stefanucci2013](@cite). A single two-particle-irreducible
# vacuum diagram governs both sides of the coupled problem: cutting an internal fermion line
# dresses the electron via the Migdal self-energy ``\Sigma_\psi``, whereas cutting the
# phonon line produces the RPA particle–hole polarization bubble ``\Pi_\varphi``.
#
# In this example we write the mixed Bose–Fermi Yukawa action directly with symbolic
# ``1/\sqrt{N}`` coupling normalization, differentiate a single 2PI effective action with
# respect to both species, and verify the exact large-``N`` separation between
# ``\mathcal{O}(N^0)`` RPA phonon screening and ``\mathcal{O}(N^{-1})`` Migdal electron
# dressing.

using KeldyshContraction
import KeldyshContraction as KC

# ## Mixed Bose–Fermi Keldysh action with exact 1/√N scaling
#
# Declare a symbolic flavor dimension `N`, an internal index `σ in N`, a fermion ``\psi``,
# and a self-conjugate real bosonic phonon ``\varphi``. `coherent_action` automatically
# combines the Larkin–Ovchinnikov rotation for ``\psi`` with the symmetric RAK rotation for
# ``\varphi`` and keeps exact ``\sqrt{2}`` and ``\sqrt{N}`` factors throughout:

@dims N
@indices σ in N
@params g
@qfields ψ::Fermion φ::Boson(real=true)

S_yuk = coherent_action((g / sqrt(N)) * φ * bar(ψ[σ]) * ψ[σ])

# ## One 2PI functional, two physical self-energies
#
# At leading loop order (`order = 2`, two cubic vertices and three full propagator lines),
# `twopi_action` constructs the closed vacuum functional ``\Gamma_2[G, D]`` while retaining
# edge-level internal indices and vertex tensors:

Γ2 = twopi_action(S_yuk, 2)

# Differentiating ``\Gamma_2[G, D]`` with respect to the phonon propagator ``D`` keeps the
# closed fermion flavor loop intact. Its factor of ``N`` cancels ``(1/\sqrt{N})^2 = 1/N``,
# placing the RPA polarization bubble ``\Pi_\varphi`` at ``\mathcal{O}(N^0)`` with the
# fermionic loop minus sign ``-i/2``:

Π_φ = self_energy(Γ2, φ)
(
    phonon_diagrams=length(Π_φ),
    rpa_large_n_order=KC.large_n_order(Π_φ; dim=N),
    sample_weight=first(values(Π_φ.diagrams)),
)

# Differentiating the exact same vacuum functional with respect to the electron propagator
# ``G`` opens the fermion loop, leaving the Migdal electron self-energy ``\Sigma_\psi``
# suppressed at ``\mathcal{O}(N^{-1})``:

Σ_ψ = self_energy(Γ2, ψ)
(
    electron_diagrams=length(Σ_ψ),
    migdal_large_n_order=KC.large_n_order(Σ_ψ; dim=N),
    sample_weight=first(values(Σ_ψ.diagrams)),
)

# Notice the two central physical signatures emerging automatically from the single vacuum
# functional `Γ2`:
#
# 1. Opposite overall signs from opening versus closing the fermion loop (`-i/2` in
#    ``\Pi_\varphi`` versus `+i/(2N)` in ``\Sigma_\psi``).
# 2. Clean large-``N`` hierarchy: RPA phonon screening operates at ``\mathcal{O}(N^0)``
#    while Migdal electron dressing is ``\mathcal{O}(N^{-1})``.
#
# ## Single-flavor electron–phonon collision kernel
#
# Dropping the flavor index produces the single-species electron–phonon action, whose
# second-order self-energy routes directly into the electron collision kernel:

S_yuk_1 = coherent_action(g * φ * bar(ψ) * ψ)
Σ_e = self_energy(S_yuk_1, 2; target=ψ)
Σ_e

# ## References
#
# ```@bibliography
# Canonical = false
# ```
