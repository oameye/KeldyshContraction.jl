# # [Electron–phonon 2PI Migdal and RPA scaling](@id yukawa-migdal-rpa-example)
#
# In coupled electron–phonon (Yukawa or Holstein–Fröhlich) systems, fermionic matter
# ``\psi`` interacts with a real bosonic mediator ``\varphi`` through the cubic contour
# action
#
# ```math
# S_{\mathrm{int}} = -g \int dt\,d^d x\,
# \left(\varphi_+ \bar\psi_+ \psi_+ - \varphi_- \bar\psi_- \psi_-\right)
# ```
#
# [Migdal1958, Kamenev2011, Stefanucci2013](@cite). A single two-particle-irreducible
# vacuum diagram governs both sides of the coupled problem: cutting an internal fermion line
# dresses the electron via the Migdal self-energy ``\Sigma_\psi``, whereas cutting the
# phonon line produces the RPA particle–hole polarization bubble ``\Pi_\varphi``.
#
# In this example we build the mixed Bose–Fermi Keldysh action, differentiate a unified
# `TwoPIEffectiveAction` with respect to both species, contrast their ``SU(N)`` flavor
# scaling, and route the electron self-energy through momentum and frequency reduction.

using KeldyshContraction
import KeldyshContraction as KC

# ## Mixed Bose–Fermi Keldysh action
#
# Pair a Larkin–Ovchinnikov fermion (`One`, `Two`) with a self-conjugate real bosonic phonon
# (`Classical`, `Quantum`). Rotating ``\varphi_+ \bar\psi_+ \psi_+ - \varphi_- \bar\psi_- \psi_-``
# into the combined Keldysh basis gives
# ``\varphi_c(\bar\psi_1 \psi_1 + \bar\psi_2 \psi_2) + \varphi_q(\bar\psi_1 \psi_2 + \bar\psi_2 \psi_1)``.
# Mixing a `Fermion` and a `Boson` promotes the interaction automatically to `Mixed`
# statistics:

@qfields ψ::Fermion
φ = KC.real_field(:φ, Boson)

ψ1, ψ2 = ψ[One], ψ[Two]
bψ1, bψ2 = bar(ψ1), bar(ψ2)
φc, φq = φ[Classical], φ[Quantum]

yukawa = -(1 // 2) * (φc * (bψ1 * ψ1 + bψ2 * ψ2) + φq * (bψ1 * ψ2 + bψ2 * ψ1))
L_yuk = InteractionLagrangian(yukawa, :g)

# ## One 2PI functional, two physical self-energies
#
# At leading loop order (`O = 2` cubic vertices, `E = 3` full lines: two fermion lines and
# one phonon line), `TwoPIEffectiveAction` builds the single closed vacuum skeleton
# ``\Gamma_2[G, D]``:

Γ2 = TwoPIEffectiveAction(L_yuk, Val(2), Val(3))

# Differentiating ``\Gamma_2[G, D]`` with respect to the fermion propagator ``G`` (with
# fermionic sign ``\eta_F = -i``) gives the Migdal electron self-energy ``\Sigma_\psi``:

Σ_ψ = SelfEnergy(Γ2, ψ)
Σ_ψ

# Differentiating the exact same vacuum functional with respect to the phonon propagator
# ``D`` (with bosonic sign ``\eta_B = +i``) gives the RPA polarization bubble
# ``\Pi_\varphi``:

Π_φ = SelfEnergy(Γ2, φ)
Π_φ

# Compare the two displayed self-energies side by side. Both arise from the same vacuum
# topology, yet they carry opposite overall signs (``+i/4`` in ``\Sigma_\psi`` versus
# ``-i/4`` in ``\Pi_\varphi``) because ``\Pi_\varphi`` retains a closed fermion loop while
# ``\Sigma_\psi`` opens that loop. Physically, ``\Sigma_\psi^R`` dresses an electron with a
# virtual phonon, whereas ``\Pi_\varphi^R`` describes phonon screening by a fermionic
# particle–hole pair.
#
# ## Large-N separation: O(N⁰) RPA screening vs O(N⁻¹) Migdal dressing
#
# Now endow the electrons with ``N`` flavors coupled to a single flavorless phonon at
# coupling ``g / \sqrt{N}`` (`flavored = [ψ]`, `coupling_power = -1 // 2`). Contracting
# internal indices with `SUNModel` exposes why RPA screening dominates at large ``N``:

sun_mixed = KC.SUNModel(:N; flavored=[ψ], coupling_power=-1 // 2)
iΠ_φ = KC.contract_indices(Π_φ, sun_mixed)
iΣ_ψ = KC.contract_indices(Σ_ψ, sun_mixed);

# In the phonon polarization bubble, the closed fermion loop contributes a factor of ``N``
# that cancels the ``(1/\sqrt{N})^2 = 1/N`` from the two vertices, keeping RPA screening at
# ``\mathcal{O}(N^0)``:

KC.component(iΠ_φ, :retarded)

# In the electron self-energy, no closed flavor loop remains, so the two vertices leave the
# Migdal correction suppressed at ``\mathcal{O}(N^{-1})``:

KC.component(iΣ_ψ, :retarded)

# ## Electron–phonon collision integrand
#
# To see the kinetic structure of the electron self-energy, compute the second-order
# fermion propagator (`target = ψ`) and pass it through momentum routing, Wigner lowering,
# the Kadanoff–Baym collision combination, and exact internal frequency integration:

G_ψ = DressedPropagator(L_yuk, Val(2), Val(4); target=ψ)
ΣW_ψ = wigner_transform(SelfEnergy(fourier_transform(G_ψ)); gradient_order=Val(0))
R_ψ = KC.reduce_frequencies(
    KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_ψ)))
)
R_ψ

# The resulting frequency-reduced integrand resolves the on-shell electron–phonon emission
# and absorption channels (``\varepsilon_\psi(k) = \varepsilon_\psi(p) \pm \varepsilon_\varphi(q)``)
# together with their dispersive principal-value shifts, expressed directly in the fermionic
# distribution ``F_\psi = 1 - 2 n_\psi`` and bosonic phonon distribution
# ``F_\varphi = 1 + 2 n_\varphi``.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
