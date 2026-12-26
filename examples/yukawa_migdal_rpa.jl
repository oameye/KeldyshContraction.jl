# # [Electron–phonon 2PI Migdal and RPA scaling](@id yukawa-migdal-rpa-example)
#
# A coupled electron–phonon (Yukawa or Holstein–Fröhlich) system pairs fermionic matter
# ``\psi`` with a real bosonic mediator ``\varphi`` through the cubic interaction
# ``S_{\mathrm{int}} = -g \int dt\,d^d x\,(\varphi_+ \bar\psi_+ \psi_+ - \varphi_- \bar\psi_- \psi_-)``
# [Migdal1958, Kamenev2011, Stefanucci2013](@cite).
#
# In `KeldyshContraction.jl`, mixing `Fermion` and `Boson` fields promotes expressions
# automatically to `Mixed` statistics. A single 2PI effective action ``\Gamma_2[G, D]``
# then generates both the fermionic Migdal self-energy ``\Sigma_\psi`` and the bosonic
# RPA polarization bubble ``\Pi_\varphi``, and large-``N`` flavor contraction separates
# ``\mathcal{O}(N^0)`` RPA screening from ``\mathcal{O}(N^{-1})`` Migdal corrections.

using KeldyshContraction
import KeldyshContraction as KC

# ## Mixed Bose–Fermi Keldysh action
#
# Combine a Larkin–Ovchinnikov fermion (`One`, `Two`) with a self-conjugate real bosonic
# phonon (`Classical`, `Quantum`). Rotating the contour vertex yields
# ``\varphi_c(\bar\psi_1 \psi_1 + \bar\psi_2 \psi_2) + \varphi_q(\bar\psi_1 \psi_2 + \bar\psi_2 \psi_1)``:

@qfields ψ::Fermion
φ = KC.real_field(:φ, Boson)

ψ1, ψ2 = ψ[One], ψ[Two]
bψ1, bψ2 = bar(ψ1), bar(ψ2)
φc, φq = φ[Classical], φ[Quantum]

yukawa = -(1 // 2) * (φc * (bψ1 * ψ1 + bψ2 * ψ2) + φq * (bψ1 * ψ2 + bψ2 * ψ1))
L_yuk = InteractionLagrangian(yukawa, :g)
(statistics=KC.statistics(L_yuk), families=KC.field_families(L_yuk))

# ## Unified 2PI effective action: Migdal Σ_ψ and RPA Π_φ
#
# At one-loop self-energy order (`O = 2` cubic vertices, `E = 3` full lines: two fermion
# lines and one phonon line), `TwoPIEffectiveAction` constructs the single closed
# polarization–exchange vacuum skeleton ``\Gamma_2[G, D]``:

Γ2 = TwoPIEffectiveAction(L_yuk, Val(2), Val(3))

# Differentiating with respect to the fermion propagator yields the Migdal self-energy
# ``\Sigma_\psi`` (with sign ``\eta_F = -i``); differentiating with respect to the phonon
# propagator yields the RPA particle–hole polarization bubble ``\Pi_\varphi`` (with sign
# ``\eta_B = +i``):

Σ_ψ = SelfEnergy(Γ2, ψ)
Π_φ = SelfEnergy(Γ2, φ)

(
    Migdal_Σψ=(
        R=length(KC.component(Σ_ψ, :retarded)),
        A=length(KC.component(Σ_ψ, :advanced)),
        K=length(KC.component(Σ_ψ, :keldysh)),
    ),
    RPA_Πφ=(
        R=length(KC.component(Π_φ, :retarded)),
        A=length(KC.component(Π_φ, :advanced)),
        K=length(KC.component(Π_φ, :keldysh)),
    ),
)

# Inspect the retarded components directly: ``\Sigma_\psi^R`` dresses the electron with a
# phonon line, while ``\Pi_\varphi^R`` is the fermionic particle–hole bubble:

(KC.component(Σ_ψ, :retarded), KC.component(Π_φ, :retarded))

# ## Large-N separation: O(N⁰) RPA vs O(N⁻¹) Migdal
#
# With ``N`` fermion flavors coupled to a flavorless phonon at scaling ``g / \sqrt{N}``
# (`flavored = [ψ]`, `coupling_power = -1 // 2`), contracting internal indices under
# `SUNModel` shows that the closed fermion loop in ``\Pi_\varphi`` cancels the ``1/N``
# coupling factor to yield ``\mathcal{O}(N^0)``, whereas ``\Sigma_\psi`` stays
# ``\mathcal{O}(N^{-1})``:

sun_mixed = KC.SUNModel(:N; flavored=[ψ], coupling_power=-1 // 2)
iΠ_φ = KC.contract_indices(Π_φ, sun_mixed)
iΣ_ψ = KC.contract_indices(Σ_ψ, sun_mixed)

(RPA_retarded=KC.component(iΠ_φ, :retarded), Migdal_retarded=KC.component(iΣ_ψ, :retarded))

# ## Momentum-routed electron–phonon collision integrand
#
# Both external species can also be routed through the Fourier, Wigner, Kadanoff–Baym,
# and exact frequency-reduction stages:

G_ψ = DressedPropagator(L_yuk, Val(2), Val(4); target=ψ)
ΣW_ψ = wigner_transform(SelfEnergy(fourier_transform(G_ψ)); gradient_order=Val(0))
R_ψ = KC.reduce_frequencies(
    KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_ψ)))
)
R_ψ
