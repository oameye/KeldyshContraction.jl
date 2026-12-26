# # [2PI effective action and BEC condensate](@id twopi-and-condensate-example)
#
# Self-consistent approximations derive self-energies, four-point kernels, and condensate
# equations of motion from the two-particle-irreducible (2PI) effective action
# ``\Gamma_2[\varphi, G]`` [Baym1962, Cornwall1974, Berges2004](@cite). Here we build
# ``\Gamma_2`` for a complex bosonic ``|\psi|^4`` gas, verify skeleton parity, compute
# the Nambu–Gor'kov anomalous self-energy and Bethe–Salpeter kernel, expand around a
# uniform condensate, and construct a charged Hubbard–Stratonovich cubic vertex.

using KeldyshContraction
import KeldyshContraction as KC

@qfields ψ::Boson
c, q = ψ[Classical], ψ[Quantum]

elastic = -(
    (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
)
L = InteractionLagrangian(elastic, :g)

# ## 2PI vacuum skeletons and self-energy parity
#
# At first order (``O = 1``, ``E = 2``) and second order (``O = 2``, ``E = 4``),
# `TwoPIEffectiveAction` retains formal full propagators (including ``G_{qq}``) until
# functional differentiation is performed:

Γ2_1 = TwoPIEffectiveAction(L, Val(1), Val(2))
Σ_2pi_1 = SelfEnergy(Γ2_1)
Σ_1pi_1 = KC.skeleton_self_energy(DressedPropagator(L, Val(1), Val(3)))
Σ_2pi_1 == Σ_1pi_1

# To inspect the formal functional derivative before restricting to the physical Keldysh
# manifold, call `differentiate` followed by `physical_project`:

Σ_formal = KC.differentiate(Γ2_1)
KC.physical_project(Σ_formal) == Σ_2pi_1

# ## Bethe–Salpeter four-point kernel
#
# A second functional derivative of ``\Gamma_2`` produces the 2PI four-point
# Bethe–Salpeter kernel ``\Lambda = i\,\delta^2 \Gamma_2 / \delta G\,\delta G``:

Λ_bs = BetheSalpeterKernel(Γ2_1)
(KC.order(Λ_bs), KC.statistics(Λ_bs))

# ## Nambu–Gor'kov anomalous propagators
#
# Enabling `anomalous=true` includes anomalous pairings ``F = -i\langle\psi\psi\rangle``
# and ``\bar F = -i\langle\bar\psi\bar\psi\rangle`` alongside normal propagators ``G``.
# Differentiating the 1-loop figure-eight vacuum functional yields the Hartree–Fock–Bogoliubov
# ``2 \times 2`` Nambu self-energy matrix:

Γ2_anom = TwoPIEffectiveAction(L, Val(1), Val(2); anomalous=true)
Σ_nambu = KC.NambuSelfEnergy(Γ2_anom, ψ)
(
    normal=length(KC.component(Σ_nambu, :normal)),
    anomalous=length(KC.component(Σ_nambu, :anomalous)),
)

# ## Condensate shift and one-point equation of motion
#
# Shifting ``\psi_c \to \varphi_c + \delta\psi_c`` and ``\psi_q \to \varphi_q + \delta\psi_q``
# decomposes the action into classical Gross–Pitaevskii (``L_0``), quadratic Bogoliubov
# (``L_2``), Beliaev–Landau cubic (``L_3``), and quartic (``L_4``) fluctuation sectors:

L_shifted = KC.shift_field(L, ψ => :φ)
L0 = KC.classical_lagrangian(L_shifted)
L3 = KC.fluctuation_sector(L_shifted, 3; physical_background=true)

# Varying with respect to the quantum background ``\bar\varphi_q`` at ``\varphi_q = 0``
# yields the tree-level Gross–Pitaevskii term together with one-loop normal and anomalous
# equal-time tadpoles:

φq_bar = bar(KC.BackgroundField(:φ, Quantum))
eom = KC.one_point_eom(L_shifted, φq_bar)
eom

# The cubic Beliaev–Landau sector `L3` feeds directly into `TwoPIEffectiveAction` to
# generate the two-loop condensate-dependent self-energy:

Γ2_beliaev = TwoPIEffectiveAction(L3, Val(2), Val(3))
Σ_beliaev = SelfEnergy(Γ2_beliaev)
KC.order(Σ_beliaev)

# ## Charged cubic Hubbard–Stratonovich interaction
#
# For U(1)-conserving cubic vertices ``\bar\chi\psi^2 + \chi\bar\psi^2`` pairing a
# charge-1 matter field ``\psi`` with a charge-2 auxiliary pair field ``\chi``, use
# `ChargedInteractionLagrangian`:

@qfields χ::Boson
χc, χq = χ[Classical], χ[Quantum]

forward = (1 // 2) * c^2 * bar(χq) + c * q * bar(χc) + (1 // 2) * q^2 * bar(χq)
L_cubic = ChargedInteractionLagrangian(
    -im * (forward + bar(forward)), ψ => 1, χ => 2; parameter=:h
)

Γ2_cubic = TwoPIEffectiveAction(L_cubic, Val(2), Val(3))
Σ_ψ = SelfEnergy(Γ2_cubic, ψ)
Σ_χ = SelfEnergy(Γ2_cubic, χ)
(KC.target_family(Σ_ψ), KC.target_family(Σ_χ))
