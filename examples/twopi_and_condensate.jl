# # [2PI effective action and BEC condensate](@id twopi-and-condensate-example)
#
# Conserving approximations for interacting quantum gases derive self-energies, four-point
# scattering kernels, and condensate equations of motion from a single generating
# functional, the two-particle-irreducible (2PI) effective action ``\Gamma_2[\varphi, G]``
# [Baym1962, Cornwall1974, Berges2004](@cite).
#
# In this example we follow a complex bosonic ``|\psi|^4`` gas from the symmetric normal
# phase into a Bose–Einstein condensate (BEC). Starting from the normal-phase 2PI
# self-energy and Bethe–Salpeter vertex, we turn on anomalous pairing for
# Hartree–Fock–Bogoliubov theory, shift the field around a condensate to obtain the
# Gross–Pitaevskii equation and Beliaev–Landau damping self-energy, and finish with a
# charged auxiliary pair field.

using KeldyshContraction
import KeldyshContraction as KC

# ## Normal-phase 2PI self-energy and Bethe–Salpeter kernel
#
# Start with a complex bosonic field ``\psi`` and its coherent contact interaction in the
# RAK basis:

@qfields ψ::Boson
c, q = ψ[Classical], ψ[Quantum]

elastic = -(
    (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
)
L = InteractionLagrangian(elastic, :g)

# At one-loop self-energy order (`O = 1` vertex, `E = 2` full lines), `TwoPIEffectiveAction`
# constructs the figure-eight vacuum functional while retaining formal Keldysh propagators
# (including ``G_{qq}``) so functional derivatives act before physical projection:

Γ2_1 = TwoPIEffectiveAction(L, Val(1), Val(2))
Σ_2pi_1 = SelfEnergy(Γ2_1)
Σ_2pi_1

# As required by Baym's conserving construction, differentiating ``\Gamma_2`` and projecting
# onto the physical Keldysh manifold reproduces the 1PI skeleton self-energy identically:

Σ_1pi_1 = KC.skeleton_self_energy(DressedPropagator(L, Val(1), Val(3)))
Σ_formal = KC.differentiate(Γ2_1)
(
    matches_1pi_skeleton=Σ_2pi_1 == Σ_1pi_1,
    matches_explicit_projection=KC.physical_project(Σ_formal) == Σ_2pi_1,
)

# Taking a second functional derivative of ``\Gamma_2`` generates the conserving four-point
# Bethe–Salpeter kernel ``\Lambda = i\,\delta^2 \Gamma_2 / \delta G\,\delta G`` that
# enters linear response and collective-mode resummations:

Λ_bs = BetheSalpeterKernel(Γ2_1)
Λ_bs

# ## Anomalous pairing and Nambu–Gor'kov self-energy
#
# Below the condensation temperature, U(1) symmetry breaks spontaneously and anomalous
# pairings ``F = -i\langle\psi\psi\rangle`` and ``\bar F = -i\langle\bar\psi\bar\psi\rangle``
# become nonzero alongside the normal propagator ``G``. Setting `anomalous = true` in
# `TwoPIEffectiveAction` includes those anomalous contractions in the figure-eight
# functional, and `NambuSelfEnergy` organizes the resulting functional derivatives into the
# ``2 \times 2`` Hartree–Fock–Bogoliubov self-energy matrix:

Γ2_anom = TwoPIEffectiveAction(L, Val(1), Val(2); anomalous=true)
Σ_nambu = KC.NambuSelfEnergy(Γ2_anom, ψ)
Σ_nambu

# Inspecting the off-diagonal anomalous block ``\Sigma_{12}`` directly shows the pairing
# self-energy driven by ``F^K(y_1, y_1)``:

KC.component(Σ_nambu, :anomalous)

# ## Condensate shift, Gross–Pitaevskii equation, and Beliaev–Landau damping
#
# To couple the macroscopic condensate ``\varphi`` explicitly to thermal and quantum
# fluctuations ``\delta\psi``, shift ``\psi_c \to \varphi_c + \delta\psi_c`` and
# ``\psi_q \to \varphi_q + \delta\psi_q`` with `shift_field`. The zeroth-order fluctuation
# sector is the classical Gross–Pitaevskii Keldysh Lagrangian:

L_shifted = KC.shift_field(L, ψ => :φ)
L0 = KC.classical_lagrangian(L_shifted)
L0

# Varying the full shifted action with respect to the quantum background ``\bar\varphi_q``
# and setting ``\varphi_q = 0`` produces the quantum-corrected Gross–Pitaevskii one-point
# equation of motion, combining the tree-level ``|\varphi_c|^2 \varphi_c`` interaction with
# the normal and anomalous equal-time Hartree–Fock–Bogoliubov tadpoles:

φq_bar = bar(KC.BackgroundField(:φ, Quantum))
eom = KC.one_point_eom(L_shifted, φq_bar)
eom

# At cubic order in the fluctuations, the condensate induces the Beliaev–Landau vertex
# ``L_3 \propto \varphi_c \delta\bar\psi^2 \delta\psi + \mathrm{h.c.}`` that allows one
# quasiparticle to decay into two (or two to merge into one). Extracting `L3` at physical
# background (``\varphi_q = 0``) and feeding it straight back into `TwoPIEffectiveAction`
# yields the condensate-dependent Beliaev–Landau self-energy:

L3 = KC.fluctuation_sector(L_shifted, 3; physical_background=true)
Γ2_beliaev = TwoPIEffectiveAction(L3, Val(2), Val(3))
Σ_beliaev = SelfEnergy(Γ2_beliaev)
KC.component(Σ_beliaev, :retarded)

# Notice the explicit ``\varphi_c \bar\varphi_c = |\varphi_c|^2`` factor multiplying each
# two-propagator loop: Beliaev–Landau damping turns on linearly with the condensate density
# and vanishes identically in the normal phase.
#
# ## Auxiliary pair fields via ChargedInteractionLagrangian
#
# When strong pairing correlations require resumming particle–particle ladders directly,
# decouple the interaction with a charge-2 Hubbard–Stratonovich field ``\chi`` using
# `ChargedInteractionLagrangian`. Differentiating the resulting ``G^2 D`` 2PI functional
# yields both the matter self-energy ``\Sigma_\psi`` and the pair-bubble self-energy
# ``\Sigma_\chi``:

@qfields χ::Boson
χc, χq = χ[Classical], χ[Quantum]

forward = (1 // 2) * c^2 * bar(χq) + c * q * bar(χc) + (1 // 2) * q^2 * bar(χq)
L_cubic = ChargedInteractionLagrangian(
    -im * (forward + bar(forward)), ψ => 1, χ => 2; parameter=:h
)

Γ2_cubic = TwoPIEffectiveAction(L_cubic, Val(2), Val(3))
Σ_χ = SelfEnergy(Γ2_cubic, χ)
Σ_χ

# For a full worked application of this Hubbard–Stratonovich 2PI construction to
# dissipative hydrodynamics, see
# [Viscous hydrodynamics from correlated losses](@ref viscous-lossy-fluid-example).
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
