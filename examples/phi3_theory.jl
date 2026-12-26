# # Cubic ϕ³-type three-wave theory
#
# In `KeldyshContraction.jl`, U(1)-conserving cubic interactions are formulated with
# `ChargedInteractionLagrangian` by pairing a charge-1 field ``\psi`` with a charge-2
# composite/mediator field ``\chi`` (``\bar{\chi}\psi^2 + \chi\bar{\psi}^2``).
#
# This example constructs the Keldysh RAK cubic interaction, generates the exact
# two-particle-irreducible (2PI) effective action ``\Gamma_2``, derives the one-loop
# self-energy and response-aware off-shell collision expression, and evaluates the
# non-perturbative resummed pair response.
#
# ## Cubic Keldysh interaction
#
# Starting from the contour-ordered Hubbard--Stratonovich cubic vertex
# ```math
# S_{\mathrm{int}} = -\frac{i h}{\sqrt{2}} \int dt\, d^d x \,
# \Big[
#   (\bar{\chi}_+ \psi_+^2 + \chi_+ \bar{\psi}_+^2)
#   - (\bar{\chi}_- \psi_-^2 + \chi_- \bar{\psi}_-^2)
# \Big],
# ```
# rotating to the classical/quantum (RAK) basis ``\phi_\pm = (\phi_c \pm \phi_q)/\sqrt{2}``
# yields terms with one or three quantum fields, preserving Keldysh causality (``Z = 1``).

using KeldyshContraction
import KeldyshContraction as KC

@qfields ψ::Boson χ::Boson
ψc, ψq = ψ[Classical], ψ[Quantum]
χc, χq = χ[Classical], χ[Quantum]

forward = (1 // 2) * ψc^2 * bar(χq) + ψc * ψq * bar(χc) + (1 // 2) * ψq^2 * bar(χq)
L_cubic = ChargedInteractionLagrangian(
    -im * (forward + bar(forward)), ψ => 1, χ => 2; parameter=:h
)

# ## 2PI effective action and one-loop self-energy
#
# Because each cubic vertex has three fields, the lowest nontrivial 2PI vacuum diagram has
# two vertices and three propagator lines (`2E = O N = 2 * 3 = 6`):

Γ2 = TwoPIEffectiveAction(L_cubic, Val(2), Val(3))
Σ_ψ = SelfEnergy(Γ2, ψ)

# ## Composite response-aware kinetic reduction
#
# Eliminating the auxiliary charge-2 field ``\chi`` with coherent coupling `g` and two-body
# loss coupling `γ` produces the composite Fourier self-energy and response-aware off-shell
# collision expression:

composite = KC.twopi_composite_fourier_self_energy(
    Γ2, ψ, χ; coherent_parameter=:g, loss_parameter=:γ
)
wigner_resp = KC.response_aware_wigner_transform(composite)
kinetic_resp = kinetic_expression(wigner_resp)
collision_resp = off_shell_collision_expression(kinetic_resp)

# ## Non-perturbative resummed pair response
#
# Evaluating the regular pair response ``D_{\mathrm{reg}} = D - D_0`` directly from the pair
# polarization ``\Omega = (\Omega^K, \Omega^R, \Omega^A)`` avoids expanding the Dyson
# denominators ``1 / Q_{R,A}``:

D_reg = KC.evaluate_resummed_pair_response(1.2, 0.5, 0.3 - 1.1im, 0.7 - 0.8im, 0.7 + 0.8im)
D_reg
