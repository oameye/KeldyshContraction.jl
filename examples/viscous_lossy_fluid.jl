# # [Viscous hydrodynamics from correlated losses](@id viscous-lossy-fluid-example)
#
# Ordinarily, hydrodynamics in a dilute quantum gas relies on conservative two-body
# collisions, whereas particle loss simply depletes the cloud. In [Mikheev2026](@cite),
# two-body loss plays the opposite role: correlated pair loss generates elastic scattering
# through the optical theorem, and in the strong-dissipation quantum Zeno regime elastic
# collisions outpace loss and saturate at the unitary limit. The resulting nondegenerate gas
# flows as a viscous fluid whose shear viscosity and thermal conductivity grow with the
# universal exponent ``t^{3/8}``.
#
# In this example we work through Sections I and II of the Supplemental Material of
# [Mikheev2026](@cite). Starting from the Hubbard–Stratonovich Keldysh action, we derive
# the leading-order 2PI self-energies, cross-check the weak-coupling expansion directly from
# microscopic contact and two-body-loss diagrams, and verify the vacuum ``T``-matrix,
# optical theorem, and ``t^{3/8}`` hydrodynamic scaling.

using KeldyshContraction
using KeldyshContraction: AsymmetricRAK, RegularPinch

# ## Hubbard–Stratonovich Keldysh action (SM Sec. I.1)
#
# Consider a complex bosonic field ``\psi`` with complex two-body coupling
# ``u = g + i\gamma_2`` combining conservative scattering ``g`` and two-body loss
# ``\gamma_2``. As noted in SM Sec. I.3 of [Mikheev2026](@cite), the nondegenerate kinetic
# derivation is identical for bosons and two-component fermions once quantum-statistics
# factors reduce to ``1 \pm f \to 1``.
#
# To resum repeated pair scatterings and losses nonperturbatively, decouple the quartic
# contact interaction in the pairing channel with an auxiliary charge-2 field ``\chi``.
# Declaring `ψ::Boson(charge=1)` and `χ::Boson(charge=2)` enforces exact ``U(1)`` charge
# conservation automatically, and passing `basis=AsymmetricRAK()` to `keldysh_action`
# applies the asymmetric Keldysh rotation of SM Eq. (9),
# ``O^{\mathrm{cl}} = (O^+ + O^-)/2`` and ``O^{\mathrm{q}} = O^+ - O^-``, without hand
# expansion:

@qfields ψ::Boson(charge=1) χ::Boson(charge=2)
@params h g γ

H_hs = im * h * (ψ^2 * bar(χ) + adjoint(ψ^2 * bar(χ)))
S_hs = keldysh_action(-H_hs; basis=AsymmetricRAK())

# ## Leading-order 2PI self-energies (SM Sec. I.2)
#
# At leading loop order, the two-particle-irreducible vacuum functional ``\Gamma_2[G, D]``
# consists of the single closed ``G^2 D`` skeleton built from two cubic vertices (`order = 2`,
# three full propagator lines: two particle lines ``G`` and one pair line ``D``):

Γ2 = twopi_action(S_hs, 2)

# Differentiating ``\Gamma_2[G, D]`` with respect to the particle propagator ``G`` and
# projecting onto the physical Keldysh manifold yields the matter self-energy
# ``\Sigma_\psi`` (SM Eq. (18) of [Mikheev2026](@cite)):

Σ_ψ = self_energy(Γ2, Propagator(ψ))
Σ_ψ

# Differentiating the same functional ``\Gamma_2[G, D]`` with respect to the pair propagator
# ``D`` yields the pair-bubble self-energy ``\Omega_\chi``:

Ω_χ = self_energy(Γ2, Propagator(χ))
Ω_χ

# Counting the surviving physical Keldysh diagrams confirms all 7 components of
# ``\Sigma_\psi`` (``G^A D^K + G^K D^R`` in ``\Sigma_\psi^R``, its conjugate in
# ``\Sigma_\psi^A``, and ``G^K D^K``, ``G^R D^A``, ``G^A D^R`` in ``\Sigma_\psi^K``) and all
# 5 symmetric particle–particle pair bubbles in ``\Omega_\chi``:

(n_Σ_ψ=length(Σ_ψ), n_Ω_χ=length(Ω_χ))

# ## Weak-coupling check: loss-induced scattering and Zeno suppression (SM Sec. I.3)
#
# Eliminating the auxiliary propagator ``D`` algebraically in Wigner space produces the
# resummed pair ``T``-matrix ``T^R = u / (1 + u\,\Omega_\chi^R)``. Its real and imaginary
# parts couple the conservative and dissipative sectors: the elastic collision integral scales
# as ``|T^R|^2``, while the inelastic loss integral scales as
# ``-(\gamma_2 / |u|^2)|T^R|^2``.
#
# To verify how both effects emerge directly from microscopic perturbation theory without
# introducing ``\chi``, construct the bare quartic coherent contact action `Sg` and the
# Trotter-regulated two-body loss action `Sγ` directly from the Hamiltonian and Lindblad
# jump operator ``L = \psi^2``:

Sg = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2)
Sγ = lindblad_action(ψ^2 => γ)

# At first order in ``\gamma``, `lindblad_action`'s automatic Trotter regularization cancels
# the vacuum tadpole and `collision_kernel` gives the leading Markovian two-body loss rate
# ``C_n^{(\gamma)}(k) = -4\gamma \int_q n_k n_q``:

Cγ1 = collision_kernel(Sγ, 1)
Cγ1

# At second order in the coherent coupling ``g``, the same pipeline produces the standard
# purely elastic Bose-enhanced Boltzmann collision integral:

Cg2 = collision_kernel(Sg, 2)
Cg2

# Now examine second order in pure two-body loss (``\gamma^2``, with ``g = 0``). Expanding
# a Markovian Lindblad vertex to second order produces equal-time causal pinch blockers
# alongside the regular energy-conserving shell branch. Passing `pinch=RegularPinch()` extracts
# the finite regular shell branch explicitly:

Cγ2_reg = collision_kernel(Sγ, 2; pinch=RegularPinch())
Cγ2_reg

# Comparing the dilute (``n \ll 1``) quadratic terms of `Cg2` and `Cγ2_reg` reveals the two
# core physical mechanisms of [Mikheev2026](@cite):
#
# - `Cg2` contains ``2\,(n_q n_r - n_k n_p)\,\delta(\Delta E)``, purely conservative elastic
#   scattering.
# - `Cγ2_reg` contains ``2\,(n_q n_r + n_k n_p)\,\delta(\Delta E)``, which rearranges into
#   ``2\,(n_q n_r - n_k n_p)\,\delta(\Delta E) + 4\,n_k n_p\,\delta(\Delta E)``.
#
# The ``+2 n_q n_r`` gain term is identical in magnitude and sign to coherent scattering at
# ``g = \gamma``: it is the **loss-induced elastic scattering** mandated by the optical
# theorem because ``|u|^2 = g^2 + \gamma^2``. Meanwhile, the ``+4 n_k n_p`` shift carries
# the opposite sign to the leading loss ``-4\gamma n_k n_p``: it is the perturbative
# **quantum Zeno suppression** of two-body loss coming from expanding
# ``|T^R|^2 / |u|^2 = 1 - 2\gamma\,\mathrm{Im}\,\Omega_\chi^R + \cdots``.
#
# ## Dilute T-matrix, optical theorem, and t^(3/8) hydrodynamics (SM Secs. I.4 and II)
#
# Resumming the pair bubble ``\Omega_\chi^R`` in three dimensions and absorbing the
# ultraviolet divergence into a purely dissipative scattering length ``a = -i a''``
# (``a' = 0``) fixes the on-shell vacuum ``T``-matrix as a function of relative momentum
# ``k = |\mathbf{p} - \mathbf{q}| / 2``:
#
# ```math
# \mathcal{T}(k) = \frac{4\pi}{a^{-1} + i k} = \frac{4\pi i}{1/a'' + k}.
# ```
#
# Because both elastic and inelastic channels are governed by ``|\mathcal{T}(k)|^2``, the
# ratio of elastic to inelastic cross sections follows the optical theorem
# ``\sigma_{\mathrm{el}} / \sigma_{\mathrm{in}} = k a''``. At strong dissipation
# (``k a'' \gg 1``), elastic collisions overwhelm inelastic loss by the factor ``k a''``:

T_sq(k, a_im) = (4 * pi)^2 / (1 / a_im + k)^2
σ_el(k, a_im) = T_sq(k, a_im) / (4 * pi)
σ_in(k, a_im) = (1 / a_im) * T_sq(k, a_im) / (4 * pi * k)

k_test, a_im_strong = 1.0, 10.0
(
    cross_section_ratio=σ_el(k_test, a_im_strong) / σ_in(k_test, a_im_strong),
    optical_theorem=k_test * a_im_strong,
)

# Once elastic collisions dominate (``a'' / \lambda_T \gg 1``), the gas maintains local
# thermal equilibrium while slowly losing particles and heating through anti-evaporation.
# Solving the Chapman–Enskog kinetic equations in SM Sec. II.1 of [Mikheev2026](@cite) gives
# self-similar power laws for density and temperature,
#
# ```math
# n(t) \propto (1 + t / t_0)^{-3/4},
# \qquad
# T(t) \propto (1 + t / t_0)^{1/4},
# ```
#
# together with a unitary viscous relaxation time ``\tau_\eta = \tau_u / (z T)``, where
# ``\tau_u = 15\pi / (16\sqrt{2})`` and the fugacity scales as ``z \propto n / T^{3/2}``.
# Substituting these scaling laws into the shear viscosity ``\eta = n T \tau_\eta`` cancels
# the density dependence and leaves ``\eta \propto T^{3/2} \propto (1 + t / t_0)^{3/8}``
# (with the same ``3/8`` exponent for the thermal conductivity ``\kappa``):

τ_u = 15 * pi / (16 * sqrt(2))
n_rel(s) = (1 + s)^(-3 / 4)
T_rel(s) = (1 + s)^(1 / 4)
z_rel(s) = n_rel(s) / T_rel(s)^(3 / 2)
η_rel(s) = n_rel(s) * T_rel(s) * (τ_u / (z_rel(s) * T_rel(s)))

s1, s2 = 1e4, 1e6
measured_exponent = log(η_rel(s2) / η_rel(s1)) / log((1 + s2) / (1 + s1))
(measured_exponent=round(measured_exponent; digits=6), exact=3 / 8)

# Thus a purely dissipative two-body interaction does not merely empty the gas: through the
# interplay of the optical theorem and the quantum Zeno effect, it drives the system into a
# universal unitary hydrodynamic regime with growing transport coefficients.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
