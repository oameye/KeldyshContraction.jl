# # [Viscous hydrodynamics from correlated losses](@id viscous-lossy-fluid-example)
#
# In [Mikheev2026](@cite), two-body particle loss takes the place of conservative
# interactions to drive a nondegenerate quantum gas into a viscous hydrodynamic fluid.
# Correlated pair loss induces elastic scattering through the optical theorem, and at
# strong dissipation the quantum Zeno effect suppresses loss while elastic scattering
# saturates at the unitary limit, producing shear viscosity and thermal conductivity that
# grow with the universal exponent ``t^{3/8}``.
#
# This example follows Sections I and II of the Supplemental Material of
# [Mikheev2026](@cite):
#
# 1. Hubbard–Stratonovich decoupling of the contact interaction + two-body loss action.
# 2. Leading-order 2PI vacuum functional ``\Gamma_2[G, D]`` and exact Keldysh
#    self-energies ``\Sigma_\psi`` and ``\Omega_\chi`` (SM Sec. I.2).
# 3. Direct weak-coupling kinetic derivation comparing pure elastic (``g^2``) and pure
#    two-body-loss (``\gamma`` and ``\gamma^2``) collision kernels, revealing both
#    loss-induced elastic scattering and perturbative quantum Zeno suppression (SM Sec. I.3).
# 4. Dilute vacuum ``T``-matrix, optical theorem ``\sigma_{\mathrm{el}} / \sigma_{\mathrm{in}} = k a''``,
#    Chapman–Enskog relaxation times, and universal ``t^{3/8}`` transport scaling (SM Secs. I.4 and II).

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Regularisation

# ## Hubbard–Stratonovich Keldysh action (SM Sec. I.1)
#
# Consider a complex bosonic field ``\psi`` with complex two-body coupling
# ``u = g + i\gamma_2`` decoupled in the pairing channel by an auxiliary charge-2 field
# ``\chi`` (as noted in SM Sec. I.3 of [Mikheev2026](@cite), the nondegenerate kinetic
# derivation is identical for bosons and two-component fermions up to quantum-statistics
# factors ``1 \pm f \to 1``).
#
# Using the asymmetric Keldysh rotation of SM Eq. (9),
# ``O^{\mathrm{cl}} = (O^+ + O^-)/2`` and ``O^{\mathrm{q}} = O^+ - O^-``, the cubic
# Hubbard–Stratonovich vertex ``-i\,\gamma_{abc}(\chi^a \bar\psi^b \bar\psi^c + \psi^a \psi^b \bar\chi^c)``
# carries ``\gamma_{\mathrm{clclq}} = 1`` and ``\gamma_{\mathrm{qqq}} = 1/4``:

@qfields ψ::Boson χ::Boson
ψc, ψq = ψ[Classical], ψ[Quantum]
χc, χq = χ[Classical], χ[Quantum]

forward_sm = ψc^2 * bar(χq) + 2 * ψc * ψq * bar(χc) + (1 // 4) * ψq^2 * bar(χq)
L_hs = ChargedInteractionLagrangian(
    -im * (forward_sm + bar(forward_sm)), ψ => 1, χ => 2; parameter=:h
)

# ## 2PI effective action and Keldysh self-energies (SM Sec. I.2)
#
# At leading loop order, ``\Gamma_2[G, D]`` is the closed ``G^2 D`` vacuum skeleton
# (`O = 2` cubic vertices, `E = 3` full propagator lines). Functional differentiation
# before physical projection generates the exact Keldysh self-energies for both the
# particle propagator ``G`` and the Hubbard–Stratonovich pair propagator ``D`` (SM Eq. (18)):

Γ2 = TwoPIEffectiveAction(L_hs, Val(2), Val(3))
Σ_ψ = SelfEnergy(Γ2, ψ)
Ω_χ = SelfEnergy(Γ2, χ)

# Every retarded, advanced, and Keldysh component matches the analytic 2PI equations:
# ``\Sigma_\psi^R`` and ``\Sigma_\psi^A`` each contain two ``G D`` contractions,
# ``\Sigma_\psi^K`` contains the three ``D^K G^K``, ``D^R G^A``, ``D^A G^R`` contractions,
# ``\Omega_\chi^R`` and ``\Omega_\chi^A`` are the single particle–particle pair bubbles,
# and causality forces the classical–classical entry to vanish identically:

(
    Σ_ψ=(
        R=length(KC.component(Σ_ψ, :retarded)),
        A=length(KC.component(Σ_ψ, :advanced)),
        K=length(KC.component(Σ_ψ, :keldysh)),
        cc_zero=iszero(KC.matrix(Σ_ψ)[1, 1]),
    ),
    Ω_χ=(
        R=length(KC.component(Ω_χ, :retarded)),
        A=length(KC.component(Ω_χ, :advanced)),
        K=length(KC.component(Ω_χ, :keldysh)),
        cc_zero=iszero(KC.matrix(Ω_χ)[1, 1]),
    ),
)

# Inspecting the pair-bubble self-energy ``\Omega_\chi^R`` and ``\Omega_\chi^K`` directly:

KC.component(Ω_χ, :retarded)

# ## Loss-induced elastic scattering and Zeno suppression (SM Sec. I.3)
#
# Eliminating ``D`` algebraically in Wigner space produces the resummed pair ``T``-matrix
# ``T^R = u / (1 + u\,\Sigma^R)``. To verify the weak-coupling expansion of both the
# inelastic kernel ``I^{\mathrm{in}} \propto -(\gamma_2 / |u|^2)|T^R|^2`` and the elastic
# kernel ``I^{\mathrm{el}} \propto |T^R|^2`` directly from microscopic diagrams, construct
# the coherent contact action ``L_g`` and the Trotter-regulated two-body loss action ``L_\gamma``:

plus = Regularisation.Plus
minus = Regularisation.Minus

elastic = -(
    (1 // 2) * (ψc^2 + ψq^2) * bar(ψc) * bar(ψq) +
    (1 // 2) * ψc * ψq * (bar(ψc)^2 + bar(ψq)^2)
)
loss =
    (1 // 2) *
    im *
    (
        bar(ψc) * bar(ψq) * (ψc(minus)^2 + ψq(minus)^2) -
        ψc(plus) * ψq(plus) * (bar(ψc)^2 + bar(ψq)^2) +
        2 * bar(ψc) * bar(ψq) * (ψc(plus) * ψq(plus) + ψc(minus) * ψq(minus))
    )

Lg = InteractionLagrangian(elastic, :g)
Lγ = InteractionLagrangian(loss, :γ)

# At first order in ``\gamma``, the Trotter regulator cancels the vacuum tadpole and leaves
# the exact inelastic two-body loss kernel ``C_n^{(\gamma)}(k) = -4\gamma \int_q n_k n_q``:

Cγ1 = collision_kernel(DressedPropagator(Lγ, Val(1), Val(3)))
Cγ1

# At second order, the coherent ``g^2`` kernel is purely elastic:

Cg2 = collision_kernel(DressedPropagator(Lg, Val(2), Val(5)))
Cg2

# Extracting the regular energy-shell branch of the pure two-body-loss ``\gamma^2``
# sector explicitly via `resolved_only` produces:

Gγ2 = DressedPropagator(Lγ, Val(2), Val(5))
ΣW_γ2 = wigner_transform(SelfEnergy(fourier_transform(Gγ2)); gradient_order=Val(0))
R_γ2 = KC.reduce_frequencies(
    KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_γ2)))
)
Cγ2_reg = collision_kernel(KC.resolved_only(R_γ2))
Cγ2_reg

# Compare the dilute (``n \ll 1``) quadratic terms of `Cg2` and `Cγ2_reg`:
#
# - `Cg2` gives ``2\,(n_q n_r - n_k n_p)\,\delta(\Delta E)``, pure elastic scattering.
# - `Cγ2_reg` gives ``2\,(n_q n_r + n_k n_p)\,\delta(\Delta E) = 2\,(n_q n_r - n_k n_p)\,\delta(\Delta E) + 4\,n_k n_p\,\delta(\Delta E)``.
#
# The ``+2 n_q n_r`` gain term is the **loss-induced elastic scattering** required by the
# optical theorem (``|u|^2 = g^2 + \gamma^2``), while the ``+4 n_k n_p`` shift of the loss
# term has opposite sign to ``-4\gamma n_k n_p``: it is the perturbative **quantum Zeno
# suppression** of two-body loss from expanding ``|T^R|^2 / |u|^2 = 1 - 2\gamma\,\mathrm{Im}\,\Sigma^R + \cdots``.
#
# ## Dilute T-matrix, optical theorem, and t^(3/8) hydrodynamics (SM Secs. I.4 and II)
#
# In 3D after vacuum renormalization with purely dissipative scattering length ``a = -i a''``
# (``a' = 0``), the on-shell ``T``-matrix depends only on the relative momentum
# ``k = |\mathbf{p} - \mathbf{q}| / 2``:
#
# ```math
# \mathcal{T}(k) = \frac{4\pi}{a^{-1} + i k} = \frac{4\pi i}{1/a'' + k}.
# ```
#
# Because both elastic and inelastic channels share ``|\mathcal{T}(k)|^2``, the ratio of
# elastic to inelastic cross sections is fixed by the optical theorem to
# ``\sigma_{\mathrm{el}} / \sigma_{\mathrm{in}} = k a''``:

T_sq(k, a_im) = (4 * pi)^2 / (1 / a_im + k)^2
σ_el(k, a_im) = T_sq(k, a_im) / (4 * pi)
σ_in(k, a_im) = (1 / a_im) * T_sq(k, a_im) / (4 * pi * k)

k_test, a_im_strong = 1.0, 10.0
(
    ratio=σ_el(k_test, a_im_strong) / σ_in(k_test, a_im_strong),
    optical_theorem=k_test * a_im_strong,
)

# In the strong-dissipation hydrodynamic regime (``a'' / \lambda_T \gg 1``), SM Eq. (S106)
# and Sec. II.1 give the self-similar decay and heating laws
# ``n(t) \propto (1 + t / t_0)^{-3/4}`` and ``T(t) \propto (1 + t / t_0)^{1/4}``, while
# the unitary relaxation time satisfies ``\tau_\eta = \tau_u / (z T)`` with
# ``\tau_u = 15\pi / (16\sqrt{2})`` and ``z \propto n / T^{3/2}``. Consequently the shear
# viscosity ``\eta = n T \tau_\eta \propto T^{3/2}`` and thermal conductivity
# ``\kappa \propto T^{3/2}`` both grow with the universal exponent ``\frac{3}{2} \times \frac{1}{4} = \frac{3}{8}``:

τ_u = 15 * pi / (16 * sqrt(2))
# Verify the scaling exponent of η(t) ∝ n(t) * T(t) / (z(t) * T(t)) ∝ T(t)^(3/2)
n_rel(s) = (1 + s)^(-3 / 4)
T_rel(s) = (1 + s)^(1 / 4)
z_rel(s) = n_rel(s) / T_rel(s)^(3 / 2)
η_rel(s) = n_rel(s) * T_rel(s) * (τ_u / (z_rel(s) * T_rel(s)))

s1, s2 = 1e4, 1e6
measured_exponent = log(η_rel(s2) / η_rel(s1)) / log((1 + s2) / (1 + s1))
(measured_exponent=round(measured_exponent; digits=6), exact=3 / 8)
