# # [Fermionic p-wave scattering and two-body loss](@id fermionic-transport-example)
#
# For identical spinless fermions, Pauli exclusion eliminates local s-wave contact
# interactions. The minimal odd-wave channel carries one spatial derivative,
#
# ```math
# P_x = \psi\,\partial_x\psi,
# ```
#
# combining coherent p-wave scattering with Markovian two-body loss
# [LarkinOvchinnikov1975, Gerbino2025](@cite).

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Regularisation

@qfields ψ::Fermion
ψ1, ψ2 = ψ[One], ψ[Two]
bψ1, bψ2 = bar(ψ1), bar(ψ2)

# ## Microscopic p-wave processes
#
# Fermions use the asymmetric Larkin–Ovchinnikov rotation. Derivatives act on the
# fundamental fields before forming the forward/backward branch sums so linearity of
# ``\partial_x`` stays explicit:

ψplus = ψ1 + ψ2
∂ψplus = partial(ψ1, :x) + partial(ψ2, :x)
ψminus = ψ1 - ψ2
∂ψminus = partial(ψ1, :x) - partial(ψ2, :x)

bψplus = bψ1 + bψ2
∂bψplus = partial(bψ1, :x) + partial(bψ2, :x)
bψminus = bψ2 - bψ1
∂bψminus = partial(bψ2, :x) - partial(bψ1, :x)

Pplus = ψplus * ∂ψplus
Pminus = ψminus * ∂ψminus
Pplus_dagger = ∂bψplus * bψplus
Pminus_dagger = ∂bψminus * bψminus

elastic = -(1 // 8) * (Pplus_dagger * Pplus - Pminus_dagger * Pminus)

# The dissipative vertex retains its finite-Trotter contour ordering:

plus = Regularisation.Plus
minus = Regularisation.Minus

ψplus_minus = ψ1(minus) + ψ2(minus)
∂ψplus_minus = partial(ψ1(minus), :x) + partial(ψ2(minus), :x)
ψplus_plus = ψ1(plus) + ψ2(plus)
∂ψplus_plus = partial(ψ1(plus), :x) + partial(ψ2(plus), :x)
ψminus_plus = ψ1(plus) - ψ2(plus)
∂ψminus_plus = partial(ψ1(plus), :x) - partial(ψ2(plus), :x)

Pplus_minus = ψplus_minus * ∂ψplus_minus
Pplus_plus = ψplus_plus * ∂ψplus_plus
Pminus_plus = ψminus_plus * ∂ψminus_plus

loss =
    (1 // 8) *
    im *
    (
        (Pplus_dagger - Pminus_dagger) * Pplus_minus -
        (Pplus_plus - Pminus_plus) * Pminus_dagger
    )

Lg = InteractionLagrangian(elastic, :gp)
Lγ = InteractionLagrangian(loss, :γp)
L = Lg + Lγ

# ## First-order p-wave loss kernel
#
# Compiling the first-order loss propagator produces the odd-wave loss kernel directly:

Gγp = DressedPropagator(Lγ, Val(1), Val(3))
Cγp = collision_kernel(Gγp)
Cγp

# The relative-momentum factor ``(k_x - q_x)^2`` emerges automatically from the
# derivative vertices and Grassmann Wick signs,
#
# ```math
# C_n^{(\gamma_p)}(k) = -\gamma_p \int_q (k_x - q_x)^2\, n_k n_q.
# ```
#
# ## Unpacking the derivative-to-momentum reduction
#
# Following the stages explicitly shows how `fourier_transform` lowers coordinate
# derivatives into exact odd-wave momentum polynomials before Wigner and causal
# reduction:

GF = fourier_transform(Gγp)
ΣF = SelfEnergy(GF)
ΣW = wigner_transform(ΣF; gradient_order=Val(0))
KΣ = KC.kinetic_expression(ΣW)
I = KC.off_shell_collision(KΣ)
SD = KC.spectral_dispersive(I)
R = KC.reduce_frequencies(SD)
N = KC.reduce_occupations(R)
Q = KC.quotient_momenta(N)
Cγp_explicit = collision_kernel(Q)
Cγp == Cγp_explicit

# ## Second-order coherent p-wave scattering
#
# At second order in the coherent p-wave coupling `gp`, canonical frequency and loop
# reduction produces nine regular shell sectors with no causal pinch blockers:

Ggp2 = DressedPropagator(Lg, Val(2), Val(5))
Cgp2 = collision_kernel(Ggp2)
Cgp2

# The certified shell contribution reproduces the Pauli-blocked p-wave Boltzmann kernel:
#
# ```math
# C_n^{(g_p^2)} = \frac{g_p^2}{8}(k_x - p_x)^2(q_x - r_x)^2
# \left[(1 - n_k)(1 - n_p)n_q n_r - n_k n_p(1 - n_q)(1 - n_r)\right]\delta(\Delta E).
# ```
#
# ## Handling blocked sectors explicitly
#
# Expanding the combined action `L = Lg + Lγ` to second order generates `g_p \gamma_p`
# (purely dispersive principal-value regular branch plus 30 pinch blockers) and
# `\gamma_p^2` (nine regular shell sectors plus 84 pinch blockers). Because
# `collision_kernel` never silently drops causal pinches, stop at `reduce_frequencies`
# and call `resolved_only` explicitly when retaining only the regular branch:

G_loss2 = DressedPropagator(Lγ, Val(2), Val(5))
ΣW_loss2 = wigner_transform(SelfEnergy(fourier_transform(G_loss2)); gradient_order=Val(0))
R_loss2 = KC.reduce_frequencies(
    KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_loss2)))
)
C_loss2_reg = collision_kernel(KC.resolved_only(R_loss2))
length(C_loss2_reg)
