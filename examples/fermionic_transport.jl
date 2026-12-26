# # [Fermionic p-wave scattering and two-body loss](@id fermionic-transport-example)
#
# For identical spinless fermions, Pauli exclusion forbids local s-wave contact
# interactions because ``\psi^2 = 0``. The leading two-body interaction must carry at least
# one spatial derivative,
#
# ```math
# P_x = \psi\,\partial_x\psi,
# ```
#
# defining a p-wave channel that supports both coherent elastic scattering and Markovian
# two-body loss [LarkinOvchinnikov1975, Gerbino2025](@cite). In this example we derive the
# p-wave loss and scattering collision kernels from the Larkin–Ovchinnikov Keldysh action,
# inspect how coordinate derivatives lower into odd-wave momentum polynomials, and show how
# causal pinch blockers are handled explicitly at second order in two-body loss.

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Regularisation

# ## Microscopic p-wave Keldysh action
#
# Declare a fermionic field ``\psi`` and extract its Larkin–Ovchinnikov components
# ``(\psi_1, \psi_2)`` and conjugates ``(\bar\psi_1, \bar\psi_2)``. Unlike bosons,
# fermions use an asymmetric rotation between forward and backward branches so that the
# retarded/advanced/Keldysh Green's function matrix keeps the same triangular causal form.

@qfields ψ::Fermion
ψ1, ψ2 = ψ[One], ψ[Two]
bψ1, bψ2 = bar(ψ1), bar(ψ2)

# We apply the spatial derivative `partial(..., :x)` to the fundamental fields before
# forming the forward and backward contour combinations ``\psi_\pm`` so that linearity of
# ``\partial_x`` stays explicit throughout contraction:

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

# Just as in the bosonic case, the Markovian two-body loss vertex carries `Plus` and
# `Minus` Trotter regulators on its equal-time jump insertions:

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
L = Lg + Lγ;

# ## First-order p-wave loss kernel
#
# Compile the first-order dissipative propagator (`O = 1`, `E = 3`) directly into its
# Boltzmann loss kernel:

Gγp = DressedPropagator(Lγ, Val(1), Val(3))
Cγp = collision_kernel(Gγp)
Cγp

# The relative-momentum factor ``(k_x - q_x)^2`` emerges automatically from the spatial
# derivatives and Grassmann Wick signs,
#
# ```math
# C_n^{(\gamma_p)}(k) = -\gamma_p \int_q (k_x - q_x)^2\, n_k n_q.
# ```
#
# Notice that the loss kernel vanishes identically at ``k_x = q_x``, enforcing Pauli
# exclusion for identical spinless fermions colliding with zero relative momentum.
#
# ## Seeing derivatives lower into momentum polynomials
#
# Unpacking the compiler shows where the momentum factor appears. Already after
# `fourier_transform` and `SelfEnergy`, coordinate derivatives have lowered into exact
# polynomials in the external momentum ``k_x`` and loop momentum ``q_x``:

ΣF = SelfEnergy(fourier_transform(Gγp))
ΣF

# Passing `ΣF` through Wigner lowering, Kadanoff–Baym substitution, and causal frequency
# integration removes the Trotter regulator and isolates the odd-wave distribution factor:

ΣW = wigner_transform(ΣF; gradient_order=Val(0))
R = KC.reduce_frequencies(
    KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW)))
)
R

# Finally, substituting the fermionic relation ``F = 1 - 2n`` and quotienting dummy loop
# momenta reproduces the compiled kernel `Cγp` identically:

Cγp_explicit = collision_kernel(KC.quotient_momenta(KC.reduce_occupations(R)))
Cγp == Cγp_explicit

# ## Second-order coherent p-wave scattering
#
# At second order in the coherent p-wave coupling ``g_p`` (`O = 2`, `E = 5`), every
# internal frequency integral resolves cleanly with no causal pinch obstructions:

Ggp2 = DressedPropagator(Lg, Val(2), Val(5))
Cgp2 = collision_kernel(Ggp2)
Cgp2

# Reading off the canonical output recovers the Pauli-blocked p-wave Boltzmann collision
# integral,
#
# ```math
# C_n^{(g_p^2)} = \frac{g_p^2}{8}(k_x - p_x)^2(q_x - r_x)^2
# \left[(1 - n_k)(1 - n_p)n_q n_r - n_k n_p(1 - n_q)(1 - n_r)\right]\delta(\Delta E),
# ```
#
# where the bosonic enhancement factors ``(1 + n)`` of the previous example have flipped to
# fermionic Pauli-blocking factors ``(1 - n)`` automatically.
#
# ## Causal pinches at second order in two-body loss
#
# Expanding the dissipative vertex `Lγ` (or the combined action `L = Lg + Lγ`) to second
# order introduces diagrams with repeated equal-time Lindblad insertions. In frequency
# space, some of these terms develop causal pinch singularities where two poles sit on
# opposite sides of the contour at the same frequency. Because `collision_kernel` refuses
# to drop unresolved pinches silently, we stop at `reduce_frequencies` and extract the
# regular on-shell branch explicitly with `resolved_only`:

G_loss2 = DressedPropagator(Lγ, Val(2), Val(5))
ΣW_loss2 = wigner_transform(SelfEnergy(fourier_transform(G_loss2)); gradient_order=Val(0))
R_loss2 = KC.reduce_frequencies(
    KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_loss2)))
)
C_loss2_reg = collision_kernel(KC.resolved_only(R_loss2))
C_loss2_reg

# Just as in the bosonic lossy fluid, this regular ``\gamma_p^2`` branch carries the
# p-wave analogue of loss-induced elastic scattering and perturbative quantum Zeno
# suppression, now weighted by the odd-wave factor ``(k_x - p_x)^2(q_x - r_x)^2`` and
# fermionic Pauli blocking.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
