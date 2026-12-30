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
# p-wave loss and scattering collision kernels automatically from the microscopic operator
# ``P_x``, inspect how coordinate derivatives lower into odd-wave momentum polynomials, and
# extract the regular on-shell branch at second order in two-body loss.

using KeldyshContraction
using KeldyshContraction: RegularPinch, evaluate

# ## Microscopic p-wave Keldysh action
#
# Declare a fermionic field ``\psi``, spatial coordinate ``x``, and p-wave couplings
# ``(g_p, \gamma_p)``. Calling `keldysh_action` and `lindblad_action` directly on the
# pair operator ``P_x = \psi(x)\,\partial_x \psi(x)`` automatically performs the
# Larkin–Ovchinnikov rotation, enforces exact Grassmann parity, and attaches Trotter
# time-step shifts (`Plus` / `Minus`) to the dissipative jump insertions:

@qfields ψ::Fermion
@params gp γp
@coords x

P = ψ(x) * partial(ψ(x), x)
Sg = keldysh_action(-(gp // 2) * adjoint(P) * P)
Sγ = lindblad_action(P => γp)
(coherent_terms=length(Sg.terms), dissipative_terms=length(Sγ.terms))

# ## First-order p-wave loss kernel
#
# Compile the first-order dissipative action directly into its Boltzmann loss kernel:

Cγp = collision_kernel(Sγ, 1)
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
# Computing the momentum-space one-loop self-energy `self_energy(Sγ, 1)` lowers every
# coordinate derivative into exact momentum polynomials. Evaluating the retarded self-energy
# at ``(k_x = 3, q_x = 1)`` with unit propagators checks the ``(k_x - q_x)^2`` kinematic
# weight directly:

Σγp = self_energy(Sγ, 1)
unit_G = (R=Returns(1.0), A=Returns(1.0), K=Returns(1.0))
evaluate(
    Σγp[Retarded], ([0.0, 3.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]); G=unit_G, params=(γp=1.0,)
)

# ## Second-order coherent p-wave scattering
#
# At second order in the coherent p-wave coupling ``g_p``, every internal frequency integral
# resolves cleanly with no causal pinch obstructions:

Cgp2 = collision_kernel(Sg, 2)
Cgp2

# Reading off the canonical output recovers the Pauli-blocked p-wave Boltzmann collision
# integral weighted by ``(k_x - p_x)^2(q_x - r_x)^2`` and fermionic Pauli-blocking factors
# ``(1 - n_k)(1 - n_p)n_q n_r - n_k n_p(1 - n_q)(1 - n_r)``.
#
# ## Causal pinches at second order in two-body loss
#
# Expanding the dissipative vertex `Sγ` to second order introduces diagrams with repeated
# equal-time Lindblad insertions whose frequency integrals contain causal pinch
# singularities. Passing `pinch=RegularPinch()` extracts the finite regular on-shell branch
# explicitly:

C_loss2_reg = collision_kernel(Sγ, 2; pinch=RegularPinch())
C_loss2_reg

# Just as in the bosonic lossy fluid, this regular ``\gamma_p^2`` branch carries the
# p-wave analogue of loss-induced elastic scattering and perturbative quantum Zeno
# suppression, now weighted by ``(k_x - p_x)^2(q_x - r_x)^2`` and fermionic Pauli blocking.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
