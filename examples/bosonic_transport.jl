# # [Bosonic scattering and two-body loss](@id bosonic-transport-example)
#
# A dilute gas of complex bosons subject to coherent contact scattering and Markovian
# two-body loss is the standard starting point for open quantum kinetic theory
# [Sieberer2016, Thompson2023, Gerbino2025](@cite). In this example we derive its Boltzmann
# collision kernels directly from the microscopic Hamiltonian and Lindblad jump operator,
# inspect the momentum-space self-energy, and extend the strict-quasiparticle result to
# linear-response matrices and finite-width Lorentzian spectral functions.

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Lorentzian

# ## Microscopic Keldysh action
#
# Declare a complex bosonic field ``\phi`` and couplings ``(g, \gamma)``. Coherent s-wave
# contact scattering ``H_g = \frac{g}{2}\bar\phi^2\phi^2`` rotates automatically into the
# symmetric RAK Keldysh basis via `coherent_action`, while Markovian two-body loss with jump
# operator ``L = \phi^2`` builds the Trotter-regulated Keldysh action via `lindblad_action`
# [Thompson2023](@cite):

@qfields ϕ::Boson
@params g γ

Sg = coherent_action((g // 2) * bar(ϕ)^2 * ϕ^2)
Sγ = lindblad_action(ϕ^2, γ)
S_full = contour_action((g // 2) * bar(ϕ)^2 * ϕ^2; jump_ops=[(γ, ϕ^2)])
S_full == Sg + Sγ

# ## First-order two-body loss kernel
#
# Passing `Sγ` straight to `collision_kernel` at first order compiles the leading Markovian
# two-body loss kernel while cancelling the regulator-dependent vacuum tadpole
# structurally:

Cγ = collision_kernel(Sγ, 1)
Cγ

# The compiler returns the exact two-body loss rate,
#
# ```math
# C_n^{(\gamma)}(k) = -4\gamma \int_q n_k n_q.
# ```
#
# Inspecting the momentum-space one-loop self-energy directly via `self_energy(Sγ, 1)` shows
# the retarded, advanced, and Keldysh components before frequency reduction:

Σγ = self_energy(Sγ, 1)
Σγ

# ## Second-order coherent scattering
#
# Conservative contact scattering does not dissipate energy at first order (the one-loop
# Hartree–Fock tadpole is purely real and shifts only the dispersion). Genuine
# ``2 \leftrightarrow 2`` collisions enter at second order (`order = 2`):

Cg2 = collision_kernel(Sg, 2)
Cg2

# Grouping incoming and outgoing channels reproduces the Bose-enhanced Boltzmann scattering
# integral,
#
# ```math
# C_n^{(g^2)}(k) \propto
# 2\left[(1 + n_k)(1 + n_p)n_q n_r - n_k n_p(1 + n_q)(1 + n_r)\right]\delta(\Delta E).
# ```
#
# ## Linear response and finite-width broadening
#
# Transport coefficients and collective-mode damping rates come from linearizing the
# collision integral around a background distribution ``n_0``. Under the open
# `BackgroundStyle` trait, plain numbers work directly without wrapper structs. Linearizing
# `Cg2` around a uniform occupation `1.0` and projecting onto the density mode `:n` via the
# Galerkin pair shorthand confirms particle-number conservation:

lin_bg = linearize(Cg2, 1.0)
K_mat = project(lin_bg, (:n => Returns(1.0),))
KC.matrix(K_mat)

# Notice that the matrix entry vanishes identically: elastic ``2 \leftrightarrow 2``
# scattering conserves particle number, so a uniform shift of the distribution lies in the
# zero-mode kernel of the linearized collision operator. By contrast, linearizing the
# two-body loss kernel `Cγ` around `n_0 = 1.0` yields the nonzero density relaxation rate
# ``-8\gamma``:

KC.matrix(project(linearize(Cγ, 1.0), (:n => Returns(1.0),)))

# Finally, strong interactions or dissipation broaden quasiparticle spectral functions from
# sharp Dirac deltas into finite-width Lorentzians of width ``\Gamma``. Pass
# `spectral=Lorentzian` to `collision_kernel`, evaluate analytically with
# `Lorentzian(1.0, 0.25)` (integrating the external frequency by default via `ω=nothing`),
# and linearize self-consistently with a spectral-response callback
# `(atom, line) -> (δE, δΓ, δZ)`:

fw = collision_kernel(Sg, 2; spectral=Lorentzian)
lor = Lorentzian(1.0, 0.25)
ev_ext = evaluate(fw, lor)
lin_fw = linearize(fw, lor, 1.0; response=(_atom, _line) -> (0.0, 0.1, 0.0))
(
    occupation_sectors=length(KC.component(lin_fw, :occupation)),
    spectral_sectors=length(KC.component(lin_fw, :spectral)),
)

# Both the explicit occupation response and the induced spectral-width response remain
# accessible separately via `component(lin_fw, :occupation)` and
# `component(lin_fw, :spectral)` (or combined via `:total`), ready for downstream
# transport projections once any repeated-line offset sectors are resolved.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
