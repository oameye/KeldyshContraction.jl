# # [Bosonic scattering and two-body loss](@id bosonic-transport-example)
#
# A dilute gas of complex bosons subject to coherent contact scattering and Markovian
# two-body loss is the standard starting point for open quantum kinetic theory
# [Sieberer2016, Thompson2023, Gerbino2025](@cite). In this example we derive its Boltzmann
# collision kernels directly from the microscopic Hamiltonian and Lindblad jump operator,
# inspect the momentum-space self-energy, and compute relaxation rates from the linear
# response of the collision integral, symbolically and on a momentum grid.

using KeldyshContraction
using KeldyshContraction: EnergyMoment, MomentumGrid, NumberMoment, linearize, project

# ## Microscopic Keldysh action
#
# Declare a complex bosonic field ``\phi`` and couplings ``(g, \gamma)``. Coherent s-wave
# contact scattering ``L_g = -\frac{g}{2}\bar\phi^2\phi^2`` rotates automatically into the
# symmetric RAK Keldysh basis via `keldysh_action`, while Markovian two-body loss with jump
# operator ``L = \phi^2`` builds the Trotter-regulated Keldysh action via `lindblad_action`
# [Thompson2023](@cite):

@qfields ϕ::Boson
@params g γ

Sg = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)
Sγ = lindblad_action(ϕ^2 => γ)
S_full = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2; jump_ops=[ϕ^2 => γ])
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
# ## Linear response
#
# Relaxation rates come from projecting the linear response of the collision integral onto
# moments. The number moment of `Cg2` vanishes identically, since elastic
# ``2 \leftrightarrow 2`` scattering conserves the particle number at every dispersion:

iszero(project(Cg2, NumberMoment()))

# Two-body loss does not. Around a uniform occupation ``n_0 = 1`` the density relaxes at the
# rate ``-8\gamma``:

matrix(project(linearize(Cγ, 1), (NumberMoment(),)))

# ## Numbers on a momentum grid
#
# `compile` evaluates the collision integral on a grid. Scattering conserves energy, so its
# domain needs the half width `OnShell(η)` of the energy conservation. Loss needs no such rule.
# For loss alone ``dN/dt = -4\gamma N^2``:

grid = MomentumGrid(range(-5, 5; length=41))
D = Domain(grid, OnShell(0.2))
n = [0.8exp(-k[1]^2) for k in grid.points]
loss = compile(Cγ, D; params=(γ=0.1,))(n)
integrate(loss, D) / (-4 * 0.1 * integrate(n, D)^2)

# A line is a `Quasiparticle(ε)`. With both processes, the response around the thermal
# occupation acts on the number and the energy. The elastic part conserves both, up to the
# width of the shell:

C = Cg2 + Cγ
lines = (ϕ => Quasiparticle(k -> k^2 / 2),)
modes = (NumberMoment(), EnergyMoment())
matrix(project(linearize(C, n), modes), D; lines, params=(g=0.5, γ=0.1))

# Interactions and loss broaden the lines themselves. Give them a half width instead, and the
# widths of the four lines of a process add up to the width of its energy conservation:

broad = (ϕ => Quasiparticle(k -> k^2 / 2; width=0.05),)
rate = compile(Cg2, Domain(grid); lines=broad, params=(g=0.5,))(n)
rate ≈ compile(Cg2, D; lines, params=(g=0.5,))(n)

# ## References
#
# ```@bibliography
# Canonical = false
# ```
