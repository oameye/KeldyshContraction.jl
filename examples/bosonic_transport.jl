# # [Bosonic scattering and two-body loss](@id bosonic-transport-example)
#
# Consider one complex bosonic field with coherent contact scattering and Markovian
# two-body loss [Sieberer2016, Thompson2023, Gerbino2025](@cite). We first compile the
# physical collision kernel directly, unpack the exact compiler stages, and finally show
# linear-response projection and finite-width Lorentzian evaluation.

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Regularisation

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]

# ## Microscopic interaction
#
# For the coherent contact interaction we use the standard bosonic RAK vertex, keeping
# the coupling outside the field polynomial:

elastic = -(
    (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
)

# The dissipative two-body loss vertex retains its finite Trotter ordering
# [Thompson2023](@cite). The `Plus` and `Minus` regulators distinguish the two sides of
# an equal-time contraction until causal frequency reduction removes the regulator
# structurally:

plus = Regularisation.Plus
minus = Regularisation.Minus
loss =
    (1 // 2) *
    im *
    (
        bar(c) * bar(q) * (c(minus)^2 + q(minus)^2) -
        c(plus) * q(plus) * (bar(c)^2 + bar(q)^2) +
        2 * bar(c) * bar(q) * (c(plus) * q(plus) + c(minus) * q(minus))
    )

Lg = InteractionLagrangian(elastic, :g)
Lγ = InteractionLagrangian(loss, :γ)
L = Lg + Lγ

# ## First-order two-body loss kernel
#
# For the first-order loss problem, the direct workflow constructs the dressed propagator
# and compiles it with `collision_kernel`:

Gγ = DressedPropagator(Lγ, Val(1), Val(3))
Cγ = collision_kernel(Gγ)
Cγ

# In this normalization the first-order loss kernel is
#
# ```math
# C_n^{(\gamma)}(k) = -4\gamma \int_q n_k n_q.
# ```
#
# ## Step-by-step derivation
#
# To inspect each physical approximation along the compiler chain, unpack
# `collision_kernel(Gγ)` stage by stage.
#
# First, `fourier_transform` solves momentum conservation symbolically, and `SelfEnergy`
# amputates external legs and removes reducible diagrams:

GF = fourier_transform(Gγ)
ΣF = SelfEnergy(GF)
ΣF

# Next, `wigner_transform` at zeroth gradient order separates centre and relative
# coordinates, `kinetic_expression` substitutes ``G^K = -iFA``, and `off_shell_collision`
# assembles the Kadanoff–Baym combination ``I_{\mathrm{coll}} = i\Sigma^K - F_k A_\Sigma``:

ΣW = wigner_transform(ΣF; gradient_order=Val(0))
KΣ = KC.kinetic_expression(ΣW)
I = KC.off_shell_collision(KΣ)
I

# Separating retarded and advanced propagators into spectral (``A``) and dispersive
# (``D``) pieces prepares exact internal-frequency integration:

SD = KC.spectral_dispersive(I)
R = KC.reduce_frequencies(SD)
R

# Finally, converting ``F = 1 + 2n`` and quotienting equivalent dummy-loop relabelings
# reproduces the exact same `CollisionKernel`:

N = KC.reduce_occupations(R)
Q = KC.quotient_momenta(N)
Cγ_explicit = collision_kernel(Q)
Cγ == Cγ_explicit

# ## Second-order coherent scattering
#
# At second order in the coherent coupling `g`, two quartic vertices and the external
# two-point legs yield five propagator edges:

Gg2 = DressedPropagator(Lg, Val(2), Val(5))
Cg2 = collision_kernel(Gg2)
Cg2

# After symmetrizing under exchange of loop momenta, this is the Bose-enhanced Boltzmann
# scattering integral,
#
# ```math
# C_n^{(g^2)}(k) \propto
# 2\left[(1 + n_k)(1 + n_p)n_q n_r - n_k n_p(1 + n_q)(1 + n_r)\right]\delta(\Delta E).
# ```
#
# ## Linear response and finite-width broadening
#
# Any compiled collision kernel can be linearized around a background occupation state
# and projected onto moments or finite-dimensional matrices:

bg = KC.OccupationBackground(1.0)
lin_bg = KC.linearize(Cg2, bg)
num_proj = KC.project(Cg2, KC.NumberMoment())
K_mat = KC.project(
    lin_bg, (:n,), (:n,), (mode, atom) -> 1.0, (mode, sector, atom, resp) -> real(resp)
)
KC.matrix(K_mat)

# To broaden quasiparticle lines analytically instead of taking the sharp-shell limit,
# branch off `spectral_dispersive` into the Lorentzian finite-width backend:

ΣW_g2 = wigner_transform(SelfEnergy(fourier_transform(Gg2)); gradient_order=Val(0))
sd_g2 = KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_g2)))
fw = KC.reduce_frequencies(sd_g2, KC.LorentzianSpectralModel)

model = KC.LorentzianSpectralModel(KC.LorentzianSpectralData(1.0, 0.25, 1.0), fw)
ev_ext = KC.evaluate(fw, model, KC.IntegrateExternal())

# Self-consistent linearization propagates both occupation variations and line-resolved
# spectral variations ``(\delta E, \delta\Gamma, \delta Z)``:

lin_fw = KC.linearize(
    fw, model, bg, (atom, line) -> (0.0, 0.1, 0.0), KC.IntegrateExternal()
)
(length(KC.component(lin_fw, :occupation)), length(KC.component(lin_fw, :spectral)))
