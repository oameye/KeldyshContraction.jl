# # [Bosonic scattering and two-body loss](@id bosonic-transport-example)
#
# A dilute gas of complex bosons subject to coherent contact scattering and Markovian
# two-body loss is the standard starting point for open quantum kinetic theory
# [Sieberer2016, Thompson2023, Gerbino2025](@cite). In this example we derive its Boltzmann
# collision kernels from the Schwinger–Keldysh action, unpack each stage of the kinetic
# compiler to see how causal regularization and frequency integration work, and extend the
# strict-quasiparticle result to linear-response matrices and finite-width Lorentzian
# spectral functions.

using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction: Regularisation

# ## Microscopic Keldysh action
#
# Declare a complex bosonic field ``\phi`` and extract its classical and quantum components
# ``(\phi_c, \phi_q)`` in the standard RAK basis.

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]

# Coherent s-wave contact scattering ``-\frac{g}{2}\int(|\phi_+|^4 - |\phi_-|^4)`` rotates
# into a symmetric polynomial coupling three classical and one quantum field (and vice
# versa). Keeping the coupling symbol `:g` outside the polynomial lets the diagram engine
# track perturbation order cleanly:

elastic = -(
    (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
)

# Markovian two-body loss requires more care. On the contour, equal-time contractions of
# Lindblad jump operators are ambiguous unless the microscopic Trotter ordering is preserved
# [Thompson2023](@cite). Tagging fields with `Regularisation.Plus` and
# `Regularisation.Minus` separates the two sides of an equal-time jump so that vacuum
# tadpoles cancel structurally during causal frequency integration:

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
L = Lg + Lγ;

# ## First-order two-body loss kernel
#
# To obtain the leading two-body loss rate, construct the first-order dressed propagator
# (`O = 1` vertex, `E = 3` propagator lines: two external legs and one internal loop) and
# pass it straight to `collision_kernel`:

Gγ = DressedPropagator(Lγ, Val(1), Val(3))
Cγ = collision_kernel(Gγ)
Cγ

# The compiler automatically cancels the regulator-dependent vacuum shift and returns the
# familiar two-body loss kernel,
#
# ```math
# C_n^{(\gamma)}(k) = -4\gamma \int_q n_k n_q.
# ```
#
# ## Unpacking the kinetic compiler
#
# Calling `collision_kernel(Gγ)` executes a sequence of explicit physical reductions. Walking
# through those stages one by one shows what happens to the diagrams and to the Trotter
# regulator along the way.
#
# First, `fourier_transform` assigns loop momenta and solves momentum conservation at every
# vertex, and `SelfEnergy` amputates the two external legs:

GF = fourier_transform(Gγ)
ΣF = SelfEnergy(GF)
ΣF

# Next, `wigner_transform` at zeroth gradient order passes to homogeneous Wigner coordinates,
# `kinetic_expression` substitutes the Kadanoff–Baym ansatz ``G^K = -i F A``, and
# `off_shell_collision` forms the collision combination
# ``I_{\mathrm{coll}} = i\Sigma^K - F_k A_\Sigma``:

ΣW = wigner_transform(ΣF; gradient_order=Val(0))
KΣ = KC.kinetic_expression(ΣW)
I = KC.off_shell_collision(KΣ)
I

# Notice that the off-shell collision integrand still carries the `Plus` and `Minus`
# regulators on the internal frequency lines. Splitting retarded and advanced propagators
# into spectral (``A``) and dispersive (``D``) parts and integrating over the internal
# frequency collapses those equal-time contour integrals cleanly:

SD = KC.spectral_dispersive(I)
R = KC.reduce_frequencies(SD)
R

# The regulator has disappeared, leaving a pure distribution expression in ``F_k`` and
# ``F_q``. Substituting the bosonic relation ``F = 1 + 2n`` and quotienting equivalent dummy
# momentum relabelings recovers the exact same canonical `CollisionKernel`:

N = KC.reduce_occupations(R)
Q = KC.quotient_momenta(N)
Cγ_explicit = collision_kernel(Q)
Cγ == Cγ_explicit

# ## Second-order coherent scattering
#
# Conservative contact scattering does not dissipate energy at first order (the one-loop
# Hartree–Fock tadpole is purely real and shifts only the dispersion). Genuine
# ``2 \leftrightarrow 2`` collisions enter at second order (`O = 2` vertices, `E = 5`
# propagator lines):

Gg2 = DressedPropagator(Lg, Val(2), Val(5))
Cg2 = collision_kernel(Gg2)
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
# collision integral around a background distribution ``n_0``. Here we linearize `Cg2`
# around a uniform occupation `OccupationBackground(1.0)` and project the resulting linear
# operator onto a single density mode `:n`:

bg = KC.OccupationBackground(1.0)
lin_bg = KC.linearize(Cg2, bg)
K_mat = KC.project(
    lin_bg, (:n,), (:n,), (mode, atom) -> 1.0, (mode, sector, atom, resp) -> real(resp)
)
KC.matrix(K_mat)

# Notice that the matrix entry vanishes identically: elastic ``2 \leftrightarrow 2``
# scattering conserves particle number, so a uniform shift of the distribution lies in the
# zero-mode kernel of the linearized collision operator.
#
# Finally, strong interactions or dissipation broaden quasiparticle spectral functions from
# sharp Dirac deltas into finite-width Lorentzians of width ``\Gamma``. Instead of taking
# the sharp-shell limit after `spectral_dispersive`, pass `LorentzianSpectralModel` to
# `reduce_frequencies` to evaluate the frequency convolutions analytically:

ΣW_g2 = wigner_transform(SelfEnergy(fourier_transform(Gg2)); gradient_order=Val(0))
sd_g2 = KC.spectral_dispersive(KC.off_shell_collision(KC.kinetic_expression(ΣW_g2)))
fw = KC.reduce_frequencies(sd_g2, KC.LorentzianSpectralModel);

# Supplying a concrete Lorentzian line shape ``(E, \Gamma, Z) = (1.0, 0.25, 1.0)`` and
# integrating over the external frequency via `IntegrateExternal()` evaluates the broadened
# collision kernel analytically:

model = KC.LorentzianSpectralModel(KC.LorentzianSpectralData(1.0, 0.25, 1.0), fw)
ev_ext = KC.evaluate(fw, model, KC.IntegrateExternal());

# When the quasiparticle energy, width, and residue themselves shift with the occupation
# state, `linearize` applies the product rule self-consistently, separating the explicit
# occupation variation from the induced spectral response ``(\delta E, \delta\Gamma, \delta Z)``:

lin_fw = KC.linearize(
    fw, model, bg, (atom, line) -> (0.0, 0.1, 0.0), KC.IntegrateExternal()
)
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
