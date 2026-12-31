# # [Matsubara initial correlations and gradient expansion](@id matsubara-inhomogeneous-example)
#
# Standard homogeneous Boltzmann kinetics relies on two simplifying idealizations: the
# initial preparation time is sent to ``t_0 \to -\infty`` (erasing initial correlations),
# and the system is taken to be spatially uniform (dropping Wigner phase-space gradients).
# When either assumption breaks down, the Kadanoff–Baym equations acquire structured
# corrections [KadanoffBaym1962, Danielewicz1984, Botermans1990, Stefanucci2013](@cite):
#
# 1. A finite initial time ``t_0 = 0`` appends an imaginary-time Matsubara leg to the
#    Schwinger–Keldysh contour, adding an initial-correlation memory integral to every
#    contour convolution.
# 2. Spatial inhomogeneity introduces first-order Moyal Poisson brackets on the left-hand
#    side of the kinetic equation, where the naive Vlasov drift fails to preserve off-shell
#    equilibrium unless paired with the Botermans–Malfliet backflow term.
#
# In this example we relax each assumption in turn and verify both exact identities
# numerically with `KonstantinovPerelContour`, `ContourGrid`, `thermal_propagator`,
# `restrict_contour`, `langreth_convolution`, and `WignerJet` arithmetic.

using KeldyshContraction
using KeldyshContraction:
    ContourGrid,
    KeldyshContour,
    KonstantinovPerelContour,
    RightMixing,
    WignerJet,
    component,
    kadanoff_baym_lhs,
    langreth_convolution,
    restrict_contour,
    thermal_propagator
using LinearAlgebra: norm

# ## Thermal initial state on the Konstantinov–Perel contour
#
# Prepare a single fermionic mode of energy ``\omega_0`` in thermal equilibrium at inverse
# temperature ``\beta`` and initial time ``t_0 = 0``. On the three-branch
# Konstantinov–Perel contour ``\mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M``, the
# contour-ordered Green's function decomposes into seven Keldysh–Matsubara components:
# ``G^R``, ``G^A``, ``G^<``, ``G^>`` on the real-time branches, ``G^M`` on the vertical
# imaginary-time track ``[0, \beta]``, and the mixed real/imaginary components
# ``G^\rceil(t, \tau)`` and ``G^\lceil(\tau, t)`` [Stefanucci2013](@cite).
#
# Construct a `ContourGrid` on `KonstantinovPerelContour(β)` and build the exact free
# thermal propagator with `thermal_propagator`:

β = 1.5
ω0 = 1.2
nt, nτ = 21, 21
dt = 0.08
kp = KonstantinovPerelContour(β)
grid_kp = ContourGrid(kp; nt=nt, dt=dt, nτ=nτ)
G_blk = thermal_propagator(grid_kp, Fermion; energy=ω0)

# Because the mode starts in fermionic thermal equilibrium, the Kubo–Martin–Schwinger (KMS)
# condition ties the two ends of the vertical track to the two real-time orderings:
# ``G^\rceil(t, 0) = G^<(t, 0)`` and ``G^\rceil(t, \beta) = -G^>(t, 0)``:

Grm = component(G_blk, RightMixing)
Gless, Ggtr = component(G_blk, Lesser), component(G_blk, Greater)
(start_ratio=Grm[1, 1] / Gless[1, 1], end_ratio=Grm[1, end] / Ggtr[1, 1])

# ## Generalized Langreth convolution and initial-correlation memory
#
# In the Kadanoff–Baym equations, self-energy convolutions ``C = A \circ_{\mathcal{C}} B``
# integrate over the entire three-branch contour using fourth-order Gregory quadrature. On
# `KonstantinovPerelContour(β)`, `langreth_convolution` adds the vertical-leg memory term
# to the lesser component:
#
# ```math
# C^<(t, t') =
# \int_0^t d\bar t\, A^R(t, \bar t)\,B^<(\bar t, t')
# + \int_0^{t'} d\bar t\, A^<(t, \bar t)\,B^A(\bar t, t')
# - i \int_0^\beta d\tau\, A^\rceil(t, \tau)\,B^\lceil(\tau, t').
# ```
#
# To isolate that initial-correlation memory integral directly, evaluate
# ``C = G \circ_{\mathcal{C}} G`` on the full three-branch contour and subtract the
# asymptotic ``t_0 \to -\infty`` limit obtained by restricting the contour to
# `KeldyshContour()` with `restrict_contour`:

C_full = langreth_convolution(G_blk, G_blk, grid_kp)

grid_kel = ContourGrid(KeldyshContour(); nt=nt, dt=dt)
G_kel = restrict_contour(G_blk, KeldyshContour())
C_asym = langreth_convolution(G_kel, G_kel, grid_kel)

memory_term = component(C_full, Lesser) - component(C_asym, Lesser)
exact_memory_diag =
    -im * β * (im * (1 / (exp(β * ω0) + 1))) * (-im * (1 - 1 / (exp(β * ω0) + 1)))
(memory_norm=norm(memory_term), diag_t0_error=abs(memory_term[1, 1] - exact_memory_diag))

# The difference is order unity (`memory_norm > 0`), showing that finite-``t_0`` memory is
# not negligible at early times, and matches the exact analytic vertical-leg integral
# ``-i \int_0^\beta d\tau\,G^\rceil(0, \tau)\,G^\lceil(\tau, 0)`` to high precision under
# fourth-order Gregory quadrature.
#
# ## Spatial gradients and Botermans–Malfliet equilibrium cancellation
#
# Now relax the second idealization (spatial homogeneity) and examine the first-order
# Wigner gradient expansion of the Kadanoff–Baym left-hand side
# [KadanoffBaym1962, Botermans1990](@cite). For an off-shell retarded propagator obeying
# the Wigner Dyson equation ``G^R = (M + i\Gamma / 2)^{-1}`` with
# ``M = G_0^{-1} - \mathrm{Re}\,\Sigma^R`` and spectral width ``\Gamma = A_\Sigma``,
# consider an inhomogeneous off-shell equilibrium with spatially varying ``M(X, p)`` and
# ``\Gamma(X, p)`` but constant distribution ``F_0``, so that ``G^K = -i F_0 (-2\,\mathrm{Im}\,G^R)``
# and ``\Sigma^K = -i F_0 \Gamma``.
#
# Because `WignerJet` implements full jet arithmetic (`+`, `-`, `*`, `/`, `inv`, `real`,
# `imag`, `conj`), inverting `M + (im / 2) * Γ` propagates all phase-space derivatives
# automatically without manual chain-rule differentiation:

M = WignerJet(1.3, (0.4, -0.2), (0.5, 0.1))
Σ_re = WignerJet(0.2, (0.1, 0.05), (-0.03, 0.07))
Γ = WignerJet(0.6, (-0.1, 0.3), (0.2, -0.15))
F0 = 1.7

GR_jet = inv(M + (im / 2) * Γ)
G_K = (-im * F0) * (-2 * imag(GR_jet))
Σ_K = (-im * F0) * Γ
G_re = real(GR_jet)
G0_inv = M + Σ_re

# Compare the naive Vlasov-only Moyal commutator against the complete Kadanoff–Baym
# gradient left-hand side `kadanoff_baym_lhs`:

vlasov_only =
    -im * (
        (moyal_star(G0_inv, G_K) - moyal_star(G_K, G0_inv)) -
        (moyal_star(Σ_re, G_K) - moyal_star(G_K, Σ_re))
    )
full_kb_lhs = kadanoff_baym_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re)
(vlasov_only=vlasov_only, full_kb_lhs=full_kb_lhs, cancellation_error=abs(full_kb_lhs))

# While `vlasov_only` leaves a spurious nonzero drift, including the Botermans–Malfliet
# backflow term cancels it to floating-point roundoff (``\sim 10^{-16}``), confirming that
# off-shell equilibrium is an exact stationary solution of the gradient-expanded
# Kadanoff–Baym equation.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
