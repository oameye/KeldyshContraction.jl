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
# numerically with `MatsubaraKeldyshBlock`, `langreth_convolution`, and
# `WignerPhaseSpaceJet`.

using KeldyshContraction
import KeldyshContraction as KC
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
# Discretize the real-time window ``[0, T]`` and the Matsubara track ``[0, \beta]`` and
# assemble the exact free thermal propagator as a `MatsubaraKeldyshBlock`:

β = 1.5
ω0 = 1.2
nt, nτ = 16, 16
dt, dτ = 0.08, β / nτ
ts = [(i - 1) * dt for i in 1:nt]
τs = [(j - 0.5) * dτ for j in 1:nτ]
nF = 1 / (exp(β * ω0) + 1)

GR = [i >= j ? -im * exp(-im * ω0 * (ts[i] - ts[j])) : 0.0im for i in 1:nt, j in 1:nt]
GA = [i <= j ? im * exp(-im * ω0 * (ts[i] - ts[j])) : 0.0im for i in 1:nt, j in 1:nt]
GL = [im * nF * exp(-im * ω0 * (ts[i] - ts[j])) for i in 1:nt, j in 1:nt]
GG = [-im * (1 - nF) * exp(-im * ω0 * (ts[i] - ts[j])) for i in 1:nt, j in 1:nt]
GM = [
    if τs[i] > τs[j]
        -(1 - nF) * exp(-ω0 * (τs[i] - τs[j]))
    else
        nF * exp(-ω0 * (τs[i] - τs[j]))
    end for i in 1:nτ, j in 1:nτ
]
Grm = [im * nF * exp(-im * ω0 * ts[i] + ω0 * τs[j]) for i in 1:nt, j in 1:nτ]
Glm = [-im * (1 - nF) * exp(-ω0 * τs[i] + im * ω0 * ts[j]) for i in 1:nτ, j in 1:nt]

G_blk = KC.MatsubaraKeldyshBlock(
    Fermion;
    retarded=GR,
    advanced=GA,
    lesser=GL,
    greater=GG,
    matsubara=GM,
    right_mixing=Grm,
    left_mixing=Glm,
);

# Because the mode starts in fermionic thermal equilibrium, the vertical endpoints satisfy
# the Kubo–Martin–Schwinger (KMS) antiperiodicity condition
# ``G^\rceil(t, \beta) = -G^\rceil(t, 0)``. Checking the analytic endpoint ratio confirms
# the fermionic minus sign:

kms_ratio =
    (im * nF * exp(-im * ω0 * ts[1] + ω0 * β)) / (-im * (1 - nF) * exp(-im * ω0 * ts[1]))
(kms_ratio=kms_ratio, fermionic_sign=-1.0)

# ## Generalized Langreth convolution and initial-correlation memory
#
# In the Kadanoff–Baym equations, self-energy convolutions ``C = A \circ_{\mathcal{C}} B``
# integrate over the entire three-branch contour. Applying the generalized Langreth rules
# via `langreth_convolution` adds a vertical-leg memory term to the lesser component:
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
# asymptotic ``t_0 \to -\infty`` limit obtained by zeroing the mixing legs
# (``G^\rceil = G^\lceil = 0``):

C_full = KC.langreth_convolution(G_blk, G_blk; dt=dt, dtau=dτ)

G_asym = KC.MatsubaraKeldyshBlock(
    Fermion;
    retarded=GR,
    advanced=GA,
    lesser=GL,
    greater=GG,
    matsubara=GM,
    right_mixing=zero(Grm),
    left_mixing=zero(Glm),
)
C_asym = KC.langreth_convolution(G_asym, G_asym; dt=dt, dtau=dτ)

memory_term = KC.component(C_full, :lesser) - KC.component(C_asym, :lesser)
expected_memory = -im * dτ * (Grm * Glm)
(
    memory_norm=norm(memory_term),
    residual_against_vertical_integral=norm(memory_term - expected_memory),
)

# The difference is order unity (`memory_norm > 0`), showing that finite-``t_0`` memory is
# not negligible at early times, and matches the discretized vertical-leg integral
# ``-i \int_0^\beta d\tau\,G^\rceil(t, \tau)\,G^\lceil(\tau, t')`` to machine precision.
#
# ## Spatial gradients and Botermans–Malfliet equilibrium cancellation
#
# Now relax the second idealization (spatial homogeneity) and examine the first-order
# Wigner gradient expansion of the Kadanoff–Baym left-hand side [KadanoffBaym1962, Botermans1990](@cite).
# For an off-shell retarded propagator obeying the Wigner Dyson equation
# ``G^R = (M + i\Gamma / 2)^{-1}`` with ``M = G_0^{-1} - \mathrm{Re}\,\Sigma^R`` and
# spectral width ``\Gamma = A_\Sigma``, the real and spectral parts are
#
# ```math
# \mathrm{Re}\,G^R = \frac{M}{M^2 + \Gamma^2 / 4},
# \qquad
# A = \frac{\Gamma}{M^2 + \Gamma^2 / 4}.
# ```
#
# Consider an inhomogeneous off-shell equilibrium with spatially varying ``M(X, p)`` and
# ``\Gamma(X, p)`` but constant distribution ``F_0``, so that ``G^K = -i F_0 A`` and
# ``\Sigma^K = -i F_0 \Gamma``. One might expect the Vlasov drift bracket
# ``\{G_0^{-1} - \mathrm{Re}\,\Sigma^R, G^K\}_{\mathrm{PB}}`` to vanish on its own, just
# as it does for sharp on-shell quasiparticles. With a finite spatially varying width
# ``\Gamma(X, p)``, however, the Vlasov bracket fails to vanish; exact equilibrium
# cancellation holds only after subtracting the Botermans–Malfliet backflow bracket
# ``\{\Sigma^K, \mathrm{Re}\,G^R\}_{\mathrm{PB}}``.
#
# Build exact first-order phase-space jets `(value, ∂_X, ∂_p)` using `WignerPhaseSpaceJet`
# for generic nonzero gradients of ``M`` and ``\Gamma``:

M_val, dX_M, dp_M = 1.3, (0.4, -0.2), (0.5, 0.1)
Γ_val, dX_Γ, dp_Γ = 0.6, (-0.1, 0.3), (0.2, -0.15)
D_denom = M_val^2 + Γ_val^2 / 4

dX_Gre = @. (dX_M * D_denom - M_val * (2 * M_val * dX_M + 0.5 * Γ_val * dX_Γ)) / D_denom^2
dp_Gre = @. (dp_M * D_denom - M_val * (2 * M_val * dp_M + 0.5 * Γ_val * dp_Γ)) / D_denom^2
dX_A = @. (dX_Γ * D_denom - Γ_val * (2 * M_val * dX_M + 0.5 * Γ_val * dX_Γ)) / D_denom^2
dp_A = @. (dp_Γ * D_denom - Γ_val * (2 * M_val * dp_M + 0.5 * Γ_val * dp_Γ)) / D_denom^2

F0 = 1.7
G0_inv = KC.WignerPhaseSpaceJet(M_val + 0.2, dX_M .+ (0.1, 0.05), dp_M .+ (-0.03, 0.07))
Σ_re = KC.WignerPhaseSpaceJet(0.2, (0.1, 0.05), (-0.03, 0.07))
G_re = KC.WignerPhaseSpaceJet(M_val / D_denom, dX_Gre, dp_Gre)
G_K = KC.WignerPhaseSpaceJet(
    -im * F0 * (Γ_val / D_denom), -im * F0 .* dX_A, -im * F0 .* dp_A
)
Σ_K = KC.WignerPhaseSpaceJet(-im * F0 * Γ_val, -im * F0 .* dX_Γ, -im * F0 .* dp_Γ)

# Compare the naive Vlasov-only Poisson bracket against the complete Kadanoff–Baym gradient
# left-hand side `kadanoff_baym_gradient_lhs`:

vlasov_only = KC.moyal_poisson_bracket(G0_inv, G_K) - KC.moyal_poisson_bracket(Σ_re, G_K)
full_kb_lhs = KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re)
(vlasov_only=vlasov_only, full_kb_lhs=full_kb_lhs, cancellation_error=abs(full_kb_lhs))

# While `vlasov_only` leaves a spurious nonzero drift, including the Botermans–Malfliet
# backflow term cancels it to floating-point roundoff (``\sim 10^{-17}``), confirming that
# off-shell equilibrium is an exact stationary solution of the gradient-expanded
# Kadanoff–Baym equation.
#
# ## References
#
# ```@bibliography
# Canonical = false
# ```
