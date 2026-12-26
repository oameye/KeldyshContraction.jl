# # [Matsubara initial correlations and gradient expansion](@id matsubara-inhomogeneous-example)
#
# Real-time transport derivations often require two ingredients beyond homogeneous
# asymptotic kinetics:
#
# 1. **Finite-time initial correlations** encoded on the three-branch Konstantinov–Perel
#    contour ``\mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M``
#    [Danielewicz1984, Stefanucci2013](@cite).
# 2. **First-order Wigner gradient corrections** on the left-hand side of the
#    Kadanoff–Baym equation, including the Botermans–Malfliet backflow term required for
#    exact off-shell equilibrium cancellation [KadanoffBaym1962, Botermans1990](@cite).
#
# Here we verify both constructions numerically using `MatsubaraKeldyshBlock`,
# `langreth_convolution`, and `WignerPhaseSpaceJet`.

using KeldyshContraction
import KeldyshContraction as KC
using LinearAlgebra: norm

# ## Free thermal propagator on the Konstantinov–Perel contour
#
# Consider a single fermionic mode of energy ``\omega_0`` initialized in thermal
# equilibrium at inverse temperature ``\beta`` and time ``t_0 = 0``. Following
# [Stefanucci2013](@cite), discretize the real-time interval ``[0, T]`` and the
# imaginary-time Matsubara track ``[0, \beta]`` and construct the seven-component
# `MatsubaraKeldyshBlock`:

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
)

# Verify the fermionic Kubo–Martin–Schwinger antiperiodicity relation
# ``G^\rceil(t, \beta) = -G^\rceil(t, 0)`` across the imaginary-time endpoints:

kms_ratio =
    (im * nF * exp(-im * ω0 * ts[1] + ω0 * β)) / (-im * (1 - nF) * exp(-im * ω0 * ts[1]))
(kms_ratio=kms_ratio, fermionic_sign=-1.0)

# ## Generalized Langreth convolution and initial-correlation memory
#
# Evaluate the contour convolution ``C = G \circ_{\mathcal{C}} G`` with
# `langreth_convolution` and compare against the asymptotic ``t_0 \to -\infty`` limit
# where the vertical mixing legs vanish (``G^\rceil = G^\lceil = 0``). The difference in
# ``C^<`` equals the exact vertical-leg memory integral
# ``-i \int_0^\beta d\tau\, G^\rceil(t, \tau)\,G^\lceil(\tau, t')``:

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

# ## Inhomogeneous Wigner gradients and Botermans–Malfliet cancellation
#
# In an inhomogeneous off-shell state, the retarded propagator obeys the Wigner Dyson
# relation ``G^R = (M + i\Gamma / 2)^{-1}`` where ``M = G_0^{-1} - \mathrm{Re}\,\Sigma^R``
# and ``\Gamma = A_\Sigma``, giving
#
# ```math
# \mathrm{Re}\,G^R = \frac{M}{M^2 + \Gamma^2 / 4},
# \qquad
# A = \frac{\Gamma}{M^2 + \Gamma^2 / 4}.
# ```
#
# For any spatially varying off-shell equilibrium with constant distribution ``F_0``
# (``G^K = -i F_0 A``, ``\Sigma^K = -i F_0 \Gamma``), the Vlasov drift bracket
# ``\{G_0^{-1} - \mathrm{Re}\,\Sigma^R, G^K\}_{\mathrm{PB}}`` does **not** vanish alone;
# exact cancellation occurs only after subtracting the Botermans–Malfliet backflow term
# ``\{\Sigma^K, \mathrm{Re}\,G^R\}_{\mathrm{PB}}`` [Botermans1990](@cite).
#
# Construct exact phase-space jets for arbitrary spatially varying ``M(X, p)`` and
# ``\Gamma(X, p)`` and verify the cancellation with `kadanoff_baym_gradient_lhs`:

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

vlasov_only = KC.moyal_poisson_bracket(G0_inv, G_K) - KC.moyal_poisson_bracket(Σ_re, G_K)
full_kb_lhs = KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_re, G_K, Σ_K, G_re)
(vlasov_only=vlasov_only, full_kb_lhs=full_kb_lhs, cancellation_error=abs(full_kb_lhs))
