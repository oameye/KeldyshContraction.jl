using KeldyshContraction, LinearAlgebra, Test
import KeldyshContraction as KC

@qfields sm_ψ_up::Fermion sm_ψ_dn::Fermion sm_χ::Boson

# Generalized Gauss-Laguerre quadrature for ∫_0^∞ x^α exp(-x) f(x) dx (exact for deg <= 2n-1).
function _sm_gauss_laguerre(n::Int, α::Float64)
    d = [2.0 * k - 1.0 + α for k in 1:n]
    e = [sqrt(k * (k + α)) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(d, e))
    # Norm ∫_0^∞ x^α exp(-x) dx = Γ(α + 1): compute via recursion from Γ(1/2)=√π or Γ(1)=1.
    norm = if α == 0.0
        1.0
    elseif α == 1.0
        1.0
    elseif α == 0.5
        0.5 * sqrt(pi)
    elseif α == 1.5
        0.75 * sqrt(pi)
    elseif α == 2.5
        1.875 * sqrt(pi)
    else
        error("unsupported α = $α")
    end
    weights = norm .* (F.vectors[1, :] .^ 2)
    return Tuple(F.values), Tuple(weights)
end

# Gauss-Legendre quadrature on [-1, 1] (exact for deg <= 2n-1).
function _sm_gauss_legendre(n::Int)
    e = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(n), e))
    weights = 2.0 .* (F.vectors[1, :] .^ 2)
    return Tuple(F.values), Tuple(weights)
end

# Generalized Laguerre polynomial L_n^(α)(x) via three-term recurrence.
function _sm_laguerre(n::Int, α::Float64, x::Float64)
    n == 0 && return 1.0
    n == 1 && return 1.0 + α - x
    L_prev = 1.0
    L_curr = 1.0 + α - x
    for k in 1:(n - 1)
        L_next = ((2 * k + 1 + α - x) * L_curr - (k + α) * L_prev) / (k + 1)
        L_prev, L_curr = L_curr, L_next
    end
    return L_curr
end

# Gauss-Hermite quadrature for ∫_{-∞}^{∞} exp(-t^2) f(t) dt (exact for deg <= 2n-1).
function _sm_gauss_hermite(n::Int)
    e = [sqrt(k / 2.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(n), e))
    weights = sqrt(pi) .* (F.vectors[1, :] .^ 2)
    return Tuple(F.values), Tuple(weights)
end

const _SM_GL12_HALF_X, _SM_GL12_HALF_W = _sm_gauss_laguerre(12, 0.5)
const _SM_GL10_1_X, _SM_GL10_1_W = _sm_gauss_laguerre(10, 1.0)
const _SM_GL10_0_X, _SM_GL10_0_W = _sm_gauss_laguerre(10, 0.0)
const _SM_GH20_X, _SM_GH20_W = _sm_gauss_hermite(20)
const _SM_LEG8_X, _SM_LEG8_W = _sm_gauss_legendre(8)

# Maxwell average over relative momentum k: ⟨g⟩_rel = (4/√π) ∫_0^∞ dk k² e^{-k²} g(k).
# Using 40-point Gauss-Legendre on [0, 8] (exp(-64) < 1e-27) is C^∞ smooth at k = 0 with no cusp!
const _SM_LEG40_X, _SM_LEG40_W = _sm_gauss_legendre(40)

function _sm_avg_rel(g)
    total = 0.0
    for i in eachindex(_SM_LEG40_X)
        k = 4.0 * (_SM_LEG40_X[i] + 1.0)
        wk = 4.0 * _SM_LEG40_W[i]
        total += wk * k^2 * exp(-k^2) * g(k)
    end
    return (4.0 / sqrt(pi)) * total
end

@testset "arXiv:2610.19083 SupMat Sec. 1: 2PI HS derivation, algebraic T-matrix & optical theorem" begin
    # 1. Spin-1/2 fermionic + bosonic HS pairing interaction (Eqs. S6-S9, mixed Fermion-Boson).
    ψu1, ψu2 = sm_ψ_up[One], sm_ψ_up[Two]
    ψd1, ψd2 = sm_ψ_dn[One], sm_ψ_dn[Two]
    χc, χq = sm_χ[Classical], sm_χ[Quantum]
    # U(1)-conserving charged cubic pairing vertex: ψ_↑ ψ_↓ bar(χ) + bar(ψ)_↓ bar(ψ)_↑ χ
    forward =
        (1 // 2) * (ψu1 * ψd2 + ψu2 * ψd1) * bar(χc) +
        (1 // 2) * (ψu1 * ψd1 + ψu2 * ψd2) * bar(χq)
    backward =
        (1 // 2) * (bar(ψd1) * bar(ψu2) + bar(ψd2) * bar(ψu1)) * χc +
        (1 // 2) * (bar(ψd1) * bar(ψu1) + bar(ψd2) * bar(ψu2)) * χq
    L_hs = ChargedInteractionLagrangian(
        -im * (forward + backward), sm_ψ_up => 1, sm_ψ_dn => 1, sm_χ => 2; parameter=:h
    )
    @test KC.statistics(L_hs) === Mixed
    Γ2 = TwoPIEffectiveAction(L_hs, Val(2), Val(3))
    @test !isempty(KC.twopi_terms(Γ2))
    Σ_ψu = SelfEnergy(Γ2, sm_ψ_up)
    Σ_χ = SelfEnergy(Γ2, sm_χ)
    @test !isempty(KC.keldysh_component(Σ_ψu))
    @test !isempty(KC.retarded_component(Σ_ψu))
    @test !isempty(KC.advanced_component(Σ_ψu))
    @test !isempty(KC.keldysh_component(Σ_χ))
    @test !isempty(KC.retarded_component(Σ_χ))
    @test !isempty(KC.advanced_component(Σ_χ))

    # 2. Algebraic HS Dyson solution (Eqs. S45-S47) matches KC's evaluate_resummed_pair_response.
    #    Map SupMat convention u = g + iγ₂ (with T^R = u / (1 + u Σ^R), D^R = T^R - u)
    #    to KC convention λ = g - iγ₂ = ū, Q_R = 1 + iλ Ω_R with
    #      Ω_R = -i (Σ^R)^* = -i Σ^A,  Ω_A = -conj(Ω_R) = -i Σ^R,  Ω_K = -2 Σ^F,
    #    which yields Q_R = (1 + u Σ^R)^*, Q_A = 1 + u Σ^R = conj(Q_R), and exact component
    #    identities D_reg^R = -i D^A_supmat, D_reg^A = -i D^R_supmat, D_reg^K = -2 D^F_supmat.
    g = 0.8
    γ2 = 1.3
    u = complex(g, γ2)
    ubar = conj(u)
    ΣR = complex(-0.4, -0.7)
    ΣA = conj(ΣR)
    ΣF = complex(0.0, -0.9) # purely imaginary statistical self-energy i Σ^K

    TR = u / (1.0 + u * ΣR)
    TA = conj(TR)
    # Eqs. (S45)-(S46): D^R = T^R - u, D^A = T^A - ū, D^F = -T^R Σ^F T^A - γ₂ (1 - |T^R|²/|u|²)
    DR_supmat = TR - u
    DA_supmat = TA - ubar
    DF_supmat = -TR * ΣF * TA - γ2 * (1.0 - abs2(TR) / abs2(u))
    # Verify exact tadpole cancellation identity Eq. (S47):
    # D^F - (i/2) D^ρ = -T^R (Σ^F - (i/2) Σ^ρ) T^A - 2 γ₂ (1 - |T^R|²/|u|²)
    Σρ = ΣR - ΣA
    Dρ = DR_supmat - DA_supmat
    @test DF_supmat + 0.5im * Dρ ≈ -TR * (ΣF + 0.5im * Σρ) * TA rtol = 1e-13
    @test DF_supmat - 0.5im * Dρ ≈
        -TR * (ΣF - 0.5im * Σρ) * TA - 2.0 * γ2 * (1.0 - abs2(TR) / abs2(u)) rtol = 1e-13

    # Verify KC's evaluate_resummed_pair_response matches all three SupMat components directly.
    ΩR_kc = -im * conj(ΣR)
    ΩA_kc = -conj(ΩR_kc)
    ΩK_kc = -2.0 * ΣF
    Dreg_kc = KC.evaluate_resummed_pair_response(g, γ2, ΩK_kc, ΩR_kc, ΩA_kc)
    @test KC.retarded_component(Dreg_kc) ≈ -im * DA_supmat rtol = 1e-13
    @test KC.advanced_component(Dreg_kc) ≈ -im * DR_supmat rtol = 1e-13
    @test KC.keldysh_component(Dreg_kc) ≈ -2.0 * DF_supmat rtol = 1e-13

    # 3. 3D vacuum T-matrix & optical theorem (main text Eqs. (3)-(4) / SupMat Eq. S61):
    #    T(k) = 4π / (a^{-1} + i k), a^{-1} = Re(a^{-1}) + i/a'' (Im a^{-1} > 0 in SupMat),
    #    σ_el/σ_in = k a'' (for Re a^{-1} = 0).
    a_inv_re = 0.0
    a_pp = 2.5
    a_inv = complex(a_inv_re, 1.0 / a_pp)
    for k in (0.2, 1.0, 3.7)
        Tk = 4.0 * pi / (a_inv + im * k)
        @test imag(Tk) ≈ -(k + imag(a_inv)) / (4.0 * pi) * abs2(Tk) rtol = 1e-13
        # Non-tautological optical theorem split: σ_tot = -Im(T)/k, σ_el = |T|²/(4π),
        # σ_in = σ_tot - σ_el => σ_el / σ_in = k a''.
        σ_tot = -imag(Tk) / k
        σ_el = abs2(Tk) / (4.0 * pi)
        σ_in = σ_tot - σ_el
        @test σ_in > 0.0
        @test σ_el / σ_in ≈ k * a_pp rtol = 1e-13
    end
end

@testset "arXiv:2610.19083 SupMat Sec. 2.1: Zeroth-order moments & Sonine distortion β_n" begin
    # Units T = 1, λ_T = √(2π).
    λT = sqrt(2.0 * pi)

    # Eq. (S74): Λ_z and Λ_T for arbitrary complex scattering length a = a' - i a''
    # (so a^{-1} = (a' + i a'')/|a|^2 with Im(a^{-1}) = +a''/|a|^2 > 0 in SupMat notation,
    # and |T(k)|^2 = 16π^2 / ((Re a^{-1})^2 + (k + Im a^{-1})^2)).
    function lambda_z_T(a_re::Float64, a_im::Float64)
        inv_re = a_re / (a_re^2 + a_im^2)
        inv_im = a_im / (a_re^2 + a_im^2) # positive Im(a^{-1}) in SupMat convention
        T2(k) = 16.0 * pi^2 / (inv_re^2 + (k + inv_im)^2)
        avg_T2 = _sm_avg_rel(T2)
        avg_k2_T2 = _sm_avg_rel(k -> k^2 * T2(k))
        pref = inv_im / (2.0 * pi)^2.5
        Λz = pref * (1.75 * avg_T2 - 0.5 * avg_k2_T2)
        ΛT = pref * (0.5 * avg_T2 - (1.0 / 3.0) * avg_k2_T2)
        return Λz, ΛT
    end

    # Weak-loss limit (|a| ≪ λ_T): check heating exponent α = Λ_T / (Λ_z - (3/2) Λ_T) vs Eq. (S77).
    a_im_weak = 1e-4 * λT
    a_re_weak = 0.0
    Λz_w, ΛT_w = lambda_z_T(a_re_weak, a_im_weak)
    α_num = ΛT_w / (Λz_w - 1.5 * ΛT_w)
    r_w = a_im_weak / λT
    α_exact = (2.0 * sqrt(2.0) / 3.0) * r_w + pi * r_w^2 + (16.0 / 3.0 - 4.0 * pi) * r_w^2
    @test α_num ≈ α_exact rtol = 1e-5

    # Strong-loss / unitary limit (a'' ≫ λ_T, a' = 0): Eqs. (S78)-(S79) d ln T / d ln n = -1/3.
    a_im_strong = 1e4 * λT
    Λz_s, ΛT_s = lambda_z_T(0.0, a_im_strong)
    @test ΛT_s / (Λz_s - 1.5 * ΛT_s) ≈ 1.0 / 3.0 rtol = 1e-3
    # Verify exact unitary density loss rate coeff: -ṅ / (n²/T) = 8π Im(a^{-1})
    # Since n = 2 n_σ = 2 z / (2π)^{3/2}, -ṅ/n = z (Λz - 3/2 ΛT) => -ṅ/n² = (2π)^{3/2}/2 * (Λz - 3/2 ΛT).
    inv_im_s = 1.0 / a_im_strong
    @test ((2.0 * pi)^1.5 / 2.0) * (Λz_s - 1.5 * ΛT_s) ≈ 8.0 * pi * inv_im_s rtol = 1e-3

    # Sonine-polynomial Galerkin projection Eq. (S84) at unitarity (a''/λ_T -> ∞):
    # Elastic operator L_mn = ∫_p f_p L_m(ε_p) L[L_n]_p (units z = T = 1, |T(k)|^2 = 16π^2/k^2).
    # In COM/relative variables K = (p+q)/2, k = (p-q)/2, x = K², y = k², μ = cos θ, μ' = cos θ':
    #   ∫ d³p d³q / (2π)⁶ = (1 / (2π)⁶) * 4π ∫_0^∞ K² dK * 2π ∫_0^∞ k² dk ∫_{-1}^1 dμ
    #   and outgoing phase space ∫ d³p' d³q' / (2π)⁵ δ(E) δ³(P) = (k / (2π)⁵) * (2π/2) ∫_{-1}^1 dμ'
    #   Combined with |T(k)|² = 16π² / k² and symmetrized 1/2 (ΔL_m)(ΔL_n):
    #   All factors of k cancel cleanly into x^{1/2} e^{-x} dx * e^{-y} dy (exact Gauss-Laguerre!).
    #   Let's keep the exact common prefactor C_el = (1 / (2π)^5) * (16π² / 2) * (1/4) = 1 / (8 π³)
    #   Wait: let's compute the exact ratio of elastic matrix to loss RHS (both in units of z² / (2π)^3):
    #   - Elastic: L_mn = (1 / (4 π^3)) * ∫_0^∞ √x e^{-x} dx ∫_0^∞ e^{-y} dy ∫_{-1}^1 (dμ/2) ∫_{-1}^1 (dμ'/2)
    #                     * (1/2) [L_m(ε_p)+L_m(ε_q)-L_m(ε_p')-L_m(ε_q')] [L_n(ε_p)+L_n(ε_q)-L_n(ε_p')-L_n(ε_q')]
    #     Let's verify this normalization directly against the known unitary shear viscosity τ_u = 15π/(16√2)!
    #     For U^η_1 = p_x p_y: N^η_1 = ∫_p f_p (p_x p_y)² = n_σ T² = z / (2π)^{3/2}.
    #     With K, k: (p_x p_y + q_x q_y - p'_x p'_y - q'_x q'_y) = 2 (k_x k_y - k'_x k'_y).
    #     Angular average of (k_x k_y - k'_x k'_y)² over directions of k, k' (independent!):
    #     ⟨(k_x k_y)²⟩ = k⁴/15, ⟨k_x k_y k'_x k'_y⟩ = 0 => ⟨(Δ U^η_1)²⟩ = 4 * 2 * k⁴ / 15 = 8 y² / 15.
    #     Then A^η_11 = (1/N^η_1) * C_el * ∫ √x e^{-x} dx * ∫ y² e^{-y} dy * (1/2) * (8/15)
    #                 = (2π)^{3/2} * C_el * (√π/2) * 2 * (4/15) = (2π)^{3/2} * C_el * 4√π / 15.
    #     Setting A^η_11 = 1 / τ_u = 16√2 / (15π) gives:
    #       C_el * (2π)^{3/2} * 4√π / 15 = 16√2 / (15π)
    #       C_el * 2√2 π² * 4 / 15 = 16√2 / (15π)  =>  C_el = 2 / π³!
    #   - Loss RHS (Eq. S84): R_m = -∫_p f_p L_m(ε_p) ν_p
    #     with ν_p = (Im a^{-1} / 2π) ∫_q (16π² / k²) f_q = (8π Im a^{-1}) ∫_q (1/k²) f_q.
    #     In (x, y, μ): ∫ d³p d³q / (2π)⁶ * (1/k²) e^{-(x+y)} = (1/(2π)⁶) * 4π * 4π * (1/2)∫√x e^{-x}dx * (1/2)∫ y^{-1/2} e^{-y}dy
    #     Wait: d³K = 4π K² dK = 2π √x dx, d³k = 4π k² dk = 2π √y dy, and (1/k²) d³k = 2π y^{-1/2} dy!
    #     And Jacobian |∂(p,q)/∂(K,k)| = 8 (since p = K + k, q = K - k)!
    #     Check: ∫ d³p d³q e^{-(p²+q²)/2} = (2π)³; 8 ∫ d³K d³k e^{-(K²+k²)} = 8 * π^{3/2} * π^{3/2} = 8 π³ = (2π)³! Exact!
    #     So:
    #     - Loss integral: ∫_p f_p L_m(ε_p) ν_p = (8π Im a^{-1}) * (8 / (2π)^6) * (2π)² * ∫√x e^{-x}dx ∫ y^{-1/2} e^{-y}dy ∫(dμ/2) L_m(ε_p)
    #       Let's simplify the prefactor: 8π * 8 * 4π² / (64 π^6) = 4 / π³ * Im(a^{-1})!
    #       Wait: let's check m=0 (L_0 = 1): ∫√x e^{-x}dx = √π/2, ∫ y^{-1/2} e^{-y}dy = √π,
    #       so ∫_p f_p ν_p = (4/π³) Im(a^{-1}) * (π/2) = (2/π²) Im(a^{-1}).
    #       Check against ṅ_σ = -∫_p f_p ν_p: n_σ = 1/(2π)^{3/2}, n = 2 n_σ = 2/(2π)^{3/2},
    #       ṅ = 2 ṅ_σ = -4/π² Im(a^{-1}); n² = 4/(2π)³ = 1/(2π³), so -ṅ/n² = (4/π²) * 2π³ Im(a^{-1}) = 8π Im(a^{-1})! EXACT!!
    #     - Elastic integral: L_mn = (2 / π³) * ∫_0^∞ √x e^{-x} dx ∫_0^∞ e^{-y} dy ∫(dμ/2) ∫(dμ'/2)
    #                                * (1/2) [Δ L_m] [Δ L_n]!
    #     - Ratio (Im a^{-1}) / 1 = (1 / a'') = (λ_T / a'') / √(2π), so solving L * β = -R / (Im a^{-1}) * √(2π)
    #       gives the EXACT asymptotic coefficients β_n of b_n = β_n (λ_T / a'') in Eq. (S85).

    # Build the 5x5 Sonine Galerkin system (n, m = 2..6) as a ProjectedCollisionMatrix!
    n_modes = 5 # n = 2, 3, 4, 5, 6
    L_mat = zeros(n_modes, n_modes)
    R_vec = zeros(n_modes)

    # Elastic matrix L_mn (prefactor 2/π³):
    for ix in eachindex(_SM_GL12_HALF_X)
        x = _SM_GL12_HALF_X[ix]
        wx = _SM_GL12_HALF_W[ix]
        sx = sqrt(x)
        for iy in eachindex(_SM_GL10_0_X)
            y = _SM_GL10_0_X[iy]
            wy = _SM_GL10_0_W[iy]
            sxy = sx * sqrt(y)
            for iμ in eachindex(_SM_LEG8_X)
                μ = _SM_LEG8_X[iμ]
                wμ = 0.5 * _SM_LEG8_W[iμ]
                εp = 0.5 * (x + y) + sxy * μ
                εq = 0.5 * (x + y) - sxy * μ
                for iμp in eachindex(_SM_LEG8_X)
                    μp = _SM_LEG8_X[iμp]
                    wμp = 0.5 * _SM_LEG8_W[iμp]
                    εpp = 0.5 * (x + y) + sxy * μp
                    εqp = 0.5 * (x + y) - sxy * μp
                    w = (2.0 / pi^3) * 0.5 * wx * wy * wμ * wμp
                    for a in 1:n_modes
                        ma = a + 1
                        Δa =
                            _sm_laguerre(ma, 0.5, εp) + _sm_laguerre(ma, 0.5, εq) -
                            _sm_laguerre(ma, 0.5, εpp) - _sm_laguerre(ma, 0.5, εqp)
                        for b in a:n_modes
                            mb = b + 1
                            Δb =
                                _sm_laguerre(mb, 0.5, εp) + _sm_laguerre(mb, 0.5, εq) -
                                _sm_laguerre(mb, 0.5, εpp) - _sm_laguerre(mb, 0.5, εqp)
                            val = w * Δa * Δb
                            L_mat[a, b] += val
                            if b != a
                                L_mat[b, a] += val
                            end
                        end
                    end
                end
            end
        end
    end

    # Loss RHS vector R_m / (Im a^{-1}) (prefactor 4/π³):
    # Substitute y = k² so ∫_0^∞ y^{-1/2} e^{-y} f(y) dy = ∫_{-∞}^{∞} e^{-k²} f(k²) dk
    # (100% smooth Gauss-Hermite integral, exact to machine precision!).
    for ix in eachindex(_SM_GL12_HALF_X)
        x = _SM_GL12_HALF_X[ix]
        wx = _SM_GL12_HALF_W[ix]
        sx = sqrt(x)
        for ik in eachindex(_SM_GH20_X)
            k = abs(_SM_GH20_X[ik])
            y = k^2
            wy = _SM_GH20_W[ik]
            sxy = sx * k
            for iμ in eachindex(_SM_LEG8_X)
                μ = _SM_LEG8_X[iμ]
                wμ = 0.5 * _SM_LEG8_W[iμ]
                εp = 0.5 * (x + y) + sxy * μ
                w = (4.0 / pi^3) * wx * wy * wμ
                for a in 1:n_modes
                    R_vec[a] += w * _sm_laguerre(a + 1, 0.5, εp)
                end
            end
        end
    end

    # Wrap in KC's ProjectedCollisionMatrix and solve for β_n = b_n / (λ_T / a'').
    sonine_labels = (:L2, :L3, :L4, :L5, :L6)
    L_proj = KC.ProjectedCollisionMatrix(sonine_labels, sonine_labels, L_mat)
    # b_n = -(L^{-1} R) * Im(a^{-1}) = -(L^{-1} R) / (√(2π)) * (λ_T / a'')
    β = -(KC.matrix(L_proj) \ R_vec) / λT
    # Eq. (S85): β_2 = -0.509, β_3 = -0.075, β_4 = -0.020
    @test β[1] ≈ -0.509 atol = 2e-3
    @test β[2] ≈ -0.075 atol = 2e-3
    @test β[3] ≈ -0.020 atol = 2e-3
end

@testset "arXiv:2610.19083 SupMat Sec. 2.2-2.3: Shear viscosity, thermal conductivity & two-mode ratios" begin
    # 1. Loss-dominated limit (a'' ≪ λ_T): exact Eqs. (S107)-(S108) constants R_η, R_κ, C_η, C_κ.
    #    R_c = (⟨U_p² k⟩ + ⟨U_p U_l k⟩) / (⟨U_p²⟩ ⟨k⟩), with p = K + k, l = K - k,
    #    x = K², y = k², ⟨g⟩ = (4/π) ∫_0^∞ √x e^{-x} dx ∫_0^∞ √y e^{-y} dy ∫(dμ/2) g.
    #    Analytical azimuthal averages for 3D vectors K, k at angle θ (μ = cos θ):
    #    - Shear U^η_p = p_x p_y:
    #      ⟨(p_x p_y)²⟩_iso = (1/15) p⁴
    #      ⟨(p_x p_y)(l_x l_y)⟩_iso = (1/15) (p⋅l)² - (1/30) (p² l² - (p⋅l)²) ... wait:
    #      In general, for isotropic average over SO(3) of (p_x p_y)(l_x l_y):
    #      ⟨(p_i p_j)(l_i l_j)⟩ = (p⋅l)², and traceless sym tensor has 5 components,
    #      so ⟨(p_x p_y)(l_x l_y)⟩_SO3 = (1/15) * ( (3/2)(p⋅l)² - (1/2) p² l² )!
    #      Check for l = p: (1/15)(3/2 - 1/2) p⁴ = p⁴/15! Check for l ⊥ p: -p²l²/30! Exact!
    #    - Heat U^κ_p = p_x (p²/2 - 5/2):
    #      ⟨p_x²⟩_SO3 = p²/3, ⟨p_x l_x⟩_SO3 = (p⋅l)/3!
    avg_k = (2.0 / sqrt(pi)) * sum(_SM_GL10_1_W)
    @test avg_k ≈ 2.0 / sqrt(pi) rtol = 1e-13

    num_η_self = 0.0
    num_η_part = 0.0
    den_η = 0.0
    num_κ_self = 0.0
    num_κ_part = 0.0
    den_κ = 0.0

    # Note: ∫_0^∞ √y e^{-y} * k * f(y) dy = ∫_0^∞ y e^{-y} f(y) dy (exact with α=1 Gauss-Laguerre!),
    # while the denominator ∫_0^∞ √y e^{-y} f(y) dy is exact with α=1/2 Gauss-Laguerre.
    for ix in eachindex(_SM_GL12_HALF_X)
        x = _SM_GL12_HALF_X[ix]
        wx = _SM_GL12_HALF_W[ix]
        sx = sqrt(x)
        for iy in eachindex(_SM_GL10_1_X)
            y = _SM_GL10_1_X[iy]
            wy = _SM_GL10_1_W[iy]
            sxy = sx * sqrt(y)
            for iμ in eachindex(_SM_LEG8_X)
                μ = _SM_LEG8_X[iμ]
                wμ = 0.5 * _SM_LEG8_W[iμ]
                w = (4.0 / pi) * wx * wy * wμ
                p2 = x + y + 2.0 * sxy * μ
                l2 = x + y - 2.0 * sxy * μ
                pl = x - y
                uη_self = p2^2 / 15.0
                uη_part = (1.5 * pl^2 - 0.5 * p2 * l2) / 15.0
                num_η_self += w * uη_self
                num_η_part += w * uη_part

                h_p = 0.5 * p2 - 2.5
                h_l = 0.5 * l2 - 2.5
                uκ_self = (p2 / 3.0) * h_p^2
                uκ_part = (pl / 3.0) * h_p * h_l
                num_κ_self += w * uκ_self
                num_κ_part += w * uκ_part
            end
        end
        for iy in eachindex(_SM_GL12_HALF_X)
            y = _SM_GL12_HALF_X[iy]
            wy = _SM_GL12_HALF_W[iy]
            sxy = sx * sqrt(y)
            for iμ in eachindex(_SM_LEG8_X)
                μ = _SM_LEG8_X[iμ]
                wμ = 0.5 * _SM_LEG8_W[iμ]
                w = (4.0 / pi) * wx * wy * wμ
                p2 = x + y + 2.0 * sxy * μ
                den_η += w * (p2^2 / 15.0)
                h_p = 0.5 * p2 - 2.5
                den_κ += w * (p2 / 3.0) * h_p^2
            end
        end
    end

    Rη_self = num_η_self / (den_η * avg_k)
    Rη_part = num_η_part / (den_η * avg_k)
    Rη = Rη_self + Rη_part
    Rκ_self = num_κ_self / (den_κ * avg_k)
    Rκ_part = num_κ_part / (den_κ * avg_k)
    Rκ = Rκ_self + Rκ_part

    # Exact rational constants of SupMat Sec. 2.3.2 (Eqs. S107-S108):
    @test Rη_self ≈ 79 // 60 rtol = 1e-12
    @test Rη_part ≈ -1 // 60 rtol = 1e-12
    @test Rη ≈ 13 // 10 rtol = 1e-12
    @test Rκ_self ≈ 341 // 240 rtol = 1e-12
    @test Rκ_part ≈ -3 // 240 rtol = 1e-12
    @test Rκ ≈ 169 // 120 rtol = 1e-12

    Cη_weak = sqrt(2.0) * (Rη - 2.0 / (5.0 * 1.0))
    Cκ_weak = sqrt(2.0) * (Rκ - 2.0 / (5.0 * 1.5))
    @test Cη_weak ≈ 9.0 * sqrt(2.0) / 10.0 rtol = 1e-12
    @test Cκ_weak ≈ 137.0 * sqrt(2.0) / 120.0 rtol = 1e-12

    # 2. Strong-dissipation / unitary limit (a'' ≫ λ_T): 1-mode and 2-mode elastic collision
    #    matrices A^η_{ij} and A^κ_{ij} (Eqs. S99, S105, S109, and Sec. 2.3.4).
    #    Exact SO(3)-averaged products for 2-mode shear and heat bases:
    #    - Shear basis: U^η_1 = p_x p_y, U^η_2 = p_x p_y (ε̄_p - 7/2)
    #      Note: ⟨(p_x p_y)² (ε̄_p - 7/2)⟩ = 0 (since ⟨p^4⟩ = 15, ⟨p^6/2⟩ = 105/2 = 7/2 * 15).
    #      For p = K+k, q = K-k, p' = K+k', q' = K-k', the SO(3)-averaged trace of
    #      S_ij(p) = p_i p_j - (1/3) p² δ_ij satisfies ⟨S_xy(a) S_xy(b)⟩_SO3 = (1/10) ( (a⋅b)² - (1/3) a² b² ).
    #      Since for any scalar f(ε_p), ΔU = f_p S_xy(p) + f_q S_xy(q) - f_p' S_xy(p') - f_q' S_xy(q'),
    #      the cross-term between incoming (p, q) and outgoing (p', q') depends on cos(k, k') =
    #      μ μ' + √(1-μ²)√(1-μ'²) cos φ; integrating over azimuthal φ ∈ [0, 2π] gives exact closed form:
    #        ⟨(k⋅k')⟩_φ = y μ μ'
    #        ⟨(k⋅k')²⟩_φ = y² (μ² μ'² + (1/2)(1-μ²)(1-μ'²)).
    function shear_dot_phi(
        x::Float64,
        y::Float64,
        μ1::Float64,
        s1::Float64,
        μ2::Float64,
        s2::Float64,
        same_pair::Bool,
    )
        # a = K + s1*k, b = K + s2*k' (or k if same_pair). Returns ⟨(a⋅b)² - (1/3)a²b²⟩_φ / 10.
        sxy = sqrt(x * y)
        a2 = x + y + 2.0 * s1 * sxy * μ1
        b2 = x + y + 2.0 * s2 * sxy * μ2
        if same_pair
            ab = x + s1 * s2 * y + (s1 + s2) * sxy * μ1
            ab2 = ab^2
        else
            # a⋅b = x + s1*sxy*μ1 + s2*sxy*μ2 + s1*s2*(k⋅k')
            c0 = x + s1 * sxy * μ1 + s2 * sxy * μ2
            kk_avg = y * μ1 * μ2
            kk2_avg = y^2 * (μ1^2 * μ2^2 + 0.5 * (1.0 - μ1^2) * (1.0 - μ2^2))
            ab2 = c0^2 + 2.0 * c0 * s1 * s2 * kk_avg + kk2_avg
        end
        return (ab2 - (1.0 / 3.0) * a2 * b2) / 10.0
    end

    # Heat basis: U^κ_1 = p_x (ε̄_p - 5/2), U^κ_2 = p_x L_2^(3/2)(ε̄_p)
    # ⟨a_x b_x⟩_SO3 = (a⋅b) / 3.
    function heat_dot_phi(
        x::Float64,
        y::Float64,
        μ1::Float64,
        s1::Float64,
        μ2::Float64,
        s2::Float64,
        same_pair::Bool,
    )
        sxy = sqrt(x * y)
        ab = if same_pair
            x + s1 * s2 * y + (s1 + s2) * sxy * μ1
        else
            x + s1 * sxy * μ1 + s2 * sxy * μ2 + s1 * s2 * y * μ1 * μ2
        end
        return ab / 3.0
    end

    Aη = zeros(2, 2)
    Aκ = zeros(2, 2)
    # Normalizations: N^η_1 = 1/(2π)^{3/2}, N^κ_1 = (5/2)/(2π)^{3/2} (with z = T = 1).
    Nη1 = 1.0 / (2.0 * pi)^1.5
    Nκ1 = 2.5 / (2.0 * pi)^1.5

    for ix in eachindex(_SM_GL12_HALF_X)
        x = _SM_GL12_HALF_X[ix]
        wx = _SM_GL12_HALF_W[ix]
        sxy_base = sqrt(x)
        for iy in eachindex(_SM_GL10_0_X)
            y = _SM_GL10_0_X[iy]
            wy = _SM_GL10_0_W[iy]
            sxy = sxy_base * sqrt(y)
            for iμ in eachindex(_SM_LEG8_X)
                μ = _SM_LEG8_X[iμ]
                wμ = 0.5 * _SM_LEG8_W[iμ]
                εp = 0.5 * (x + y) + sxy * μ
                εq = 0.5 * (x + y) - sxy * μ
                fη_p = (1.0, εp - 3.5)
                fη_q = (1.0, εq - 3.5)
                fκ_p = (εp - 2.5, _sm_laguerre(2, 1.5, εp))
                fκ_q = (εq - 2.5, _sm_laguerre(2, 1.5, εq))
                for iμp in eachindex(_SM_LEG8_X)
                    μp = _SM_LEG8_X[iμp]
                    wμp = 0.5 * _SM_LEG8_W[iμp]
                    εpp = 0.5 * (x + y) + sxy * μp
                    εqp = 0.5 * (x + y) - sxy * μp
                    fη_pp = (1.0, εpp - 3.5)
                    fη_qp = (1.0, εqp - 3.5)
                    fκ_pp = (εpp - 2.5, _sm_laguerre(2, 1.5, εpp))
                    fκ_qp = (εqp - 2.5, _sm_laguerre(2, 1.5, εqp))

                    w = (2.0 / pi^3) * 0.5 * wx * wy * wμ * wμp
                    # Pairwise dot products for (p, q, p', q') with signs (+1, +1, -1, -1):
                    # Symmetry (p, q) <-> (p', q') means ⟨ΔU_i ΔU_j⟩ = 2 [⟨U_in,i U_in,j⟩ - ⟨U_in,i U_out,j⟩].
                    # Let's compute the 4x4 kernel blocks directly.
                    s_pp = shear_dot_phi(x, y, μ, 1.0, μ, 1.0, true)
                    s_qq = shear_dot_phi(x, y, μ, -1.0, μ, -1.0, true)
                    s_pq = shear_dot_phi(x, y, μ, 1.0, μ, -1.0, true)
                    s_p_pp = shear_dot_phi(x, y, μ, 1.0, μp, 1.0, false)
                    s_p_qp = shear_dot_phi(x, y, μ, 1.0, μp, -1.0, false)
                    s_q_pp = shear_dot_phi(x, y, μ, -1.0, μp, 1.0, false)
                    s_q_qp = shear_dot_phi(x, y, μ, -1.0, μp, -1.0, false)

                    h_pp = heat_dot_phi(x, y, μ, 1.0, μ, 1.0, true)
                    h_qq = heat_dot_phi(x, y, μ, -1.0, μ, -1.0, true)
                    h_pq = heat_dot_phi(x, y, μ, 1.0, μ, -1.0, true)
                    h_p_pp = heat_dot_phi(x, y, μ, 1.0, μp, 1.0, false)
                    h_p_qp = heat_dot_phi(x, y, μ, 1.0, μp, -1.0, false)
                    h_q_pp = heat_dot_phi(x, y, μ, -1.0, μp, 1.0, false)
                    h_q_qp = heat_dot_phi(x, y, μ, -1.0, μp, -1.0, false)

                    for i in 1:2, j in 1:2
                        # ⟨(U_p + U_q - U_p' - U_q')_i (U_p + U_q - U_p' - U_q')_j⟩
                        # = 2 [ (U_p + U_q)_i (U_p + U_q)_j - (U_p + U_q)_i (U_p' + U_q')_j ]
                        # (symmetrized by μ <-> μ' in quadrature)
                        in_in_η =
                            fη_p[i] * fη_p[j] * s_pp +
                            fη_q[i] * fη_q[j] * s_qq +
                            (fη_p[i] * fη_q[j] + fη_q[i] * fη_p[j]) * s_pq
                        in_out_η =
                            fη_p[i] * fη_pp[j] * s_p_pp +
                            fη_p[i] * fη_qp[j] * s_p_qp +
                            fη_q[i] * fη_pp[j] * s_q_pp +
                            fη_q[i] * fη_qp[j] * s_q_qp
                        Aη[i, j] += (w / Nη1) * 2.0 * (in_in_η - in_out_η)

                        in_in_κ =
                            fκ_p[i] * fκ_p[j] * h_pp +
                            fκ_q[i] * fκ_q[j] * h_qq +
                            (fκ_p[i] * fκ_q[j] + fκ_q[i] * fκ_p[j]) * h_pq
                        in_out_κ =
                            fκ_p[i] * fκ_pp[j] * h_p_pp +
                            fκ_p[i] * fκ_qp[j] * h_p_qp +
                            fκ_q[i] * fκ_pp[j] * h_q_pp +
                            fκ_q[i] * fκ_qp[j] * h_q_qp
                        Aκ[i, j] += (w / Nκ1) * 2.0 * (in_in_κ - in_out_κ)
                    end
                end
            end
        end
    end

    Aη_proj = KC.ProjectedCollisionMatrix((:η1, :η2), (:η1, :η2), Aη)
    Aκ_proj = KC.ProjectedCollisionMatrix((:κ1, :κ2), (:κ1, :κ2), Aκ)

    # 1-mode unitary relaxation times and Prandtl number (Sec. 2.3.3):
    τ_u = 15.0 * pi / (16.0 * sqrt(2.0))
    τη_1 = 1.0 / KC.matrix(Aη_proj)[1, 1]
    τκ_1 = 1.0 / KC.matrix(Aκ_proj)[1, 1]
    @test τη_1 ≈ τ_u rtol = 1e-10
    @test τκ_1 ≈ 1.5 * τ_u rtol = 1e-10
    @test τη_1 / τκ_1 ≈ 2 // 3 rtol = 1e-10

    # 2-mode unitary ratios (Sec. 2.3.4): 193/190 for shear, 41/40 for heat!
    τη_2 = (KC.matrix(Aη_proj) \ [1.0, 0.0])[1]
    τκ_2 = (KC.matrix(Aκ_proj) \ [1.0, 0.0])[1]
    @test τη_2 / τη_1 ≈ 193 // 190 rtol = 1e-10
    @test τκ_2 / τκ_1 ≈ 41 // 40 rtol = 1e-10
end
