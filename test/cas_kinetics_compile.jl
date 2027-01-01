using Test
using LinearAlgebra
using ForwardDiff
using KeldyshContraction
using KeldyshContraction: bubble, change_basis, Greater
import KeldyshContraction as KC
using KeldyshContraction:
    MomentumGrid,
    KonstantinovPerelContour,
    ContourBlock,
    thermal_propagator,
    langreth_convolution,
    langreth_convolution_slice,
    dilute_limit,
    classical_limit,
    regular_branch,
    pinch_branch,
    moyal_star,
    poisson_bracket,
    kadanoff_baym_lhs,
    hermitian_part,
    keldysh_ansatz,
    bubble,
    collective_mode_poles,
    emit_code,
    sector,
    coeff,
    RightMixing,
    LeftMixing,
    ContourPM,
    ChannelKind,
    MetricKind,
    KeldyshContour,
    SymmetricRAK,
    AsymmetricRAK,
    RegularPinch,
    AllPinch,
    evaluate,
    linearize,
    project,
    Lorentzian,
    WignerJet,
    ContourGrid

# Custom AD-safe momentum background struct
struct ADBoseDist{T<:Real}
    β::T
    μ::T
end
ADBoseDist(β::Real, μ::Real) = ADBoseDist(promote(β, μ)...)
KC.background_style(::Type{<:ADBoseDist}) = KC.MomentumBackground()
function KC.background_value(bg::ADBoseDist, _family, p)
    ε = sum(abs2, p) / 2
    return inv(exp(bg.β * (ε - bg.μ)) - 1)
end

@testset "Phase 3: Unified Kinetics, Matrix WignerJet, Contours & Compilation" begin
    @testset "Direct DiagramExpr -> CollisionKernel & AsymmetricRAK factor-of-2 invariance" begin
        @params g γ
        @qfields b::Boson

        # Two-body loss (order 1) in SymmetricRAK vs AsymmetricRAK
        S_loss_sym = lindblad_action(b^2 => γ)
        S_loss_asym = change_basis(S_loss_sym, AsymmetricRAK())

        Σ_loss_sym = self_energy(S_loss_sym, 1)
        Σ_loss_asym = self_energy(S_loss_asym, 1)

        ΣW_sym = wigner_transform(Σ_loss_sym; gradient_order=Val(0))
        @test ΣW_sym isa KC.DiagramExpr{KC.WignerRep{0},KC.SelfEnergyRole}
        @test length(ΣW_sym) == length(Σ_loss_sym)

        C_loss_sym = KC.kinetic_kernel(Σ_loss_sym)
        C_loss_asym = KC.kinetic_kernel(Σ_loss_asym)
        @test C_loss_sym == C_loss_asym
        # Exact match against legacy KC.kinetic_kernel(S_loss_sym, 1) (including -4 n_k n_q & vacuum cancellation!)
        @test C_loss_sym == KC.kinetic_kernel(S_loss_sym, 1)

        # Coherent 2-to-2 elastic scattering (order 2) in SymmetricRAK vs AsymmetricRAK
        S_g_sym = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        S_g_asym = change_basis(S_g_sym, AsymmetricRAK())

        Σ_g_sym = self_energy(S_g_sym, 2)
        Σ_g_asym = self_energy(S_g_asym, 2)
        C_g_sym = KC.kinetic_kernel(Σ_g_sym; pinch=RegularPinch())
        C_g_asym = KC.kinetic_kernel(Σ_g_asym; pinch=RegularPinch())
        @test !isempty(C_g_sym)
        @test C_g_sym == C_g_asym

        # Pinch contract: AllPinch() preserves both branches, regular_branch matches RegularPinch()
        R_all = KC.kinetic_kernel(Σ_g_sym; pinch=AllPinch())
        @test regular_branch(R_all) == C_g_sym
        pb = pinch_branch(R_all)
        @test hasproperty(pb, :blocked) && hasproperty(pb, :unresolved)
        @test_throws TypeError KC.kinetic_kernel(Σ_g_sym; pinch=:bogus)
    end

    @testset "Algebraic CollisionKernel, multi-coupling sectors, per-channel dilute & classical limits" begin
        @params g γ κ
        @qfields b::Boson

        S_1body = lindblad_action(b => κ)
        S_2body = lindblad_action(b^2 => γ)
        S_g = keldysh_action(-(g // 2) * bar(b)^2 * b^2)

        C1 = KC.kinetic_kernel(S_1body, 1)
        C2 = KC.kinetic_kernel(self_energy(S_2body, 1))
        Cg = KC.kinetic_kernel(self_energy(S_g, 2); pinch=RegularPinch())

        # Algebraic +, -, scalar *, sector/getindex/coeff
        C_tot = C1 + C2
        @test length(C_tot) == length(C1) + length(C2)
        @test C_tot[κ] == C1
        @test C_tot[γ] == C2
        @test sector(C_tot, γ) == C2
        c_gamma = coeff(C_tot, γ)
        @test length(c_gamma) == length(C2)
        @test c_gamma != C2
        @test all(sec -> isone(KC.parameters(sec)), keys(c_gamma.terms))
        @test iszero(C_tot - C1 - C2)
        @test 2 * C2 == C2 + C2

        # Per-channel dilute_limit preserves BOTH 1-body (deg 1) AND 2-body (deg 2)!
        C_dil_combined = dilute_limit(C_tot)
        @test !isempty(C_dil_combined[κ])
        @test !isempty(C_dil_combined[γ])
        @test C_dil_combined[γ] == C2

        # On 2-to-2 elastic scattering: per-sector dilute keeps min_deg, classical keeps max_deg
        # (and the 2-to-2 on-shell scattering sector has dilute deg 2 vs classical deg 3!)
        C_g_dil = dilute_limit(Cg)
        C_g_cl = classical_limit(Cg)
        @test !isempty(C_g_dil) && !isempty(C_g_cl)
        has_2to2 = false
        for (sec, poly) in Cg
            dmin = minimum(m -> length(first(m)), poly)
            dmax = maximum(m -> length(first(m)), poly)
            @test all(m -> length(first(m)) == dmin, C_g_dil.terms[sec])
            @test all(m -> length(first(m)) == dmax, C_g_cl.terms[sec])
            if !isempty(sec.support.shells) &&
                isempty(sec.support.principal_values) &&
                dmin == 2 &&
                dmax == 3
                has_2to2 = true
            end
        end
        @test has_2to2
    end

    @testset "Scalar & Matrix WignerJet (Orders 0, 1, 2), Minkowski signature & Rashba KB LHS" begin
        # 1. Minkowski signature (+1, -1) on (T, R) vs (ω, p) with Tuple AND Vector gradients:
        #    G0_inv = ω - (p^2/2 + V(R)) => dX = (0, -V'(R)), dp = (1, -p)
        #    {G0_inv, F}_Minkowski = ∂_T F + p ∂_R F - V'(R) ∂_p F
        Vp = 0.7
        p_val = 1.4
        G0_inv_mink = WignerJet(
            0.5, (0.0, -Vp), (1.0, -p_val); signature=MetricKind.MinkowskiMostlyMinus
        )
        F_mink = WignerJet(
            2.0, (0.3, -0.4), (0.1, 0.8); signature=MetricKind.MinkowskiMostlyMinus
        )
        pb_mink = poisson_bracket(G0_inv_mink, F_mink)
        @test isapprox(pb_mink, 0.3 + p_val * (-0.4) - Vp * 0.8; atol=1e-13)
        G0_inv_vec = WignerJet(
            0.5, [0.0, -Vp], [1.0, -p_val]; signature=MetricKind.MinkowskiMostlyMinus
        )
        F_vec = WignerJet(
            2.0, [0.3, -0.4], [0.1, 0.8]; signature=MetricKind.MinkowskiMostlyMinus
        )
        @test isapprox(poisson_bracket(G0_inv_vec, F_vec), pb_mink; atol=1e-13)
        @test isapprox(
            moyal_star(G0_inv_vec, F_vec; order=Val(1)),
            moyal_star(G0_inv_mink, F_mink; order=Val(1));
            atol=1e-13,
        )

        # 2. Keyword-only scalar kadanoff_baym_lhs matches Botermans-Malfliet cancellation
        M = WignerJet(1.3, (0.4, -0.2), (0.7, 0.3))
        Σ_R = WignerJet(
            0.5 - 0.3im, (-0.15 - 0.06im, 0.25 - 0.04im), (0.1 + 0.045im, -0.35 - 0.07im)
        )
        Γ = -2 * imag(Σ_R)
        G_R = inv(M + (im / 2) * Γ)
        F0 = 2.75
        G_K = keldysh_ansatz(G_R, WignerJet(F0, (0.0, 0.0), (0.0, 0.0)))
        Σ_K = keldysh_ansatz(Σ_R, WignerJet(F0, (0.0, 0.0), (0.0, 0.0)))
        G0_inv = M + hermitian_part(Σ_R)
        lhs_kw = kadanoff_baym_lhs(; G0_inv=G0_inv, G_R=G_R, G_K=G_K, Σ_R=Σ_R, Σ_K=Σ_K)
        @test abs(lhs_kw) < 1e-13

        # 3. Non-commutative 2x2 Rashba spin-orbit Matrix WignerJet!
        σx = ComplexF64[0 1; 1 0]
        σy = ComplexF64[0 -im; im 0]
        I2 = Matrix{ComplexF64}(I, 2, 2)
        α = 0.4
        # H(p) = (p^2/2) I + α (p_y σx - p_x σy), dX = 0, dp = (p_x I - α σy, p_y I + α σx)
        px, py = 0.6, -0.3
        H_val = 0.5 * (px^2 + py^2) * I2 + α * (py * σx - px * σy)
        H_dp = (px * I2 - α * σy, py * I2 + α * σx)
        Z2 = zeros(ComplexF64, 2, 2)
        H_jet = WignerJet(H_val, (Z2, Z2), H_dp)
        # Hermitian part preserves σy (unlike real()!)
        @test isapprox(hermitian_part(H_val), H_val; atol=1e-14)
        @test !isapprox(real(H_val), H_val; atol=1e-2)

        # Non-commutative matrix inverse: A * inv(A) == one(A) including derivatives!
        A_mat = WignerJet(
            ComplexF64[2.0 + 0.3im 0.4 - 0.2im; 0.1 + 0.5im 1.5 - 0.4im],
            (ComplexF64[0.1 0.2im; -0.1 0.3],),
            (ComplexF64[0.2 -0.1; 0.3im 0.1],),
        )
        @test isapprox(A_mat * inv(A_mat), one(A_mat); atol=1e-12)
        @test isapprox(inv(A_mat) * A_mat, one(A_mat); atol=1e-12)

        # Matrix equilibrium G_R = inv(ω I - H + i Γ/2), G_K = G_R F0 - F0 G_R'
        ω = 1.2
        γ0 = 0.25
        Σ_R_mat = WignerJet((-im * γ0 / 2) * I2, (Z2, Z2), (Z2, Z2))
        G0_inv_mat = WignerJet(ω * I2 - H_val, (Z2, Z2), (-H_dp[1], -H_dp[2]))
        G_R_mat = inv(G0_inv_mat - Σ_R_mat)
        F_eq_mat = WignerJet(F0 * I2, (Z2, Z2), (Z2, Z2))
        G_K_mat = keldysh_ansatz(G_R_mat, F_eq_mat)
        @test isapprox(G_K_mat.value + G_K_mat.value', Z2; atol=1e-13)
        Σ_K_mat = keldysh_ansatz(Σ_R_mat, F_eq_mat)
        lhs_mat = kadanoff_baym_lhs(;
            G0_inv=G0_inv_mat, G_R=G_R_mat, G_K=G_K_mat, Σ_R=Σ_R_mat, Σ_K=Σ_K_mat
        )
        @test norm(lhs_mat) < 1e-12

        # 4. Second-order Moyal star product (order = Val(2))
        jA2 = WignerJet(2.0, 0.5, 0.3, 0.4, 0.2, 0.6)
        jB2 = WignerJet(1.5, -0.2, 0.7, 0.8, -0.3, 0.5)
        star2 = moyal_star(jA2, jB2; order=Val(2))
        expected_star2 =
            2.0 * 1.5 + (im / 2) * (0.5 * 0.7 - 0.3 * (-0.2)) -
            (1 / 8) * (0.4 * 0.5 - 2 * 0.2 * (-0.3) + 0.6 * 0.8)
        @test isapprox(star2, expected_star2; atol=1e-13)
    end

    @testset "Quadrature Projection & Collective Mode Poles" begin
        # MomentumGrid projection on LinearizedCollisionIntegrandKernel
        @params γ
        @qfields b::Boson
        C_loss = KC.kinetic_kernel(lindblad_action(b^2 => γ), 1)
        lin_mom = linearize(C_loss, ADBoseDist(1.0, -1.0))
        grid = MomentumGrid(range(-1.5, 1.5; length=5))
        K_proj = project(lin_mom, (:n => Returns(1.0),); grid=grid)
        @test size(matrix(K_proj)) == (1, 1)
        @test matrix(K_proj)[1, 1] < 0.0

        # Unified collective_mode_poles on ResummedLine
        @qfields ψ::Fermion
        @kernels V
        Π = bubble(ψ, ψ)
        W = dyson_resum(V, Π; name=:W, channel=ChannelKind.ParticleHole)
        # Analytic pole: 1 - 0.5 / (Ω - (1.0 - 0.2im)) = 0 => Ω = 1.5 - 0.2im
        poles = collective_mode_poles(
            W; denominator=Ω -> 1 - 0.5 / (Ω - (1.0 - 0.2im)), guesses=[1.4 - 0.1im]
        )
        @test length(poles) == 1
        @test isapprox(complex(poles[1]), 1.5 - 0.2im; atol=1e-11)
    end

    @testset "Contour Core: Zero-Matsubara KeldyshStorage, Thermal KMS, Gregory & compile(Σ, grid)" begin
        # Zero Matsubara fields on KeldyshStorage
        @test fieldnames(KC.KeldyshStorage) == (:retarded, :advanced, :lesser, :greater)
        @test length(fieldnames(KC.KPStorage)) == 7

        # Exact KMS thermal propagator on KonstantinovPerelContour
        β = 2.0
        kp = KonstantinovPerelContour(β)
        grid_kp = ContourGrid(kp; nt=8, dt=0.1, nτ=17)
        G_ferm = thermal_propagator(grid_kp, Fermion; energy=0.7)
        G_bos = thermal_propagator(grid_kp, Boson; energy=0.7)
        @test G_ferm.storage isa KC.KPStorage
        @test KC.check_kms_boundary(
            Fermion;
            gm_tau=G_ferm[Matsubara][5, end],
            gm_tau_plus_beta=G_ferm[Matsubara][5, 1],
            g_rm_0=G_ferm[RightMixing][:, 1],
            g_lesser_t0=G_ferm[Lesser][:, 1],
            g_rm_beta=G_ferm[RightMixing][:, end],
            g_greater_t0=G_ferm[Greater][:, 1],
            g_lm_0=G_ferm[LeftMixing][1, :],
            g_greater_t0_left=G_ferm[Greater][1, :],
            g_lm_beta=G_ferm[LeftMixing][end, :],
            g_lesser_t0_left=G_ferm[Lesser][1, :],
            atol=1e-12,
        )
        @test KC.check_kms_boundary(
            Boson;
            gm_tau=G_bos[Matsubara][5, end],
            gm_tau_plus_beta=G_bos[Matsubara][5, 1],
            g_rm_0=G_bos[RightMixing][:, 1],
            g_lesser_t0=G_bos[Lesser][:, 1],
            g_rm_beta=G_bos[RightMixing][:, end],
            g_greater_t0=G_bos[Greater][:, 1],
            g_lm_0=G_bos[LeftMixing][1, :],
            g_greater_t0_left=G_bos[Greater][1, :],
            g_lm_beta=G_bos[LeftMixing][end, :],
            g_lesser_t0_left=G_bos[Lesser][1, :],
            atol=1e-12,
        )

        # Gregory quadrature exactness on cubic polynomial integrand (O(h^4)!)
        grid_kel = ContourGrid(KeldyshContour(); nt=10, dt=0.2)
        ts = grid_kel.times
        # A^R(t, s) = s^2, B^R(s, t') = s => ∫_{t_1}^{t_8} s^3 ds = t_8^4 / 4
        AR = ComplexF64[i >= j ? ts[j]^2 : 0.0 for i in 1:10, j in 1:10]
        BR = ComplexF64[i >= j ? ts[i] : 0.0 for i in 1:10, j in 1:10]
        Z10 = zeros(ComplexF64, 10, 10)
        A_blk = ContourBlock(
            KeldyshContour(), Fermion; retarded=AR, advanced=Z10, lesser=Z10, greater=Z10
        )
        B_blk = ContourBlock(
            KeldyshContour(), Fermion; retarded=BR, advanced=Z10, lesser=Z10, greater=Z10
        )
        @test A_blk.storage isa KC.KeldyshStorage
        sl = langreth_convolution_slice(A_blk, B_blk, grid_kel, 8; order=3)
        @test isapprox(sl.retarded[1], ts[8]^4 / 4; atol=1e-12)

        # KP contour slice includes vertical Matsubara mixing integral
        sl_kp = langreth_convolution_slice(G_ferm, G_ferm, grid_kp, 6; order=3)
        @test length(sl_kp.retarded) == 6
        @test length(sl_kp.right_mixing) == length(grid_kp.taus)

        # compile(Σ, grid): splits 1-time HF tadpole and 2-time 2nd-Born sunset on KP contour
        @params g
        @qfields b::Boson
        Sg = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        Σ_12 = self_energy(Sg, 1:2; skeleton=true)
        Σ_fn_kp = compile(Σ_12, grid_kp; params=(g=0.5,))
        res_kp = Σ_fn_kp(G_bos)
        @test length(res_kp.hf) == length(grid_kp.times)
        @test any(!iszero, res_kp.hf)
        @test res_kp.corr isa ContourBlock{<:KonstantinovPerelContour,Boson}
        @test any(!iszero, res_kp.corr[Lesser])
        @test any(!iszero, res_kp.corr[Matsubara])
        @test isapprox(
            res_kp.corr[Matsubara][1, 1], -im * res_kp.corr[Greater][1, 1]; rtol=1e-12
        )

        # Real-boson CompiledContourSelfEnergy: SymmetricRAK == ContourPM + ForwardDiff w.r.t. coupling
        @qfields ϕ_r::RealBoson
        @params λ_r::Real
        S_r_sym = keldysh_action(-(λ_r / 24) * ϕ_r^4; basis=SymmetricRAK())
        S_r_pm = keldysh_action(-(λ_r / 24) * ϕ_r^4; basis=ContourPM())
        fn_r_sym = compile(self_energy(S_r_sym, 1:2; skeleton=true), grid_kp)
        fn_r_pm = compile(self_energy(S_r_pm, 1:2; skeleton=true), grid_kp)
        G_real_kp = thermal_propagator(grid_kp, RealBoson; energy=1.1)
        out_r_sym = fn_r_sym(G_real_kp; params=(λ_r=0.6,))
        out_r_pm = fn_r_pm(G_real_kp; params=(λ_r=0.6,))
        @test isapprox(out_r_sym.hf, out_r_pm.hf; rtol=1e-12)
        @test isapprox(out_r_sym.corr[Lesser], out_r_pm.corr[Lesser]; rtol=1e-12)
        @test isapprox(out_r_sym.corr[Matsubara], out_r_pm.corr[Matsubara]; rtol=1e-12)
        f_cse_ad(lv) = begin
            res = fn_r_sym(G_real_kp; params=(λ_r=lv[1],))
            return real(res.hf[1]) + imag(res.corr[Lesser][1, 1])
        end
        g_cse_ad = ForwardDiff.gradient(f_cse_ad, [0.6])
        h_cse = 1e-6
        g_cse_fd = (f_cse_ad([0.6 + h_cse]) - f_cse_ad([0.6 - h_cse])) / (2 * h_cse)
        @test isapprox(g_cse_ad[1], g_cse_fd; rtol=1e-7)
    end

    @testset "Two-Tier Compilation, Safety Guard, emit_code & ForwardDiff AD" begin
        @params g γ
        @qfields b::Boson
        Sg = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        Σ = self_energy(Sg, 1)

        # Safety guard: propagator-less evaluate(::DiagramExpr, momenta) MUST throw ArgumentError
        @test_throws ArgumentError evaluate(Σ, (0.5, 0.2))

        G_funcs = (
            R=p -> inv(p^2 + 0.5 + 0.1im),
            A=p -> inv(p^2 + 0.5 - 0.1im),
            K=p -> -im * 0.2 / ((p^2 + 0.5)^2 + 0.01),
        )
        plan = KC.compile_callbacks(Σ; G=G_funcs, component=Retarded, include_measure=true)
        @test !isempty(KC.ext_vars(plan))
        @test !isempty(KC.loop_vars(plan))
        @test KC.param_vars(plan) == [:g]

        # Positional Integrals.jl-ready call == keyword interactive call
        @test KC.ext_vars(plan) == [:q]
        @test KC.loop_vars(plan) == [:l1]
        val_pos = plan([0.3], (q=0.5, g=1.2))
        val_kw = plan(; q=0.5, l1=0.3, g=1.2)
        @test isapprox(val_pos, val_kw; atol=1e-14)

        # ForwardDiff gradient through CompiledPlan (loop momentum AND coupling g!)
        f_u(u) = real(plan(u, (q=0.5, g=1.2)))
        grad_u = ForwardDiff.gradient(f_u, [0.3])
        fd_u = (f_u([0.3 + 1e-6]) - f_u([0.3 - 1e-6])) / 2e-6
        @test isapprox(grad_u[1], fd_u; rtol=1e-7)

        f_g(gv) = real(plan([0.3], (q=0.5, g=gv[1])))
        grad_g = ForwardDiff.gradient(f_g, [1.2])
        fd_g = (f_g([1.2 + 1e-6]) - f_g([1.2 - 1e-6])) / 2e-6
        @test isapprox(grad_g[1], fd_g; rtol=1e-7)

        # ForwardDiff through BackgroundStyle (ADBoseDist) and Lorentzian
        C_loss = KC.kinetic_kernel(lindblad_action(b^2 => γ), 1)
        poly_loss = only(values(C_loss.terms))
        f_beta(x) = real(evaluate(poly_loss, ADBoseDist(x[1], -0.5), (0.4, 0.8)))
        grad_beta = ForwardDiff.gradient(f_beta, [1.2])
        fd_beta = (f_beta([1.2 + 1e-6]) - f_beta([1.2 - 1e-6])) / 2e-6
        @test isapprox(grad_beta[1], fd_beta; rtol=1e-7)

        f_lor(x) = evaluate(Lorentzian(x[1], x[2], 1.0), 1.3)
        grad_lor = ForwardDiff.gradient(f_lor, [1.0, 0.25])
        fd_lor1 = (f_lor([1.0 + 1e-6, 0.25]) - f_lor([1.0 - 1e-6, 0.25])) / 2e-6
        fd_lor2 = (f_lor([1.0, 0.25 + 1e-6]) - f_lor([1.0, 0.25 - 1e-6])) / 2e-6
        @test isapprox(grad_lor[1], fd_lor1; rtol=1e-7)
        @test isapprox(grad_lor[2], fd_lor2; rtol=1e-7)

        # Tier 2: CompiledCollision SciML ODE (du, u, p, t) + AD Jacobian vs central FD
        grid = MomentumGrid(range(-1.0, 1.0; length=5))
        rhs! = KC.compile_kernel(
            C_loss; grid=grid, dispersion=p -> p^2 / 2, params=(γ=0.5,)
        )
        u0 = [0.2, 0.5, 0.8, 0.5, 0.2]
        du_ip = similar(u0)
        rhs!(du_ip, u0, (γ=0.5,), 0.0)
        du_op = rhs!(u0, (γ=0.5,))
        @test isapprox(du_ip, du_op; atol=1e-14)
        @test all(x -> x < 0.0, du_op)  # 2-body loss strictly decays occupations!
        J_ad = ForwardDiff.jacobian(u -> rhs!(u, (γ=0.5,)), u0)
        @test size(J_ad) == (5, 5)
        h_fd = 1e-6
        J_fd = similar(J_ad)
        for j in 1:5
            up_v = copy(u0)
            um_v = copy(u0)
            up_v[j] += h_fd
            um_v[j] -= h_fd
            J_fd[:, j] = (rhs!(up_v, (γ=0.5,)) - rhs!(um_v, (γ=0.5,))) / (2 * h_fd)
        end
        @test isapprox(J_ad, J_fd; rtol=1e-7, atol=1e-10)

        # 2D and 3D CompiledPlan + ForwardDiff.gradient + Retarded instance vs type
        G_multi = (comp, _fam, p) -> begin
            r2 = sum(abs2, p)
            if comp isa Retarded
                return inv(r2 + 0.5 + 0.2im)
            elseif comp isa Advanced
                return inv(r2 + 0.5 - 0.2im)
            else
                return -0.4im / ((r2 + 0.5)^2 + 0.04)
            end
        end
        plan_2d = KC.compile_callbacks(Σ; G=G_multi, component=Retarded(), spatial_dim=2)
        plan_2d_R = KC.compile_callbacks(Σ; G=G_multi, component=Retarded, spatial_dim=2)
        @test isapprox(
            plan_2d([0.3, -0.2], (q=(0.5, 0.1), g=1.2)),
            plan_2d_R([0.3, -0.2], (q=(0.5, 0.1), g=1.2));
            atol=1e-14,
        )
        f_2d(u) = real(plan_2d(u, (q=(0.5, 0.1), g=1.2)))
        g_2d_ad = ForwardDiff.gradient(f_2d, [0.3, -0.2])
        g_2d_fd = [
            (f_2d([0.3 + h_fd, -0.2]) - f_2d([0.3 - h_fd, -0.2])) / (2 * h_fd),
            (f_2d([0.3, -0.2 + h_fd]) - f_2d([0.3, -0.2 - h_fd])) / (2 * h_fd),
        ]
        @test isapprox(g_2d_ad, g_2d_fd; rtol=1e-7)

        plan_3d = KC.compile_callbacks(Σ; G=G_multi, component=Retarded, spatial_dim=3)
        f_3d(u) = real(plan_3d(u, (q=(0.2, -0.1, 0.4), g=1.2)))
        g_3d_ad = ForwardDiff.gradient(f_3d, [0.1, -0.3, 0.2])
        g_3d_fd = [
            (f_3d([0.1 + h_fd, -0.3, 0.2]) - f_3d([0.1 - h_fd, -0.3, 0.2])) / (2 * h_fd),
            (f_3d([0.1, -0.3 + h_fd, 0.2]) - f_3d([0.1, -0.3 - h_fd, 0.2])) / (2 * h_fd),
            (f_3d([0.1, -0.3, 0.2 + h_fd]) - f_3d([0.1, -0.3, 0.2 - h_fd])) / (2 * h_fd),
        ]
        @test isapprox(g_3d_ad, g_3d_fd; rtol=1e-7)

        # CompiledCollision ForwardDiff w.r.t. dispersion mass and Lorentzian width + 2D grid
        C_el = KC.kinetic_kernel(Sg, 2)
        @test iszero(project(C_el, KC.NumberMoment()))
        @test iszero(project(C_el, KC.EnergyMoment()))
        @test !iszero(project(C_loss, KC.NumberMoment()))
        @test iszero(project(C_el - C_el, KC.NumberMoment()))
        @test iszero(project(KC.kinetic_kernel(Sg, 1), KC.NumberMoment()))
        grid_1d = MomentumGrid(collect(range(-1.5, 1.5; length=7)))
        u_el = [0.2 + 0.5 * exp(-k[1]^2) for k in grid_1d.points]
        f_mw(x) = begin
            m_val, w_val = x[1], x[2]
            cc_mw = KC.compile_kernel(
                C_el;
                grid=grid_1d,
                dispersion=k -> sum(abs2, k) / (2 * m_val),
                width=w_val,
                params=(g=0.5,),
            )
            return sum(abs2, cc_mw(u_el, (g=0.5,)))
        end
        g_mw_ad = ForwardDiff.gradient(f_mw, [1.2, 0.3])
        g_mw_fd = [
            (f_mw([1.2 + h_fd, 0.3]) - f_mw([1.2 - h_fd, 0.3])) / (2 * h_fd),
            (f_mw([1.2, 0.3 + h_fd]) - f_mw([1.2, 0.3 - h_fd])) / (2 * h_fd),
        ]
        @test isapprox(g_mw_ad, g_mw_fd; rtol=1e-6)

        pts_2d = [(kx, ky) for kx in (-1.0, 0.0, 1.0) for ky in (-1.0, 0.0, 1.0)]
        grid_2d = MomentumGrid(pts_2d; weights=fill(1.0, length(pts_2d)))
        cc_2d = KC.compile_kernel(
            C_el;
            grid=grid_2d,
            dispersion=k -> 0.5 * (k[1]^2 + k[2]^2),
            width=0.4,
            params=(g=0.5,),
        )
        u_2d = [0.3 * exp(-(p[1]^2 + 2.0 * p[2]^2)) for p in grid_2d.points]
        du_2d = cc_2d(u_2d, (g=0.5,))
        @test maximum(abs, du_2d) > 1e-6
        @test abs(sum(du_2d)) < 1e-12 * maximum(abs, du_2d)

        # emit_code produces valid parseable Julia code
        src_code = KC.emit_code(plan)
        @test occursin("function eval_self_energy", src_code)
        @test Meta.parse(src_code) isa Expr
    end
end
