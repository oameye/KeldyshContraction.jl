using Test
using LinearAlgebra
using ForwardDiff
using KeldyshContraction
import KeldyshContraction as KC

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
        S_loss_sym = lindblad_action(b^2, γ)
        S_loss_asym = change_basis(S_loss_sym, AsymmetricRAK())

        Σ_loss_sym = KC.self_energy_diagram(S_loss_sym, 1)
        Σ_loss_asym = KC.self_energy_diagram(S_loss_asym, 1)

        ΣW_sym = wigner_transform(Σ_loss_sym; gradient_order=Val(0))
        @test ΣW_sym isa KC.DiagramExpr{KC.WignerRep{0},KC.SelfEnergyRole}
        @test length(ΣW_sym) == length(Σ_loss_sym)

        C_loss_sym = collision_kernel(Σ_loss_sym)
        C_loss_asym = collision_kernel(Σ_loss_asym)
        @test C_loss_sym == C_loss_asym
        # Exact match against legacy collision_kernel(S_loss_sym, 1) (including -4 n_k n_q & vacuum cancellation!)
        @test C_loss_sym == collision_kernel(S_loss_sym, 1)

        # Coherent 2-to-2 elastic scattering (order 2) in SymmetricRAK vs AsymmetricRAK
        S_g_sym = coherent_action((g // 2) * bar(b)^2 * b^2)
        S_g_asym = change_basis(S_g_sym, AsymmetricRAK())

        Σ_g_sym = KC.self_energy_diagram(S_g_sym, 2)
        Σ_g_asym = KC.self_energy_diagram(S_g_asym, 2)
        C_g_sym = collision_kernel(Σ_g_sym; pinch=:regular)
        C_g_asym = collision_kernel(Σ_g_asym; pinch=:regular)
        @test !isempty(C_g_sym)
        @test C_g_sym == C_g_asym

        # Pinch contract: :all preserves both branches, regular_branch matches :regular
        R_all = collision_kernel(Σ_g_sym; pinch=:all)
        @test regular_branch(R_all) == C_g_sym
        pb = pinch_branch(R_all)
        @test hasproperty(pb, :blocked) && hasproperty(pb, :unresolved)
        @test_throws ArgumentError collision_kernel(Σ_g_sym; pinch=:bogus)
    end

    @testset "Algebraic CollisionKernel, multi-coupling sectors, per-channel dilute & classical limits" begin
        @params g γ κ
        @qfields b::Boson

        S_1body = lindblad_action(b, κ)
        S_2body = lindblad_action(b^2, γ)
        S_g = coherent_action((g // 2) * bar(b)^2 * b^2)

        C1 = collision_kernel(KC.self_energy_diagram(S_1body, 1))
        C2 = collision_kernel(KC.self_energy_diagram(S_2body, 1))
        Cg = collision_kernel(KC.self_energy_diagram(S_g, 2); pinch=:regular)

        # Algebraic +, -, scalar *, sector/getindex/coeff
        C_tot = C1 + C2
        @test length(C_tot) == length(C1) + length(C2)
        @test C_tot[κ] == C1
        @test C_tot[γ] == C2
        @test coeff(C_tot, γ) == C2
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
        # 1. Minkowski signature (+1, -1) on (T, R) vs (ω, p):
        #    G0_inv = ω - (p^2/2 + V(R)) => dX = (0, -V'(R)), dp = (1, -p)
        #    {G0_inv, F}_Minkowski = ∂_T F + p ∂_R F - V'(R) ∂_p F
        Vp = 0.7
        p_val = 1.4
        G0_inv_mink = WignerJet(0.5, (0.0, -Vp), (1.0, -p_val); signature=:minkowski)
        F_mink = WignerJet(2.0, (0.3, -0.4), (0.1, 0.8); signature=:minkowski)
        pb_mink = poisson_bracket(G0_inv_mink, F_mink)
        @test isapprox(pb_mink, 0.3 + p_val * (-0.4) - Vp * 0.8; atol=1e-13)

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

    @testset "4-Way FrequencyIntegrationStyle, MultiPole, diagonalize_bands, Quadrature & Poles" begin
        @test KC.frequency_integration_style(Quasiparticle()) === KC.ExactDeltaFrequency()
        @test KC.frequency_integration_style(Lorentzian(1.0, 0.2)) ===
            KC.AnalyticPoleFrequency()
        @test KC.frequency_integration_style(MultiPole([1.0], [0.2], [1.0])) ===
            KC.AnalyticPoleFrequency()
        @test KC.frequency_integration_style(TabulatedSpectral([0.0, 1.0], [1.0, 2.0])) ===
            KC.NumericQuadratureFrequency()
        sc = SelfConsistentSpectral(Lorentzian(1.0, 0.2), (m, _) -> m)
        @test KC.frequency_integration_style(sc) === KC.NumericQuadratureFrequency()
        @test isapprox(evaluate(sc, 1.0), evaluate(Lorentzian(1.0, 0.2), 1.0); atol=1e-13)

        # MultiPole with matrix band projectors via diagonalize_bands
        H2 = ComplexF64[1.0 0.3im; -0.3im 2.0]
        bands = KC.diagonalize_bands(H2)
        @test length(bands.energies) == 2
        @test isapprox(
            KC.diagonalize_bands(H2, bands.eigenvectors),
            Diagonal(bands.energies);
            atol=1e-13,
        )
        mp_mat = MultiPole(bands.energies, [0.2, 0.4], bands.projectors)
        A_mat = KC.spectral_density(mp_mat, 1.5)
        @test size(A_mat) == (2, 2)
        @test isapprox(A_mat, A_mat'; atol=1e-13)
        @test length(KC.spectral_poles(mp_mat)) == 2

        # TabulatedSpectral interpolation & support
        tab = TabulatedSpectral([0.0, 1.0, 2.0], [0.0, 2.0, 1.0])
        @test KC.spectral_support(tab) == (0.0, 2.0)
        @test isapprox(evaluate(tab, 0.5), 1.0; atol=1e-13)
        @test isapprox(evaluate(tab, 1.5), 1.5; atol=1e-13)

        # MomentumQuadrature projection on LinearizedCollisionIntegrandKernel
        @params γ
        @qfields b::Boson
        C_loss = collision_kernel(lindblad_action(b^2, γ), 1)
        lin_mom = linearize(C_loss, ADBoseDist(1.0, -1.0))
        quad = MomentumQuadrature(range(-1.5, 1.5; length=5))
        K_proj = project(lin_mom, (:n => Returns(1.0),); quadrature=quad)
        @test size(matrix(K_proj)) == (1, 1)
        @test matrix(K_proj)[1, 1] < 0.0

        # Unified collective_mode_poles on ResummedPropagator
        @qfields ψ::Fermion
        @kernels V
        Π = bubble(ψ, ψ)
        W = rpa_propagator(V, Π; channel=:ph)
        # Analytic pole: 1 - 0.5 / (Ω - (1.0 - 0.2im)) = 0 => Ω = 1.5 - 0.2im
        poles = collective_mode_poles(
            W; denominator=Ω -> 1 - 0.5 / (Ω - (1.0 - 0.2im)), guesses=[1.4 - 0.1im]
        )
        @test length(poles) == 1
        @test isapprox(complex(poles[1]), 1.5 - 0.2im; atol=1e-11)
    end

    @testset "Contour Core: Zero-Matsubara KeldyshStorage, Thermal KMS, Gregory & compile_contour" begin
        # Zero Matsubara fields on KeldyshStorage
        @test fieldnames(KC.KeldyshStorage) == (:retarded, :advanced, :lesser, :greater)
        @test length(fieldnames(KC.KPStorage)) == 7
        otoc_st = KC.OTOCStorage(2, fill(1.0 + 0im, 4, 4))
        @test size(otoc_st.blocks) == (4, 4)

        # Exact KMS thermal propagator on KonstantinovPerelContour
        β = 2.0
        kp = KonstantinovPerelContour(β)
        grid_kp = ContourGrid(kp; nt=8, dt=0.1, nτ=17)
        G_ferm = thermal_propagator(grid_kp, Fermion; energy=0.7)
        G_bos = thermal_propagator(grid_kp, Boson; energy=0.7)
        @test G_ferm.storage isa KC.KPStorage
        @test KC.check_kms_boundary(
            Fermion;
            gm_tau=G_ferm[:matsubara][5, end],
            gm_tau_plus_beta=G_ferm[:matsubara][5, 1],
            g_rm_0=G_ferm[:right_mixing][:, 1],
            g_lesser_t0=G_ferm[:lesser][:, 1],
            g_rm_beta=G_ferm[:right_mixing][:, end],
            g_greater_t0=G_ferm[:greater][:, 1],
            g_lm_0=G_ferm[:left_mixing][1, :],
            g_greater_t0_left=G_ferm[:greater][1, :],
            g_lm_beta=G_ferm[:left_mixing][end, :],
            g_lesser_t0_left=G_ferm[:lesser][1, :],
            atol=1e-12,
        )
        @test KC.check_kms_boundary(
            Boson;
            gm_tau=G_bos[:matsubara][5, end],
            gm_tau_plus_beta=G_bos[:matsubara][5, 1],
            g_rm_0=G_bos[:right_mixing][:, 1],
            g_lesser_t0=G_bos[:lesser][:, 1],
            g_rm_beta=G_bos[:right_mixing][:, end],
            g_greater_t0=G_bos[:greater][:, 1],
            g_lm_0=G_bos[:left_mixing][1, :],
            g_greater_t0_left=G_bos[:greater][1, :],
            g_lm_beta=G_bos[:left_mixing][end, :],
            g_lesser_t0_left=G_bos[:lesser][1, :],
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

        # compile_contour: splits 1-time HF tadpole and 2-time 2nd-Born sunset on KP contour
        @params g
        @qfields b::Boson
        Sg = coherent_action((g // 2) * bar(b)^2 * b^2)
        Σ_12 = KC.self_energy_diagram(Sg, 1:2)
        Σ_fn_kp = compile_contour(Σ_12, grid_kp; params=(g=0.5,))
        res_kp = Σ_fn_kp(G_bos)
        @test length(res_kp.hf) == length(grid_kp.times)
        @test any(!iszero, res_kp.hf)
        @test res_kp.corr isa ContourBlock{<:KonstantinovPerelContour,Boson}
        @test any(!iszero, res_kp.corr[:lesser])
        @test any(!iszero, res_kp.corr[:matsubara])
    end

    @testset "Two-Tier Compilation, Safety Guard, emit_code & ForwardDiff AD" begin
        @params g γ
        @qfields b::Boson
        Sg = coherent_action((g // 2) * bar(b)^2 * b^2)
        Σ = KC.self_energy_diagram(Sg, 1)

        # Safety guard: propagator-less evaluate(::DiagramExpr, momenta) MUST throw ArgumentError
        @test_throws ArgumentError evaluate(Σ, (0.5, 0.2))

        G_funcs = (
            R=p -> inv(p^2 + 0.5 + 0.1im),
            A=p -> inv(p^2 + 0.5 - 0.1im),
            K=p -> -im * 0.2 / ((p^2 + 0.5)^2 + 0.01),
        )
        plan = compile(Σ; G=G_funcs, component=:R, include_measure=true)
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

        # ForwardDiff through BackgroundStyle (ADBoseDist) and MultiPole / Lorentzian
        C_loss = collision_kernel(lindblad_action(b^2, γ), 1)
        poly_loss = only(values(C_loss.terms))
        f_beta(x) = real(evaluate(poly_loss, ADBoseDist(x[1], -0.5), (0.4, 0.8)))
        grad_beta = ForwardDiff.gradient(f_beta, [1.2])
        fd_beta = (f_beta([1.2 + 1e-6]) - f_beta([1.2 - 1e-6])) / 2e-6
        @test isapprox(grad_beta[1], fd_beta; rtol=1e-7)

        f_mp(x) = evaluate(MultiPole([x[1], 2.0], [x[2], 0.3], [1.0, 0.5]), 1.3)
        grad_mp = ForwardDiff.gradient(f_mp, [1.0, 0.25])
        fd_mp1 = (f_mp([1.0 + 1e-6, 0.25]) - f_mp([1.0 - 1e-6, 0.25])) / 2e-6
        fd_mp2 = (f_mp([1.0, 0.25 + 1e-6]) - f_mp([1.0, 0.25 - 1e-6])) / 2e-6
        @test isapprox(grad_mp[1], fd_mp1; rtol=1e-7)
        @test isapprox(grad_mp[2], fd_mp2; rtol=1e-7)

        # Tier 2: CompiledCollision SciML ODE (du, u, p, t) + AD Jacobian
        grid = MomentumGrid(range(-1.0, 1.0; length=5))
        rhs! = compile(C_loss; grid=grid, dispersion=p -> p^2 / 2, params=(γ=0.5,))
        u0 = [0.2, 0.5, 0.8, 0.5, 0.2]
        du_ip = similar(u0)
        rhs!(du_ip, u0, (γ=0.5,), 0.0)
        du_op = rhs!(u0, (γ=0.5,))
        @test isapprox(du_ip, du_op; atol=1e-14)
        @test all(x -> x < 0.0, du_op)  # 2-body loss strictly decays occupations!
        J_ad = ForwardDiff.jacobian(u -> rhs!(u, (γ=0.5,)), u0)
        @test size(J_ad) == (5, 5)
        @test all(isfinite, J_ad)

        # emit_code produces valid parseable Julia code
        src_code = KC.emit_code(plan)
        @test occursin("function eval_self_energy", src_code)
        @test Meta.parse(src_code) isa Expr
    end
end
