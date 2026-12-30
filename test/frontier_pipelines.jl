using Test
using LinearAlgebra
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction:
    msr_action,
    shift,
    nambu_self_energy,
    PropagatorRule,
    RegularPinch,
    evaluate,
    project,
    Lorentzian,
    WignerJet,
    MomentumGrid

@testset "PR 3: Frontier Many-Body, Non-Markovian & Kinetic Pipelines" begin
    @testset "1. Periodic Brillouin-Zone & 2D/3D Radial MomentumGrid" begin
        # Periodic 1D lattice Brillouin zone conserves total number strictly (including umklapp!)
        @params g::Real
        @qfields ψ::Boson
        C_el = collision_kernel(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 2)
        ks_bz = collect(range(-pi, pi; length=13))[1:12] # uniform 12-site BZ [-π, π)
        grid_bz = MomentumGrid(ks_bz; periodic=true)
        @test grid_bz.periodic
        cc_bz = compile(
            C_el; grid=grid_bz, dispersion=k -> -2.0 * cos(k), params=(g=0.5,), width=0.25
        )
        u0 = [0.4 + 0.3 * cos(k) + 0.1 * sin(2k) for k in ks_bz]
        du = cc_bz(u0)
        @test length(du) == length(ks_bz)
        @test isapprox(sum(grid_bz.weights .* du), 0.0; atol=1e-11)

        # 2D and 3D radial momentum grids carry exact spherical shell Jacobian weights
        ks_r = collect(range(0.0, 2.0; length=9))
        g2d = KC.radial_momentum_grid(ks_r; dim=2)
        g3d = KC.radial_momentum_grid(ks_r; dim=3)
        @test g2d.measure_factor == 1.0
        @test g3d.measure_factor == 1.0
        # ∫_0^2 (k dk / 2π) = 2^2 / (4π) = 1/π; ∫_0^2 (k^2 dk / 2π^2) = 8 / (6π^2) = 4/(3π^2)
        @test isapprox(sum(g2d.weights), 1 / pi; rtol=0.05)
        @test isapprox(sum(g3d.weights), 4 / (3 * pi^2); rtol=0.08)
    end

    @testset "2. Elastic Quenched Disorder, Colored Bath & Non-Local V(q) Kinetics" begin
        @params u_imp::Real g::Real
        @qfields ψ::Fermion V_imp::KC.QuenchedDisorder
        @coords x y
        @kernels V_stat D_bath(retarded=true)

        # 2a. Elastic quenched disorder Born collision kernel
        S_imp = keldysh_action(-u_imp * V_imp * bar(ψ) * ψ)
        Σ_imp = self_energy(S_imp, 2; target=ψ)
        C_imp = collision_kernel(Σ_imp)
        @test !isempty(C_imp)
        @test KC.check_conservation(C_imp; moments=(KC.NumberMoment(), KC.EnergyMoment())).passed
        @test KC.check_detailed_balance(C_imp).passed

        # 2b. Colored-bath D(ω, q) Golden-Rule collision kernel from influence_action
        S_bath = influence_action(D_bath(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_bath = self_energy(S_bath, 1; target=ψ)
        C_bath = collision_kernel(Σ_bath)
        @test !isempty(C_bath)
        @test KC.check_detailed_balance(C_bath).passed

        # 2c. Non-local static potential V(x - y) -> NonlocalCollisionKernel & compile(..., V=q->...)
        S_v = keldysh_action(-g * V_stat(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_v2 = self_energy(S_v, 2; target=ψ)
        C_nl = collision_kernel(Σ_v2; pinch=RegularPinch())
        @test C_nl isa KC.NonlocalCollisionKernel
        @test !isempty(C_nl)
        grid_v = MomentumGrid(collect(range(-1.0, 1.0; length=5)))
        cc_nl = compile(
            C_nl;
            grid=grid_v,
            dispersion=k -> k^2,
            V=q -> 1.0 / (q^2 + 0.5),
            params=(g=0.2,),
            width=0.2,
        )
        u_f = [0.2, 0.4, 0.6, 0.4, 0.2]
        du_nl = cc_nl(u_f)
        @test length(du_nl) == 5
        @test all(isfinite, du_nl)

        # Constant V(q) == 1 must agree identically with local contact Boson collision kernel
        @qfields φ_nl::Boson
        S_v_b = keldysh_action(
            -(g / 2) * V_stat(x - y) * bar(φ_nl(x)) * φ_nl(x) * bar(φ_nl(y)) * φ_nl(y)
        )
        C_nl_b = collision_kernel(self_energy(S_v_b, 2; target=φ_nl); pinch=RegularPinch())
        C_loc_b = collision_kernel(keldysh_action(-(g / 2) * bar(φ_nl)^2 * φ_nl^2), 2)
        ks_cmp = collect(range(-pi, pi; length=9))[1:8]
        grid_cmp = MomentumGrid(ks_cmp; periodic=true)
        u_cmp = [0.3 + 0.2 * cos(k) + 0.1 * sin(2k) for k in ks_cmp]
        cc_nl_const = compile(
            C_nl_b;
            grid=grid_cmp,
            dispersion=k -> -2.0 * cos(k),
            V=q -> 1.0,
            params=(g=0.4,),
            width=0.3,
        )
        cc_loc_cmp = compile(
            C_loc_b;
            grid=grid_cmp,
            dispersion=k -> -2.0 * cos(k),
            params=(g=0.4,),
            width=0.3,
        )
        @test isapprox(cc_nl_const(u_cmp), cc_loc_cmp(u_cmp); rtol=1e-10, atol=1e-12)
    end

    @testset "3. Complete 2PI, BEC/Nambu Dyson, 1/N contract_vacuum, Full RAK bubble & 4-Point bethe_salpeter_resum" begin
        @params g::Real λ::Real U::Real
        @dims N
        @indices (a, b) in O(N)
        @qfields ψ::Boson ϕ::RealBoson c_up::Fermion c_dn::Fermion
        @cfields Φ

        # 3a. Complete 2PI condensate one_point_eom(S, Γ2, Φ)
        S_bec = shift(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), ψ => Φ)
        Γ2_bec = twopi_action(S_bec, 1; anomalous=true)
        eom_2pi = one_point_eom(S_bec, Γ2_bec, Φ)
        @test eom_2pi isa KC.OnePointEOM
        @test !iszero(eom_2pi.tree)
        @test !iszero(eom_2pi)

        # 3b. O(N) 2PI vacuum trace contraction -> DimPoly in N for 1/N expansion
        S_on = keldysh_action(-(λ / 24) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))
        Γ2_on = twopi_action(S_on, 1)
        Γ2_tr = KC.contract_vacuum(Γ2_on)
        @test !isempty(Γ2_tr)
        @test KC.large_n_order(Γ2_tr; dim=N) == 2 // 1

        # 3c. Spin-singlet PropagatorRule + 2x2 Nambu dyson_resum & dyson_expand
        S_hub = keldysh_action(-U * bar(c_up) * bar(c_dn) * c_dn * c_up)
        rule_ss = PropagatorRule(; spin_singlet=(c_up, c_dn))
        Γ_bcs = twopi_action(S_hub, 1, rule_ss)
        Σ_nambu = nambu_self_energy(Γ_bcs, (c_up, c_dn))
        W_nambu = dyson_resum((c_up, c_dn), Σ_nambu; name=:G_bcs)
        @test W_nambu isa KC.NambuResummedPropagator
        @test size(matrix(W_nambu)) == (2, 2)
        W_nambu_exp = dyson_expand(W_nambu; max_order=1)
        @test W_nambu_exp isa KC.NambuPropagator
        @test !isempty(W_nambu_exp[KC.NormalBlock])
        @test !isempty(W_nambu_exp[KC.AnomalousBlock])
        # Off-diagonal anomalous Nambu expansion must contain no bare 0-vertex propagator
        @test all(((k, _),) -> k.graph.n_sites >= 1, W_nambu_exp[KC.AnomalousBlock].terms)
        @test KC.check_causality(W_nambu_exp[KC.NormalBlock]).passed
        # Order-2 Nambu Dyson expansion includes anomalous feedback G_0 Δ G_{0,22} Δ̄ G_0
        W_nambu_exp2 = dyson_expand(W_nambu; max_order=2)
        @test length(W_nambu_exp2[KC.NormalBlock]) > length(W_nambu_exp[KC.NormalBlock])

        # 3d. Full (Retarded, Advanced, Keldysh) bubble + causality invariant
        Π_ph = bubble(c_up, c_up; channel=KC.ChannelKind.ParticleHole)
        @test !isempty(Π_ph[Retarded])
        @test !isempty(Π_ph[Advanced])
        @test !isempty(Π_ph[Keldysh])
        @test KC.check_causality(Π_ph).passed
        @test size(matrix(Π_ph)) == (2, 2)

        # 3e. 4-point bethe_salpeter_resum + dyson_expand + collective_mode_poles
        @kernels V_int(retarded=true)
        Γ_rpa = KC.bethe_salpeter_resum(
            V_int, Π_ph; channel=KC.ChannelKind.ParticleHole, name=:Γ_rpa
        )
        Γ_diff = KC.bethe_salpeter_resum(
            V_int, Π_ph; channel=KC.ChannelKind.Diffuson, name=:D_diff
        )
        @test Γ_rpa isa KC.BetheSalpeterResummation
        @test Γ_diff.channel === KC.ChannelKind.Diffuson
        @test !isempty(dyson_expand(Γ_rpa; max_order=1))
        poles = KC.collective_mode_poles(
            Γ_rpa; denominator=Ω -> 1.0 - 0.5 / (Ω - (1.0 - 0.2im)), guesses=[1.4 - 0.2im]
        )
        @test length(poles) == 1
        @test isapprox(poles[1].frequency, 1.5; atol=1e-9)
        @test isapprox(poles[1].damping, 0.2; atol=1e-9)
    end

    @testset "4. Multi-Coupling Finite-Width Lorentzian Compiler & Physical Chapman-Enskog Projection" begin
        @params g::Real γ::Real
        @qfields ψ::Boson

        # 4a. Multi-coupling finite-width Lorentzian collision_kernel + evaluate + compile
        S_mix = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])
        mfw = collision_kernel(S_mix, 1; spectral=Lorentzian)
        @test mfw isa KC.MultiSectorFiniteWidthCollision
        @test length(mfw) == 2
        # Clean (family, momentum) callback works in Lorentzian!
        lor_clean = Lorentzian((fam, p) -> 1.0, (fam, p) -> 0.3)
        ev_map = evaluate(mfw, lor_clean)
        @test length(ev_map) == 1 # order-1 Hartree `g` sector has zero spectral collision; `γ` sector evaluates cleanly

        grid_fw = MomentumGrid(collect(range(-1.0, 1.0; length=5)))
        cfw = compile(mfw; grid=grid_fw, model=lor_clean, params=(g=0.5, γ=0.2))
        du_fw = cfw([0.3, 0.4, 0.5, 0.4, 0.3])
        @test length(du_fw) == 5
        @test all(isfinite, du_fw)

        # Single-sector compile(::FiniteWidthFrequencyCollision): exact one-body loss rates
        grid_unit = MomentumGrid([0.0]; weights=[1.0], measure_factor=1.0)
        # Boson L = ψ => γ: exact C_n = -γ n (σ_S = +1 -> -1.0 at γ=1, n=1)
        fw_b1 = collision_kernel(lindblad_action(ψ => γ), 1; spectral=Lorentzian)
        cfw_b1 = compile(
            fw_b1; grid=grid_unit, model=Lorentzian(1.0, 0.25), params=(γ=1.0,)
        )
        @test isapprox(cfw_b1([1.0])[1], -1.0; rtol=1e-12)

        # Fermion L = c => γ: exact C_n = -γ n (σ_S = -1 -> -0.5 at γ=0.5, n=1)
        @qfields c_fw::Fermion
        fw_f = collision_kernel(lindblad_action(c_fw => γ), 1; spectral=Lorentzian)
        cfw_f = compile(fw_f; grid=grid_unit, model=Lorentzian(1.0, 0.25), params=(γ=0.5,))
        @test isapprox(cfw_f([1.0])[1], -0.5; rtol=1e-12)

        # Two-body bosonic loss compiles cleanly on multi-point grid
        fw1 = collision_kernel(lindblad_action(ψ^2 => γ), 1; spectral=Lorentzian)
        cfw1 = compile(fw1; grid=grid_fw, model=Lorentzian(1.0, 0.25), params=(γ=0.4,))
        @test all(isfinite, cfw1(fill(0.5, 5)))

        # 4b. Physical Chapman-Enskog Galerkin projection with exact conserved zero mode
        C_el = collision_kernel(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 2)
        ks_ce = collect(range(-pi, pi; length=11))[1:10]
        grid_ce = MomentumGrid(ks_ce; periodic=true)
        proj = project(
            C_el,
            k -> inv(exp(1.5 + 0.5 * (1 - cos(k))) - 1.0),
            (:n => k -> 1.0, :cos => k -> cos(k));
            grid=grid_ce,
            dispersion=k -> 1.0 - cos(k),
            params=(g=0.5,),
            width=0.3,
        )
        M_ce = matrix(proj)
        @test size(M_ce) == (2, 2)
        # Number conservation: row 1 (projection onto φ=1) vanishes identically!
        @test abs(M_ce[1, 1]) < 1e-10
        @test abs(M_ce[1, 2]) < 1e-10
    end

    @testset "5. Native msr_action, Composable moyal_star_jet, Symbolic WignerRep{1} & Analytic Ansatz substitute" begin
        # 5a. Native msr_action (Ito vs Stratonovich) for Model A / KPZ
        @params r::Real u::Real D_n::Real
        @qfields φ::KC.MSRField
        drift = -(r * φ[Classical] + u * φ[Classical]^3)
        S_ito = msr_action(
            drift, D_n; field=φ, response=φ, regularization=KC.StochasticCalculus.Ito
        )
        S_stratonovich = msr_action(
            drift,
            D_n;
            field=φ,
            response=φ,
            regularization=KC.StochasticCalculus.Stratonovich,
        )
        @test !iszero(S_ito)
        @test KC.is_keldysh_real(S_ito)
        @test S_stratonovich != S_ito
        @test KC.is_keldysh_real(S_stratonovich)

        # 5b. Composable moyal_star_jet: exact jet derivatives + associativity where O(ħ^2)=0
        A_fn(X, p) = X^2 + 0.5 * X * p + 0.3 * p^2
        B_fn(X, p) = 0.7 * X^2 - 0.4 * X * p + p^2
        C_fn(X, p) = 0.2 * X + 0.9 * p
        jA = WignerJet(
            A_fn(1.1, 0.7), 2 * 1.1 + 0.5 * 0.7, 0.5 * 1.1 + 0.6 * 0.7, 2.0, 0.5, 0.6
        )
        jB = WignerJet(
            B_fn(1.1, 0.7), 1.4 * 1.1 - 0.4 * 0.7, -0.4 * 1.1 + 2 * 0.7, 1.4, -0.4, 2.0
        )
        jC = WignerJet(C_fn(1.1, 0.7), 0.2, 0.9, 0.0, 0.0, 0.0)
        jAB = KC.moyal_star_jet(jA, jB)
        jBC = KC.moyal_star_jet(jB, jC)
        @test jAB isa WignerJet{1}
        # Exact O(ħ) imaginary part matches on quadratic functions
        @test isapprox(
            imag(moyal_star(jAB, jC; order=1)),
            imag(moyal_star(jA, jBC; order=1));
            atol=1e-11,
        )
        # Strict associativity for linear phase-space functions (where O(ħ^2) vanishes)
        L1 = WignerJet(0.3 * 1.1 + 0.8 * 0.7 + 0.1, 0.3, 0.8, 0.0, 0.0, 0.0)
        L2 = WignerJet(-0.5 * 1.1 + 0.4 * 0.7 + 0.2, -0.5, 0.4, 0.0, 0.0, 0.0)
        L3 = WignerJet(0.2 * 1.1 + 0.9 * 0.7 - 0.3, 0.2, 0.9, 0.0, 0.0, 0.0)
        @test isapprox(
            moyal_star(KC.moyal_star_jet(L1, L2), L3; order=1),
            moyal_star(L1, KC.moyal_star_jet(L2, L3); order=1);
            atol=1e-12,
        )
        # 2D Minkowski signature (MetricSignature.Minkowski -> (+1, -1)) matches moyal_star and satisfies associativity
        M1 = WignerJet(
            1.2,
            (0.3, -0.4),
            (0.5, 0.2),
            zeros(2, 2),
            zeros(2, 2),
            zeros(2, 2);
            signature=KC.MetricSignature.Minkowski,
        )
        M2 = WignerJet(
            0.8,
            (-0.2, 0.6),
            (0.1, -0.7),
            zeros(2, 2),
            zeros(2, 2),
            zeros(2, 2);
            signature=KC.MetricSignature.Minkowski,
        )
        M3 = WignerJet(
            -0.5,
            (0.4, 0.3),
            (-0.3, 0.5),
            zeros(2, 2),
            zeros(2, 2),
            zeros(2, 2);
            signature=KC.MetricSignature.Minkowski,
        )
        @test isapprox(
            KC.moyal_star_jet(M1, M2; signature=KC.MetricSignature.Minkowski).value,
            moyal_star(M1, M2; order=1, signature=KC.MetricSignature.Minkowski);
            atol=1e-12,
        )
        @test isapprox(
            moyal_star(
                KC.moyal_star_jet(M1, M2; signature=KC.MetricSignature.Minkowski),
                M3;
                order=1,
                signature=KC.MetricSignature.Minkowski,
            ),
            moyal_star(
                M1,
                KC.moyal_star_jet(M2, M3; signature=KC.MetricSignature.Minkowski);
                order=1,
                signature=KC.MetricSignature.Minkowski,
            );
            atol=1e-12,
        )

        # 5c. Symbolic WignerRep{1} gradient expansion:
        # 2-site sunset has identically zero O(∂_X) Wigner gradient (translational invariance);
        # 3-site 3rd-order self-energy produces non-trivial O(∂_X) gradient terms!
        @params g::Real
        @qfields ψ::Boson
        Σ2_w1 = wigner_transform(
            self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 2); gradient_order=1
        )
        wexp2 = KC.wigner_gradient_expand(Σ2_w1)
        @test wexp2 isa KC.WignerGradientExpansion
        @test length(wexp2.order0) == length(Σ2_w1)
        @test isempty(wexp2.order1)

        Σ3_w1 = wigner_transform(
            self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 3); gradient_order=1
        )
        wexp3 = KC.wigner_gradient_expand(Σ3_w1)
        @test !isempty(wexp3.order1)

        # 5d. Analytic ansatz substitute(Σ, fdt_ansatz(...)) -> Symbolics.Num
        β_s = KC.Symbolics.variable(:β_s)
        Γ_s = KC.Symbolics.variable(:Γ_s)
        Σ1 = self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 1)
        ans = KC.fdt_ansatz(ψ; β=β_s, Γ=Γ_s, dispersion=p -> p^2)
        num_R = substitute(Σ1[Retarded], ans)
        @test num_R isa Union{KC.Num,Complex{KC.Num}}
        @test !iszero(num_R)
    end
end
