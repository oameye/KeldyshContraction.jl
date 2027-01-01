using Test
using LinearAlgebra
using KeldyshContraction
using KeldyshContraction: influence_action, correlator, change_basis
import KeldyshContraction as KC
using KeldyshContraction:
    G,
    F,
    NumberMoment,
    EnergyMoment,
    dilute_limit,
    classical_limit,
    KonstantinovPerelContour,
    SymmetricRAK,
    AsymmetricRAK,
    PropagatorRule,
    component,
    evaluate,
    linearize,
    project,
    Lorentzian,
    WignerJet,
    MomentumGrid,
    ContourGrid,
    thermal_propagator,
    langreth_convolution

@testset "Exact Physics Benchmarks on Unified Keldysh CAS" begin
    @testset "1. Real phi^4 Order-3 expand_skeleton & Majorana 2PI Functional Parity" begin
        @qfields ϕ::RealBoson
        @params λ::Real
        S = keldysh_action(-(λ / 24) * ϕ^4)

        # Exact order-3 skeleton expansion matches bare perturbation theory diagram-for-diagram
        Σ_bare_123 = self_energy(S, 1:3)
        Σ_skel_123 = self_energy(S, 1:3; skeleton=true)
        Σ_exp_123 = KC.expand_skeleton(Σ_skel_123; max_order=3)
        @test Σ_exp_123 == Σ_bare_123
        @test length(Σ_bare_123) == 61

        # Exact 2PI functional derivative matches direct skeleton self-energy on R, A, K
        Γ_2 = twopi_action(S, 2)
        Σ_2pi = self_energy(Γ_2, G(ϕ))
        Σ_dir_skel = self_energy(S, 2; skeleton=true)
        @test Σ_2pi[Retarded] == Σ_dir_skel[Retarded]
        @test Σ_2pi[Advanced] == Σ_dir_skel[Advanced]
        @test Σ_2pi[Keldysh] == Σ_dir_skel[Keldysh]
        @test Σ_2pi == Σ_dir_skel

        # Exact Majorana 2PI parity (antisymmetric G(x,y) = -G(y,x)) on R, A, K
        @qfields η1::Majorana η2::Majorana η3::Majorana η4::Majorana
        @params g_m::Real
        S_maj = keldysh_action(-g_m * η1 * η2 * η3 * η4)
        Σ_maj_2pi = self_energy(twopi_action(S_maj, 2), G(η1))
        Σ_maj_dir = self_energy(S_maj, 2; target=η1, skeleton=true)
        @test length(Σ_maj_2pi[Retarded]) == 4
        @test length(Σ_maj_2pi[Advanced]) == 4
        @test length(Σ_maj_2pi[Keldysh]) == 7
        @test Σ_maj_2pi == Σ_maj_dir
    end

    @testset "2. Bosonic 2->2 Exact Scattering, Discrete Conservation & Mixed-Statistics Basis Invariance" begin
        @qfields ψ::Boson
        @params g::Real
        S_sym = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        S_asym = change_basis(S_sym, AsymmetricRAK())

        C_sym = KC.kinetic_kernel(S_sym, 2)
        C_asym = KC.kinetic_kernel(S_asym, 2)
        @test C_sym == C_asym
        @test length(C_sym) == 1
        sec = only(keys(C_sym.terms))
        @test length(sec.support.shells) == 1
        @test isempty(sec.support.principal_values)
        poly = only(values(C_sym.terms))
        @test sort(real.(last.(poly.terms))) == [-4 // 1, -2 // 1, 2 // 1, 2 // 1, 2 // 1]
        @test all(iszero ∘ imag ∘ last, poly.terms)
        @test KC.coeff(C_sym, g^2) != KC.sector(C_sym, g^2)

        # Exact discrete particle-number conservation sum(du) == 0 to machine precision
        kgrid = MomentumGrid(collect(range(-2.0, 2.0; length=17)); weights=fill(0.25, 17))
        rhs! = KC.compile_kernel(
            C_sym; grid=kgrid, dispersion=k -> 0.5 * k^2, width=0.3, params=(g=0.5,)
        )
        n0 = exp.(-(first.(kgrid.points) .^ 2))
        du = zero(n0)
        rhs!(du, n0, (g=0.5,), 0.0)
        @test maximum(abs, du) > 1e-6
        @test abs(sum(du)) < 1e-12 * maximum(abs, du)

        # Dilute vs classical limits have exact distinct monomial degrees (2 vs 3)
        @test all(p -> length(first(p)) == 2, only(values(dilute_limit(C_sym).terms)).terms)
        @test all(
            p -> length(first(p)) == 3, only(values(classical_limit(C_sym).terms)).terms
        )

        # Mixed Bose-Fermi Yukawa SymmetricRAK vs AsymmetricRAK exact per-edge basis invariance
        @qfields φ::RealBoson c_f::Fermion
        S_yuk_sym = keldysh_action(-g * φ * bar(c_f) * c_f; basis=SymmetricRAK())
        S_yuk_asy = keldysh_action(-g * φ * bar(c_f) * c_f; basis=AsymmetricRAK())
        Σ_ys = self_energy(S_yuk_sym, 2; target=c_f)
        Σ_ya = self_energy(S_yuk_asy, 2; target=c_f)
        G_eval = (comp, fam, p) -> if comp isa Retarded
            1.0 / (p + 0.3im)
        elseif comp isa Advanced
            1.0 / (p - 0.3im)
        else
            -0.6im / (p^2 + 0.09)
        end
        for comp in (Retarded, Advanced, Keldysh)
            vs = KC.compile_callbacks(Σ_ys; G=G_eval, component=comp)([0.7], (q=1.2, g=0.5))
            va = KC.compile_callbacks(Σ_ya; G=G_eval, component=comp)([0.7], (q=1.2, g=0.5))
            @test isapprox(vs, va; rtol=1e-12)
        end
    end

    @testset "3. Lossy Viscous Fluid (arXiv:2610.19083): Exact Rates, Sectors & Finite-Width Response" begin
        @qfields ψ::Boson
        @params g::Real γ::Real
        S_loss = lindblad_action(ψ^2 => γ)
        S_comb = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])

        C_loss = KC.kinetic_kernel(S_loss, 1)
        @test length(C_loss.terms) == 1
        @test only(only(values(C_loss.terms)).terms).second == Complex{Rational{Int}}(-4, 0)

        # Number & Energy moment projections and exact linearized loss rate (-8 n_0 = -4.0)
        M_n = project(C_loss, NumberMoment())
        M_e = project(C_loss, EnergyMoment())
        @test length(M_n.collision.terms) == 1
        @test length(M_e.collision.terms) == 1
        P_lin = project(linearize(C_loss, 0.5), (:n => Returns(1.0),))
        @test size(matrix(P_lin)) == (1, 1)
        @test isapprox(matrix(P_lin)[1, 1], -4.0; atol=1e-12)

        # Finite-width Lorentzian self-consistent occupation + spectral response
        S_coh = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        fw = KC.kinetic_kernel(S_coh, 2; spectral=Lorentzian)
        lin_fw = linearize(
            fw, Lorentzian(1.0, 0.25), 0.4; response=(_atom, _line) -> (0.0, 0.1, 0.0)
        )
        lin_fw_0 = linearize(
            fw, Lorentzian(1.0, 0.25), 0.4; response=(_atom, _line) -> (0.0, 0.0, 0.0)
        )
        lin_fw_2 = linearize(
            fw, Lorentzian(1.0, 0.25), 0.4; response=(_atom, _line) -> (0.0, 0.2, 0.0)
        )
        occ_1 = component(lin_fw, KC.OccupationComponent)
        spec_1 = component(lin_fw, KC.SpectralComponent)
        spec_2 = component(lin_fw_2, KC.SpectralComponent)
        @test !isempty(occ_1)
        @test !isempty(spec_1)
        @test occ_1 == component(lin_fw_0, KC.OccupationComponent)
        @test occ_1 == component(lin_fw_2, KC.OccupationComponent)
        @test isempty(component(lin_fw_0, KC.SpectralComponent))
        @test keys(spec_1) == keys(spec_2)
        # Spectral response is strictly linear in the supplied (δE, δΓ, δZ) callback
        for (term_k, r1) in spec_1
            r2 = spec_2[term_k]
            d1 = Dict(r1.terms)
            d2 = Dict(r2.terms)
            @test keys(d1) == keys(d2)
            for (atom, c1) in d1
                @test isapprox(d2[atom], 2 * c1; rtol=1e-12)
            end
        end

        # Combined action sector isolation preserves exact R/A/K diagram counts
        Σ_comb = self_energy(S_comb, 1)
        Σ_g = KC.sector(Σ_comb, g)
        Σ_γ = KC.sector(Σ_comb, γ)
        @test length(Σ_g[Retarded]) == 1 &&
            length(Σ_g[Advanced]) == 1 &&
            length(Σ_g[Keldysh]) == 0
        @test length(Σ_γ[Retarded]) == 2 &&
            length(Σ_γ[Advanced]) == 2 &&
            length(Σ_γ[Keldysh]) == 2
    end

    @testset "4. Fermionic p-Wave, BEC Anomalous & BCS Nambu 2PI Exact Components" begin
        @qfields ψ::Fermion
        @params gp::Real γp::Real
        @coords x
        P = ψ(x) * partial(ψ(x), x)
        S_pw_loss = lindblad_action(P => γp)
        C_pw_loss = KC.kinetic_kernel(S_pw_loss, 1)
        # First-order p-wave loss: -(k_x - q_x)^2 * n_k n_q, three momentum monomials
        @test length(C_pw_loss.terms) == 3

        # BEC O=1 anomalous pairing Δ = 2 δΓ_2 / δFbar gives exact R=1, A=1 with (1//2)*g*im
        @qfields b::Boson
        @params g::Real
        S_bec = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        Γ_bec = twopi_action(S_bec, 1; rule=PropagatorRule(; anomalous=true))
        Δ_bec = self_energy(Γ_bec, F(b))
        @test length(Δ_bec[Retarded]) == 1 &&
            length(Δ_bec[Advanced]) == 1 &&
            length(Δ_bec[Keldysh]) == 0
        @test first(values(Δ_bec[Retarded].terms)) ==
            KC.WeightExpr(KC.Coeff(Complex{Rational{Int}}(0, 1 // 2)) * g)

        # Spin-1/2 Hubbard / BCS model in Larkin-Ovchinnikov basis: 2x2 Nambu self-energy
        @qfields c_up::Fermion c_dn::Fermion
        @params U::Real
        S_hub = keldysh_action(-U * bar(c_up) * bar(c_dn) * c_dn * c_up)
        Γ_bcs1 = twopi_action(
            S_hub, 1; rule=PropagatorRule(; anomalous_pairs=[(c_up, c_dn)])
        )
        Σ_nambu = self_energy(Γ_bcs1, (c_up, c_dn))
        @test size(matrix(Σ_nambu)) == (2, 2)
        @test component(Σ_nambu, KC.NormalBlock) == Σ_nambu.normal
        @test length(Σ_nambu.anomalous[Retarded]) == 1 &&
            length(Σ_nambu.anomalous[Advanced]) == 1
        @test length(Σ_nambu.anomalous_bar[Retarded]) == 1 &&
            length(Σ_nambu.anomalous_bar[Advanced]) == 1
    end

    @testset "5. Konstantinov-Perel Contour: O(h^4) Gregory, Exact Causality & KMS Self-Energy" begin
        function kp_conv_err(nt, ntau)
            grid = ContourGrid(
                KonstantinovPerelContour(1.0); nt=nt, dt=1.0 / (nt - 1), nτ=ntau
            )
            G1 = thermal_propagator(grid, Fermion; energy=1.2)
            G2 = thermal_propagator(grid, Fermion; energy=0.7)
            w1, w2, T = 1.2, 0.7, 1.0
            exact_R = -(exp(-im * w1 * T) - exp(-im * w2 * T)) / (-im * (w1 - w2))
            res = langreth_convolution(G1, G2, grid; slice=nt, order=4)
            err_R = abs(res.retarded[1] - exact_R)
            G_exact_rm =
                (
                    G1.storage.right_mixing[nt, div(ntau + 1, 2)] -
                    G2.storage.right_mixing[nt, div(ntau + 1, 2)]
                ) / (w1 - w2)
            err_rm = abs(res.right_mixing[div(ntau + 1, 2)] - G_exact_rm)
            return err_R, err_rm
        end
        eR1, erm1 = kp_conv_err(21, 21)
        eR2, erm2 = kp_conv_err(41, 41)
        @test eR1 / eR2 > 14.0
        @test erm1 / erm2 > 14.0

        # Compiled 2nd-Born KP self-energy obeys exact HF, causality Im(Σ^> - Σ^<) < 0, and KMS!
        @qfields b::Boson c_up::Fermion c_dn::Fermion
        @params g::Real U::Real
        grid_kp = ContourGrid(KonstantinovPerelContour(1.0); nt=6, dt=0.1, nτ=11)

        # Boson: HF = +2 g n_B(1.3), causal Im(Σ^> - Σ^<) < 0, exact KMS
        # Σ^HF follows the ordering of the action, as `integrate` does, and refuses loss.
        for (ordering, vacuum) in ((Weyl, 0.4), (NormalOrdered, 0.0))
            Σ_hf = self_energy(keldysh_action(-(g / 2) * bar(b)^2 * b^2; ordering), 1)
            G_0 = thermal_propagator(grid_kp, Boson; energy=1.3)
            hf = compile(Σ_hf, grid_kp)(G_0; params=Dict(g => 0.4)).hf
            @test hf[1] ≈ 2 * 0.4 / (exp(1.3) - 1) + vacuum rtol = 1e-12
        end
        @test_throws "takes Hamiltonian vertices" compile(
            self_energy(lindblad_action(b^2 => g), 1), grid_kp
        )

        Σ_b = self_energy(
            keldysh_action(-(g / 2) * bar(b)^2 * b^2; ordering=NormalOrdered),
            1:2;
            skeleton=true,
        )
        G_b = thermal_propagator(grid_kp, Boson; energy=1.3)
        fn_b = compile(Σ_b, grid_kp)
        out_b = fn_b(G_b; params=Dict(g => 0.4))
        nB = 1.0 / (exp(1.3) - 1.0)
        @test isapprox(real(out_b.hf[1]), 2 * 0.4 * nB; rtol=1e-12)
        @test imag(out_b.corr.storage.greater[1, 1] - out_b.corr.storage.lesser[1, 1]) <
            -0.1
        @test isapprox(
            out_b.corr.storage.matsubara[1, 1],
            -im * out_b.corr.storage.greater[1, 1];
            rtol=1e-12,
        )

        # Hubbard fermion: HF = +U n_F(0.7), causal Im(Σ^> - Σ^<) < 0, exact KMS
        Σ_f = self_energy(
            keldysh_action(
                -U * bar(c_up) * c_up * bar(c_dn) * c_dn; ordering=NormalOrdered
            ),
            1:2;
            target=c_up,
            skeleton=true,
        )
        G_f = thermal_propagator(grid_kp, Fermion; energy=0.7)
        out_f = compile(Σ_f, grid_kp)(G_f; params=Dict(U => 0.4))
        nF = 1.0 / (exp(0.7) + 1.0)
        @test isapprox(real(out_f.hf[1]), 0.4 * nF; rtol=1e-12)
        @test imag(out_f.corr.storage.greater[1, 1] - out_f.corr.storage.lesser[1, 1]) <
            -0.01
        @test isapprox(
            out_f.corr.storage.matsubara[1, 1],
            -im * out_f.corr.storage.greater[1, 1];
            rtol=1e-12,
        )

        # In-place evaluation matches allocating evaluation identically
        hf_buf = zero(out_b.hf)
        corr_buf = zero(out_b.corr)
        fn_b(hf_buf, corr_buf, G_b; params=Dict(g => 0.4))
        @test hf_buf == out_b.hf
        @test corr_buf == out_b.corr
    end

    @testset "6. Multi-D Complex Matrix WignerJet (Order 2, Non-Zero Hessians) & Minkowski Moyal Star" begin
        Z2 = zeros(ComplexF64, 2, 2)
        HXX = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
        HXp = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
        Hpp = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
        HXX[1, 1] = [0.2 0.1im; -0.05 0.15]
        HXX[1, 2] = [0.04 -0.03; 0.02im 0.05]
        HXX[2, 1] = HXX[1, 2]
        HXX[2, 2] = [-0.1 0.07; 0.03 0.12im]
        HXp[1, 1] = [0.08 -0.02im; 0.04 0.06]
        HXp[1, 2] = [-0.05 0.03; 0.01 -0.07im]
        HXp[2, 1] = [0.02 0.09im; -0.06 0.03]
        HXp[2, 2] = [0.11 -0.04; 0.05im -0.08]
        Hpp[1, 1] = [0.15 0.02; -0.03im 0.09]
        Hpp[1, 2] = [0.06 -0.05im; 0.02 0.04]
        Hpp[2, 1] = Hpp[1, 2]
        Hpp[2, 2] = [-0.07 0.04im; 0.08 0.1]

        A = WignerJet(
            ComplexF64[2.0 + 0.1im 0.3 - 0.2im; 0.1 + 0.4im 1.5 - 0.3im],
            (ComplexF64[0.1 0.05im; -0.02 0.2], ComplexF64[0.03 0.1; -0.1 0.04im]),
            (ComplexF64[0.2 -0.03im; 0.05 0.1], ComplexF64[0.1 0.04; 0.02im -0.1]),
            HXX,
            HXp,
            Hpp,
        )
        Ainv = inv(A)
        for Ijet in (A * Ainv, Ainv * A)
            @test isapprox(Ijet.value, I(2); atol=1e-12)
            @test all(x -> isapprox(x, Z2; atol=1e-12), Ijet.dX)
            @test all(x -> isapprox(x, Z2; atol=1e-12), Ijet.dp)
            @test all(x -> isapprox(x, Z2; atol=1e-12), Ijet.d2XX)
            @test all(x -> isapprox(x, Z2; atol=1e-12), Ijet.d2Xp)
            @test all(x -> isapprox(x, Z2; atol=1e-12), Ijet.d2pp)
        end

        B1_e = WignerJet(
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            [0.0 1.0; 1.0 0.0],
            [1.0 0.0; 0.0 -1.0],
            zeros(2, 2);
            signature=(1, 1),
        )
        B2_e = WignerJet(
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            zeros(2, 2),
            [0.0 1.0; 1.0 0.0],
            [0.0 1.0; 1.0 0.0];
            signature=(1, 1),
        )
        @test isapprox(moyal_star(B1_e, B2_e; order=Val(2)), -0.25; atol=1e-12)
        B1_m = WignerJet(
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            [0.0 1.0; 1.0 0.0],
            zeros(2, 2),
            zeros(2, 2);
            signature=KC.MetricKind.MinkowskiMostlyMinus,
        )
        B2_m = WignerJet(
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            zeros(2, 2),
            zeros(2, 2),
            [0.0 1.0; 1.0 0.0];
            signature=KC.MetricKind.MinkowskiMostlyMinus,
        )
        @test isapprox(moyal_star(B1_m, B2_m; order=Val(2)), +0.25; atol=1e-12)
    end

    @testset "7. Retarded Bilocal Pruning, Unified Verbs, Poles & Display Fidelity" begin
        # Retarded bilocal influence action has ZERO closed causal cycles
        @coords x y
        @kernels V_ret(retarded=true)
        @qfields ψ::Fermion
        S_dyn = influence_action(V_ret(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        vac = correlator(S_dyn, (), 1; connected=true, physical=true)
        Σ_dyn = self_energy(S_dyn, 2; target=ψ)
        @test isempty(vac)
        @test all(
            k -> !KC._has_causal_cycle(Int(k.graph.n_sites), k.graph.edges),
            keys(Σ_dyn.terms),
        )

        # Unified verbs across PropagatorRole, Action, WignerRep, bethe_salpeter(S, 1)
        @qfields b::Boson
        @params g::Real γp::Real
        @dims N
        S_b = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        G_eval = (comp, fam, p) -> if comp isa Retarded
            1.0 / (p + 0.3im)
        elseif comp isa Advanced
            1.0 / (p - 0.3im)
        else
            -0.6im / (p^2 + 0.09)
        end
        ev_prop = evaluate(
            propagator(S_b, 1)[Retarded], (1.2, 0.7); G=G_eval, params=(g=0.5,)
        )
        plan_prop_R = KC.compile_callbacks(propagator(S_b, 1); G=G_eval, component=Retarded)
        @test isapprox(ev_prop.R, plan_prop_R([0.7], (q=1.2, g=0.5)); rtol=1e-12)
        @test isapprox(
            ev_prop.R,
            im * 0.5 * G_eval(Retarded(), b, 1.2)^2 * G_eval(Keldysh(), b, 0.7);
            rtol=1e-12,
        )
        S_b_asym = change_basis(S_b, AsymmetricRAK())
        @test S_b_asym isa KC.Action
        @test change_basis(S_b_asym, KC.DefaultBasis()) == S_b
        Σ_w0 = wigner_transform(self_energy(S_b, 1))
        Σ_w0_asym = change_basis(Σ_w0, AsymmetricRAK())
        @test Σ_w0_asym isa KC.DiagramExpr{KC.WignerRep{0},KC.SelfEnergyRole}
        @test Σ_w0_asym ==
            wigner_transform(self_energy(change_basis(S_b, AsymmetricRAK()), 1))
        @test change_basis(Σ_w0_asym, SymmetricRAK()) == Σ_w0
        @test bethe_salpeter(S_b, 1) == bethe_salpeter(twopi_action(S_b, 1), G(b))

        # collective_mode_poles(W; G=..., grid=...) via CompiledPlan path
        @qfields χ::Boson(charge=2)
        @params h::Real
        S_hs = keldysh_action(-im * h * (b^2 * bar(χ) + adjoint(b^2 * bar(χ))))
        Ω_χ = self_energy(twopi_action(S_hs, 2), G(χ))
        W_pp = dyson_resum(G(χ), Ω_χ; channel=KC.ChannelKind.ParticleParticle)
        lgrid = MomentumGrid([0.0]; weights=[1.0], measure=1.0)
        G_simple = (comp, fam, p) -> begin
            ω = p isa AbstractVector || p isa Tuple ? p[1] : p
            if comp isa Retarded
                1.0 / (ω - 1.0 + 0.2im)
            elseif comp isa Advanced
                1.0 / (ω - 1.0 - 0.2im)
            else
                1.0 / (ω - 1.0 + 0.2im)
            end
        end
        poles = KC.collective_mode_poles(
            W_pp; G=G_simple, grid=lgrid, params=(h=1.0,), V_val=1.0, guesses=[0.6 + 1.7im]
        )
        @test length(poles) == 1
        # Verify exact root of 1 - V_val * Π^R(Ω) == 0 against compiled Π^R(Ω) directly
        plan_Ω = KC.compile_callbacks(Ω_χ; G=G_simple, component=Retarded)
        Ω_pole = complex(poles[1])
        @test abs(
            1.0 - 1.0 * plan_Ω([ComplexF64[0.0, 0.0]], (q=ComplexF64[Ω_pole, 0.0], h=1.0))
        ) < 1e-12
        @test poles[1].residual < 1e-12

        # Display _emit_coeff fidelity: 2im, multi-char Greek γp, ASCII sqrt(N)
        @test KC._emit_coeff(KC.LatexMath(), KC.to_cnum(2im)) == "2 i"
        @test KC._emit_coeff(KC.TypstMath(), KC.to_cnum(2im)) == "2 i"
        @test KC._emit_coeff(KC.LatexMath(), γp) == "\\gamma_{p}"
        @test KC._emit_coeff(KC.TypstMath(), γp) == "gamma_(p)"
        @test occursin("\\sqrt{N}", KC._emit_coeff(KC.LatexMath(), g / sqrt(N)))
    end
end
