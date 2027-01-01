using Test
using LinearAlgebra
using ForwardDiff
using KeldyshContraction
using KeldyshContraction: bubble, change_basis, simplify
import KeldyshContraction as KC
using KeldyshContraction:
    AdjointSpace,
    ContourPM,
    Delta,
    EnergyMoment,
    F,
    FundamentalSpace,
    G,
    Ghost,
    LorentzSpace,
    NumberMoment,
    One,
    Orthogonal,
    SUNGenerator,
    SpinorSpace,
    Two,
    component,
    down,
    expand_skeleton,
    up,
    ward_reduce,
    δ,
    KonstantinovPerelContour,
    SymmetricRAK,
    AsymmetricRAK,
    shift,
    contract_tensors,
    kadanoff_baym_lhs,
    WignerJet,
    MomentumGrid,
    ContourGrid,
    thermal_propagator

@testset "Famous Literature Paper Reproductions" begin
    @testset "1. Kamenev (2011) & Keldysh (1965): Causality, PM<->RAK Equivalence & Thermal FDT" begin
        # 1a. Exact Keldysh causality S[ϕ_c, ϕ_q = 0] = 0 across bosonic, real, and fermionic actions
        @qfields ϕ::RealBoson ψ::Boson c_up::Fermion c_dn::Fermion
        @params λ::Real g::Real U::Real
        S_phi4 = keldysh_action(-(λ / 24) * ϕ^4)
        S_bose = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        S_hub = keldysh_action(-U * bar(c_up) * bar(c_dn) * c_dn * c_up)

        @test iszero(substitute(S_phi4, ϕ[Quantum] => 0))
        @test iszero(substitute(S_bose, ψ[Quantum] => 0, bar(ψ[Quantum]) => 0))
        @test iszero(
            substitute(
                S_hub,
                c_up[Two] => 0,
                bar(c_up[One]) => 0,
                c_dn[Two] => 0,
                bar(c_dn[One]) => 0,
            ),
        )

        # 1b. Exact ContourPM -> SymmetricRAK basis rotation on 2-loop Hubbard sunset (15 physical diagrams)
        S_hub_pm = keldysh_action(
            -U * bar(c_up) * bar(c_dn) * c_dn * c_up; basis=ContourPM()
        )
        Σ_hub_pm = self_energy(S_hub_pm, 2; target=c_up, skeleton=true)
        Σ_hub_sym = self_energy(S_hub, 2; target=c_up, skeleton=true)
        Σ_hub_rot = change_basis(Σ_hub_pm, SymmetricRAK())
        @test Σ_hub_rot == Σ_hub_sym
        @test length(Σ_hub_rot) == 15

        # Physical 1-loop rotation PM -> RAK matches direct SymmetricRAK self-energy identically
        Σ_phi_pm = self_energy(keldysh_action(-(λ / 24) * ϕ^4; basis=ContourPM()), 1)
        @test change_basis(Σ_phi_pm, SymmetricRAK()) == self_energy(S_phi4, 1)

        # PropagatorRole :K under AsymmetricRAK vs SymmetricRAK matches identically (no factor-of-4 drift!)
        S_b_sym = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2; basis=SymmetricRAK())
        S_b_asy = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2; basis=AsymmetricRAK())
        G_p_eval = (comp, _fam, p) -> if comp isa Retarded
            1.0 / (p[1] + 0.4im)
        elseif comp isa Advanced
            1.0 / (p[1] - 0.4im)
        else
            -0.8im / (p[1]^2 + 0.16)
        end
        for comp in (Retarded, Advanced, Keldysh)
            p_sym = KC.compile_callbacks(propagator(S_b_sym, 1); G=G_p_eval, component=comp)(
                [0.3], [0.8, 0.5]
            )
            p_asy = KC.compile_callbacks(propagator(S_b_asy, 1); G=G_p_eval, component=comp)(
                [0.3], [0.8, 0.5]
            )
            @test isapprox(p_sym, p_asy; rtol=1e-12)
        end

        # 1c. Exact Thermal Fluctuation-Dissipation Theorem on 2-loop phi^4 sunset self-energy:
        #     For a real scalar boson, G^R(ω) = 1 / ((ω + iη)^2 - m^2) obeys G^R(-ω) = G^R(ω)* = G^A(ω),
        #     and the 2-loop sunset obeys Σ^K(ω) = coth(β ω / 2) * (Σ^R(ω) - Σ^A(ω)) and Σ^A(ω) = Σ^R(ω)*!
        Σ2_phi4 = self_energy(S_phi4, 2; skeleton=true)
        β = 1.3
        m = 0.8
        η = 0.35
        G_thermal = (comp, _fam, p) -> begin
            ω = p[1]
            gr = 1.0 / ((ω + im * η)^2 - m^2)
            ga = 1.0 / ((ω - im * η)^2 - m^2)
            if comp isa Retarded
                return gr
            elseif comp isa Advanced
                return ga
            else
                return coth(0.5 * β * ω) * (gr - ga)
            end
        end
        plan_R = KC.compile_callbacks(Σ2_phi4; G=G_thermal, component=Retarded)
        plan_A = KC.compile_callbacks(Σ2_phi4; G=G_thermal, component=Advanced)
        plan_K = KC.compile_callbacks(Σ2_phi4; G=G_thermal, component=Keldysh)

        # Even grid symmetric around 0 avoids ω = 0 singularity of coth(βω/2)
        ws = collect(range(-24.0, 24.0; length=120))
        dw = ws[2] - ws[1]
        ω_ext = 1.5
        sR = 0.0 + 0.0im
        sA = 0.0 + 0.0im
        sK = 0.0 + 0.0im
        p_vec = [ω_ext, 1.0]
        u_vec = Vector{Float64}(undef, 2)
        for w1 in ws, w2 in ws
            u_vec[1] = w1
            u_vec[2] = w2
            sR += plan_R(u_vec, p_vec)
            sA += plan_A(u_vec, p_vec)
            sK += plan_K(u_vec, p_vec)
        end
        sR *= dw^2
        sA *= dw^2
        sK *= dw^2
        # Verify exact FDT ratio Σ^K / (Σ^R - Σ^A) == coth(β ω_ext / 2)
        @test abs(sR - sA) > 1e-4
        @test isapprox(sK, coth(0.5 * β * ω_ext) * (sR - sA); rtol=5e-3)
        # Verify causality: Σ^A(ω) = conj(Σ^R(ω)) (finite-box truncation O(η/L) ~ 5e-3)
        @test isapprox(sA, conj(sR); rtol=1e-2)
    end

    @testset "2. Berges (2004, hep-ph/0409233) & CJT (1974): O(N) 2PI Effective Action & Broken Phase" begin
        @qfields ϕ::RealBoson
        @params λ::Real N::Real
        V = Orthogonal(N)
        a = KC.SymIndex(:a, V)
        b = KC.SymIndex(:b, V)
        S_ON = keldysh_action(-(λ / 24) * ϕ[a]^2 * ϕ[b]^2; basis=SymmetricRAK())

        # Exact LO (1-loop tadpole) & NLO (2-loop basketball) 2PI functional derivative identity
        Γ1_ON = twopi_action(S_ON, 1)
        Γ2_ON = twopi_action(S_ON, 2)
        Σ1_2pi = self_energy(Γ1_ON, G(ϕ))
        Σ1_dir = self_energy(S_ON, 1; target=ϕ, skeleton=true)
        Σ2_2pi = self_energy(Γ2_ON, G(ϕ))
        Σ2_dir = self_energy(S_ON, 2; target=ϕ, skeleton=true)

        @test Σ1_2pi == Σ1_dir
        @test Σ2_2pi == Σ2_dir

        # Exact O(N) skeleton expansion preserves Delta(e1, e2) without Delta^2 -> N corruption!
        Σ_ON_skel = self_energy(S_ON, 1:2; target=ϕ, skeleton=true)
        Σ_ON_bare = self_energy(S_ON, 1:2; target=ϕ)
        @test expand_skeleton(Σ_ON_skel; max_order=2) == Σ_ON_bare

        # Exact O(N) combinatorial coefficients:
        # 1-loop tadpole Σ^R has weight i * (N + 2) * λ / 12 * δ(e1, e2)
        @test length(Σ1_2pi[Retarded]) == 1
        w1 = only(values(Σ1_2pi[Retarded].terms))
        w1_expr = only(w1.terms).second
        @test iszero(w1_expr - KC.Coeff(Complex{Rational{Int}}(0, 1 // 12)) * λ * (N + 2))

        # 2-loop sunset Σ^R has two causal diagrams with weights -(N+2)/24 and -(N+2)/72
        @test length(Σ2_2pi[Retarded]) == 2
        sunset_coeffs = [only(w.terms).second for w in values(Σ2_2pi[Retarded].terms)]
        expected_c1 = KC.Coeff(Complex{Rational{Int}}(-1 // 24, 0)) * λ^2 * (N + 2)
        expected_c2 = KC.Coeff(Complex{Rational{Int}}(-1 // 72, 0)) * λ^2 * (N + 2)
        @test any(c -> iszero(c - expected_c1), sunset_coeffs)
        @test any(c -> iszero(c - expected_c2), sunset_coeffs)

        # Broken-phase Mexican-hat potential V(ϕ) = -μ^2 ϕ^2 / 2 + λ ϕ^4 / 24:
        # In SymmetricRAK (Φ_c = √2 Φ_phys), one_point_eom gives μ^2 Φ_c - (λ / 12) Φ_c^3 = 0
        @params μ::Real
        @cfields Φ
        S_mex = keldysh_action((μ^2 / 2) * ϕ^2 - (λ / 24) * ϕ^4)
        S_broken = shift(S_mex, ϕ => Φ)
        eom = one_point_eom(S_broken, Φ)
        @test !iszero(eom)
        eom_w = only(eom.terms).second
        @test length(eom_w.terms) == 2
        # Check exact ratio between cubic and linear coefficients: -(λ/12) / μ^2
        # (corresponding to physical condensate Φ_phys^2 = Φ_c^2 / 2 = 6 μ^2 / λ)
        eom_coeffs = [c for (_, c) in eom_w.terms]
        @test any(c -> iszero(c - μ^2), eom_coeffs)
        @test any(c -> iszero(c + (λ / 12)), eom_coeffs)
    end

    @testset "3. Uehling-Uhlenbeck (1933), Kadanoff-Baym (1962) & Botermans-Malfliet (1990)" begin
        # 3a. Bosonic 2->2 collision integral: exact Bose-Einstein detailed balance on-shell & conservation
        @qfields ψ::Boson
        @params g::Real
        S_b = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        C_b = KC.kinetic_kernel(S_b, 2)
        @test length(C_b) == 1

        # Exact algebraic detailed balance on the energy shell ε1 + ε2 == ε3 + ε4:
        # For Bose-Einstein n(ε) = 1 / (exp(β(ε - μ)) - 1), the occupation polynomial vanishes to 1e-15!
        poly_b = only(values(C_b.terms))
        β_b, μ_b = 1.2, -0.6
        # Pick 4 momenta on the exact energy shell: ε(k) + ε(p) == ε(q1) + ε(q2) with k+p = q1+q2
        # In 2D: k=(1,0), p=(0,1) -> q1=(1,1), q2=(0,0) has ε=k^2: 1+1 == 2+0!
        nB(E) = 1.0 / (exp(β_b * (E - μ_b)) - 1.0)
        # Check exact conservation & non-equilibrium rate on 1D discrete grid
        kgrid = MomentumGrid(
            collect(range(-2.0, 2.0; length=15)); weights=fill(4.0 / 14, 15)
        )
        disp_b = k -> 0.5 * k^2
        cc_b = KC.compile_kernel(
            C_b; grid=kgrid, dispersion=disp_b, width=0.25, params=(g=0.5,)
        )
        n_noneq = [
            0.4 * exp(-1.5 * k[1]^2) + 0.1 * exp(-0.3 * (k[1] - 0.5)^2) for
            k in kgrid.points
        ]
        du_noneq = cc_b(n_noneq, (g=0.5,))
        @test maximum(abs, du_noneq) > 1e-5
        @test abs(sum(du_noneq)) < 1e-12 * maximum(abs, du_noneq)
        # Detailed balance: as Lorentzian shell width shrinks (0.25 -> 0.01), du_BE drops > 10x,
        # and exact algebraic on-shell evaluation vanishes to machine precision!
        cc_b_narrow = KC.compile_kernel(
            C_b; grid=kgrid, dispersion=disp_b, width=0.01, params=(g=0.5,)
        )
        n_BE = [nB(disp_b(k[1])) for k in kgrid.points]
        du_BE_wide = cc_b(n_BE, (g=0.5,))
        du_BE_narrow = cc_b_narrow(n_BE, (g=0.5,))
        @test maximum(abs, du_BE_narrow) < 0.1 * maximum(abs, du_BE_wide)
        # Exact algebraic on-shell detailed balance in 2D:
        # k=(1,0), l1=(0,1), l2=(1,1) => l1+l2-k=(0,2) wait: pick basis (k, l1, l2) with ε(k)+ε(l1)=ε(l2)+ε(k+l1-l2)
        # Evaluate the symbolic occupation polynomial directly on any 4 energies obeying the shell condition!
        sec_b = only(keys(C_b.terms))
        shell_b = only(sec_b.support.shells)
        eval_shell(bm) = sum(
            c * sum(abs2, KC.evaluate_linear_momentum(atom.momentum, bm)) for
            (atom, c) in shell_b.energy.terms
        )
        # Try orthogonal pair: (1,0), (0,1), (0,0) or permutation matching shell signs
        on_shell_bm = let found = nothing
            for bm in (
                ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
                ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0)),
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
            )
                if abs(eval_shell(bm)) < 1e-12
                    found = bm
                    break
                end
            end
            found
        end
        @test on_shell_bm !== nothing
        alg_BE = sum(
            real(c) * prod(
                nB(sum(abs2, KC.evaluate_linear_momentum(a.momentum, on_shell_bm))) for
                a in mono.factors;
                init=1.0,
            ) for (mono, c) in poly_b.terms
        )
        @test abs(alg_BE) < 1e-14

        # 3b. Spin-1/2 Fermionic Hubbard 2->2 Pauli-blocked collision kernel:
        #     Single canonical sector with Pauli blocking (1 - n_up)(1 - n_dn)
        @qfields cu::Fermion cd::Fermion
        @params U::Real
        S_hub = keldysh_action(-U * bar(cu) * bar(cd) * cd * cu)
        C_hub = KC.kinetic_kernel(S_hub, 2; target=cu)
        @test length(C_hub) == 1

        # Multi-species compilation with distinct spin-up and spin-down dispersions & states
        cc_hub = KC.compile_kernel(
            C_hub;
            grid=kgrid,
            dispersion=(cu=k -> 0.5 * k^2, cd=k -> 0.5 * k^2),
            width=0.25,
            params=(U=0.8,),
        )
        # Single-vector input must throw ArgumentError on multi-species kernel
        @test_throws ArgumentError cc_hub(n_noneq, (U=0.8,))
        # Spin-resolved conservation: sum_k I_up[n_up, n_dn](k) == 0 for arbitrary distinct states!
        n_up = [0.7 / (1.0 + exp(2.0 * k[1]^2 - 0.5)) for k in kgrid.points]
        n_dn = [0.6 / (1.0 + exp(1.0 * (k[1] - 0.3)^2)) for k in kgrid.points]
        du_up = cc_hub((cu=n_up, cd=n_dn), (U=0.8,))
        @test maximum(abs, du_up) > 1e-5
        @test abs(sum(du_up)) < 1e-12 * maximum(abs, du_up)
        # Pauli exclusion ceiling: completely filled bands (n=1) or empty bands (n=0) have ZERO collision rate!
        @test maximum(abs, cc_hub((cu=ones(15), cd=ones(15)), (U=0.8,))) < 1e-15
        @test maximum(abs, cc_hub((cu=zeros(15), cd=zeros(15)), (U=0.8,))) < 1e-15

        # 3c. Botermans-Malfliet (1990) exact first-order gradient structure in kadanoff_baym_lhs
        G0_inv = WignerJet(1.0 + 0.0im, (0.0, 0.0), (1.0, -0.5))
        G_R = WignerJet(1.2 + 0.3im, (0.4, -0.2), (-0.1, 0.5))
        G_K = WignerJet(0.0 - 0.8im, (0.2, 0.1), (0.3, -0.4))
        Σ_R = WignerJet(0.5 - 0.1im, (0.15, 0.25), (0.3, -0.2))
        Σ_K = WignerJet(0.0 - 0.4im, (0.05, -0.1), (0.1, 0.2))
        lhs = kadanoff_baym_lhs(; G0_inv, G_R, G_K, Σ_R, Σ_K)
        # Exact Botermans-Malfliet identity at order 1:
        # {G0_inv - Re Σ^R, G^K}_PB - {Σ^K, Re G^R}_PB
        pb(A, B) = sum(A.dX[i] * B.dp[i] - A.dp[i] * B.dX[i] for i in 1:2)
        Re_ΣR = WignerJet(real(Σ_R.value), real.(Σ_R.dX), real.(Σ_R.dp))
        Re_GR = WignerJet(real(G_R.value), real.(G_R.dX), real.(G_R.dp))
        expected_bm = pb(G0_inv - Re_ΣR, G_K) - pb(Σ_K, Re_GR)
        @test isapprox(lhs, expected_bm; rtol=1e-13, atol=1e-14)
        # Uniform equilibrium (all X-gradients zero): Botermans-Malfliet drift vanishes identically!
        G_R_eq = WignerJet(1.2 + 0.3im, (0.0, 0.0), (-0.1, 0.5))
        G_K_eq = WignerJet(0.0 - 0.8im, (0.0, 0.0), (0.3, -0.4))
        Σ_R_eq = WignerJet(0.5 - 0.1im, (0.0, 0.0), (0.3, -0.2))
        Σ_K_eq = WignerJet(0.0 - 0.4im, (0.0, 0.0), (0.1, 0.2))
        @test isapprox(
            kadanoff_baym_lhs(; G0_inv, G_R=G_R_eq, G_K=G_K_eq, Σ_R=Σ_R_eq, Σ_K=Σ_K_eq),
            0.0;
            atol=1e-15,
        )
    end

    @testset "4. Sieberer, Buchhold & Diehl (2016) & Thompson-Kamenev (2023): Driven-Dissipative Lindblad" begin
        @qfields ψ::Boson
        @params γ_down::Real γ_up::Real γ2::Real γ_deph::Real

        # 4a. Multi-channel thermal bath Lindblad action: exact continuum causality & exact R/A/K weights
        S_bath_cont = substitute(
            lindblad_action(ψ => γ_down, bar(ψ) => γ_up),
            KC.Regularization.Plus => KC.Regularization.Zero,
            KC.Regularization.Minus => KC.Regularization.Zero,
        )
        @test iszero(substitute(S_bath_cont, ψ[Quantum] => 0, bar(ψ[Quantum]) => 0))
        S_bath_b = lindblad_action(ψ => γ_down, bar(ψ) => γ_up)
        Σ_bath_b = self_energy(KC.one_body_vertices(S_bath_b), 1)
        @test !isempty(Σ_bath_b[Retarded]) && !isempty(Σ_bath_b[Keldysh])
        # Exact single-particle bath self-energy in SymmetricRAK:
        # Σ^R = (-i/2)(γ_down - γ_up), Σ^K = -i (γ_down + γ_up) (so n_ss = γ_up / (γ_down - γ_up))
        wR_bath = sum(only(w.terms).second for w in values(Σ_bath_b[Retarded].terms))
        wK_bath = sum(only(w.terms).second for w in values(Σ_bath_b[Keldysh].terms))
        @test iszero(
            wR_bath - KC.Coeff(Complex{Rational{Int}}(0, -1 // 2)) * (γ_down - γ_up)
        )
        @test iszero(wK_bath - KC.Coeff(Complex{Rational{Int}}(0, -1)) * (γ_down + γ_up))

        # Verify bosonic 2-body loss rate I[n] = -4 γ2 ∫ n_q n_k
        S_loss2 = lindblad_action(ψ^2 => γ2)
        C_loss2 = KC.kinetic_kernel(S_loss2, 1)
        @test length(C_loss2) == 1
        @test only(only(values(C_loss2.terms)).terms).second ==
            Complex{Rational{Int}}(-4, 0)

        # 4b. Markovian number-conserving dephasing (jump L = bar(ψ) * ψ):
        #     Exact particle number conservation sum_k I[n](k) == 0 with non-trivial dynamics
        S_deph = lindblad_action(bar(ψ) * ψ => γ_deph)
        C_deph = KC.kinetic_kernel(S_deph, 1)
        @test !isempty(C_deph)
        kgrid = MomentumGrid(collect(range(-1.5, 1.5; length=9)); weights=fill(3.0 / 8, 9))
        cc_deph = KC.compile_kernel(
            C_deph; grid=kgrid, dispersion=k -> k^2, width=0.2, params=(γ_deph=0.3,)
        )
        n_test = [0.2 + 0.5 * exp(-k[1]^2) for k in kgrid.points]
        du_deph = cc_deph(n_test, (γ_deph=0.3,))
        @test maximum(abs, du_deph) > 1e-6
        @test abs(sum(du_deph)) < 1e-12 * maximum(abs, du_deph)
        # Uniform occupation distribution is an exact steady state of number-conserving dephasing
        n_unif = fill(0.45, length(kgrid.points))
        du_unif = cc_deph(n_unif, (γ_deph=0.3,))
        @test maximum(abs, du_unif) < 1e-14
    end

    @testset "5. Bogoliubov (1947), Beliaev (1958) & Multi-Species Hubbard 2PI / Skeleton Expansion" begin
        # 5a. Gross-Pitaevskii equation via condensate shift + one_point_eom
        @qfields b::Boson
        @params g::Real μ::Real
        @cfields ψ0
        S_bec = keldysh_action(μ * bar(b) * b - (g / 2) * bar(b)^2 * b^2)
        S_bec_shift = shift(S_bec, b => ψ0)
        gpe = one_point_eom(S_bec_shift, ψ0)
        @test !iszero(gpe)
        gpe_w = only(gpe.terms).second
        @test length(gpe_w.terms) == 2
        # In SymmetricRAK (ψ0_c = √2 ψ0_phys): μ ψ0_c - (g/2) |ψ0_c|^2 ψ0_c = 0 => μ = g |ψ0_phys|^2
        gpe_coeffs = [c for (_, c) in gpe_w.terms]
        @test any(c -> iszero(c - μ), gpe_coeffs)
        @test any(c -> iszero(c + (g / 2)), gpe_coeffs)

        # 5b. Beliaev / Popov 2PI anomalous Hessian commutativity: δ²Γ₂ / (δG δF) == δ²Γ₂ / (δF δG)
        Γ2_bec = twopi_action(
            keldysh_action(-(g / 2) * bar(b)^2 * b^2),
            2;
            rule=KC.PropagatorRule(; anomalous=true),
        )
        H_GF = δ(δ(Γ2_bec, G(b)), F(b))
        H_FG = δ(δ(Γ2_bec, F(b)), G(b))
        @test !isempty(H_GF)
        @test H_GF == H_FG

        # 5c. Multi-species Hubbard 2PI Hessian commutativity & exact skeleton expansion!
        @qfields cu::Fermion cd::Fermion
        @params U::Real
        S_hub = keldysh_action(-U * bar(cu) * bar(cd) * cd * cu)
        Γ2_hub = twopi_action(S_hub, 2)
        @test δ(δ(Γ2_hub, G(cu)), G(cd)) == δ(δ(Γ2_hub, G(cd)), G(cu))

        Σ_hub_skel = self_energy(S_hub, 1:2; target=cu, skeleton=true)
        Σ_hub_bare = self_energy(S_hub, 1:2; target=cu)
        @test expand_skeleton(S_hub, Σ_hub_skel; max_order=2) == Σ_hub_bare
    end

    @testset "6. Migdal-Eliashberg (1958/1960): Electron-Phonon 2PI Self-Energy & Polarization" begin
        @qfields e::Fermion φ::RealBoson
        @params g_ep::Real
        S_ep = keldysh_action(-g_ep * φ * bar(e) * e)
        Γ2_ep = twopi_action(S_ep, 2)

        # Electron Migdal self-energy Σ_e = δΓ₂ / δG_e matches direct 1PI self-energy identically
        Σ_e_2pi = self_energy(Γ2_ep, G(e))
        Σ_e_dir = self_energy(S_ep, 2; target=e, skeleton=true)
        @test Σ_e_2pi == Σ_e_dir
        @test !isempty(Σ_e_2pi[Retarded]) && !isempty(Σ_e_2pi[Keldysh])

        # Phonon polarization bubble Π_ph = 2 δΓ₂ / δD_ph matches direct phonon self-energy identically
        Π_ph_2pi = self_energy(Γ2_ep, G(φ))
        Π_ph_dir = self_energy(S_ep, 2; target=φ, skeleton=true)
        @test Π_ph_2pi == Π_ph_dir
        @test !isempty(Π_ph_2pi[Retarded]) && !isempty(Π_ph_2pi[Keldysh])
    end

    @testset "7. QED Ward Identity & SU(N_c) QCD Color Casimirs (Peskin & Schroeder)" begin
        # 7a. Exact 1-loop QED photon polarization Ward identity q_μ Π^{μν}(q) == 0
        @qfields ψ::Fermion
        L = LorentzSpace(4)
        S_sp = SpinorSpace(4)
        μ = KC.SymIndex(:μ, L)
        ν = KC.SymIndex(:ν, L)
        α = KC.SymIndex(:α, S_sp)
        β = KC.SymIndex(:β, S_sp)
        γ_mu = KC.TensorAtom(:gamma, :γ, KC.SymIndex[up(μ), α, β])
        γ_nu = KC.TensorAtom(:gamma, :γ, KC.SymIndex[up(ν), α, β])
        J_mu = bar(ψ[α]) * γ_mu * ψ[β]
        J_nu = bar(ψ[α]) * γ_nu * ψ[β]
        Π_qed = bubble(J_mu, J_nu; rule=KC.MatrixPropagatorRule(ψ), basis=ContourPM())
        @test !iszero(Π_qed)
        q_mom = KC.basis_momentum(KC.MomentumBasis(1), 1)
        @test iszero(ward_reduce(q_mom[down(μ)] * Π_qed, :q))

        # 7b. Exact SU(N_c) color Casimirs:
        #     Dynkin index: Tr(T^a T^b) = T_F δ^{ab} with T_F = 1/2
        #     Fundamental quadratic Casimir: (T^a T^a)_{ij} = C_F δ_{ij} with C_F = (N_c^2 - 1)/(2 N_c)
        @dims Nc
        F_sp = FundamentalSpace(Nc)
        A_sp = AdjointSpace(Nc)
        i = KC.SymIndex(:i, F_sp)
        j = KC.SymIndex(:j, F_sp)
        k = KC.SymIndex(:k, F_sp)
        a = KC.SymIndex(:a, A_sp)
        b = KC.SymIndex(:b, A_sp)

        # Tr(T^a T^b) = T^a_{ij} T^b_{ji} = (1/2) δ^{ab}
        tr_TT = contract_tensors(SUNGenerator(a, i, j) * SUNGenerator(b, j, i))
        @test iszero(simplify(tr_TT - (1 // 2) * Delta(a, b)))

        # (T^a T^a)_{ij} = T^a_{ik} T^a_{kj} = ((Nc^2 - 1) / (2 Nc)) δ_{ij}
        casimir_F = contract_tensors(SUNGenerator(a, i, k) * SUNGenerator(a, k, j))
        @test iszero(simplify(casimir_F - ((Nc^2 - 1) / (2 * Nc)) * Delta(i, j)))
    end

    @testset "8. Stefanucci & van Leeuwen (2013): KP Contour KMS, Ghost KMS & Spin-Polarized 2nd Born" begin
        grid = ContourGrid(KonstantinovPerelContour(1.5); nt=6, dt=0.1, nτ=11)

        # 8a. Exact KMS periodicity across Boson (+1), Fermion (-1), Majorana (-1), and Ghost (+1)!
        @test KC.kms_statistics_sign(Boson) == 1
        @test KC.kms_statistics_sign(RealBoson) == 1
        @test KC.kms_statistics_sign(Fermion) == -1
        @test KC.kms_statistics_sign(Majorana) == -1
        @test KC.kms_statistics_sign(Ghost) == 1

        for (kind, energy) in ((Boson, 1.1), (Fermion, 0.7), (Majorana, 0.9), (Ghost, 1.3))
            G_th = thermal_propagator(grid, kind; energy=energy)
            # KMS boundary condition: G^M(β-) == ξ * G^M(0+) where ξ = +1 (periodic) or -1 (antiperiodic)
            # Note: G^M(τ) for τ ∈ [0, β] satisfies G^M(β) = -i G^<(0,0) and G^M(0) = -i G^>(0,0) = ξ * (-i G^<(0,0))?
            # Verify exact KMS relation G^M(0+) = -i G^>(0,0) and G^M(β-) = ξ * (-i G^<(0,0))!
            gm_0 = G_th.storage.matsubara[1, 1]
            gm_beta = G_th.storage.matsubara[end, 1]
            g_less = G_th.storage.lesser[1, 1]
            g_great = G_th.storage.greater[1, 1]
            @test isapprox(gm_0, -im * g_great; rtol=1e-12)
            @test KC.check_kms_boundary(kind, -im * g_less, gm_beta; rtol=1e-12)
        end

        # 8b. Spin-polarized Hubbard 2nd-Born self-energy on KP contour with G_up != G_dn:
        #     Hartree-Fock Σ^HF_up = +U n_dn (independent of n_up!)
        @qfields cu::Fermion cd::Fermion
        @params U::Real
        S_hub = keldysh_action(-U * bar(cu) * cu * bar(cd) * cd; ordering=NormalOrdered)
        Σ_up = self_energy(S_hub, 1:2; target=cu, skeleton=true)
        fn_up = compile(Σ_up, grid)

        G_up = thermal_propagator(grid, Fermion; energy=0.3)
        G_dn = thermal_propagator(grid, Fermion; energy=1.4)
        out_up = fn_up((cu=G_up, cd=G_dn); params=Dict(U => 0.6))
        n_dn_exact = 1.0 / (exp(1.5 * 1.4) + 1.0)
        @test isapprox(real(out_up.hf[1]), 0.6 * n_dn_exact; rtol=1e-12)
        @test imag(out_up.corr.storage.greater[1, 1] - out_up.corr.storage.lesser[1, 1]) <
            -1e-4
        # Exact KMS on correlation self-energy: Σ^M(0+) = -i Σ^>(0, 0)
        @test isapprox(
            out_up.corr.storage.matsubara[1, 1],
            -im * out_up.corr.storage.greater[1, 1];
            rtol=1e-12,
        )
    end

    @testset "9. Wigner Gradient Expansion Compilation (WignerRep{1} Chain Rule) & Quenched Disorder" begin
        @qfields ϕ::RealBoson
        @params λ::Real
        S = keldysh_action(-(λ / 24) * ϕ^4)
        Σ2_mom = self_energy(S, 2; skeleton=true)
        Σ2_w1 = wigner_transform(Σ2_mom; gradient_order=Val(1))
        @test Σ2_w1 isa KC.DiagramExpr{KC.WignerRep{1},KC.SelfEnergyRole}

        # Exact analytic propagator G(X, ω) with exact derivatives ∂_X G and ∂_ω G:
        # Verify WignerRep{1} `dX` AND `dp` both match central finite differences via chain rule!
        G_val_X(comp, X, ω) = begin
            mX = 0.5 + 0.25 * X
            if comp isa Retarded
                return 1.0 / (ω + im * mX)
            elseif comp isa Advanced
                return 1.0 / (ω - im * mX)
            else
                return -2.0im * mX / (ω^2 + mX^2)
            end
        end
        dG_dX(comp, X, ω) = begin
            mX = 0.5 + 0.25 * X
            dm = 0.25
            if comp isa Retarded
                return -im * dm / (ω + im * mX)^2
            elseif comp isa Advanced
                return im * dm / (ω - im * mX)^2
            else
                return -2.0im * dm * (ω^2 - mX^2) / (ω^2 + mX^2)^2
            end
        end
        dG_dω(comp, X, ω) = begin
            mX = 0.5 + 0.25 * X
            if comp isa Retarded
                return -1.0 / (ω + im * mX)^2
            elseif comp isa Advanced
                return -1.0 / (ω - im * mX)^2
            else
                return 4.0im * mX * ω / (ω^2 + mX^2)^2
            end
        end

        X0 = 0.4
        G_w0_at(X) = (comp, _fam, p) -> G_val_X(comp, X, p[1])
        G_w1 =
            (comp, _fam, p) -> begin
                ω = p[1]
                return WignerJet(
                    G_val_X(comp, X0, ω), (dG_dX(comp, X0, ω),), (dG_dω(comp, X0, ω),)
                )
            end
        plan_w0 = KC.compile_callbacks(Σ2_mom; G=G_w0_at(X0), component=Retarded)
        plan_w1 = KC.compile_callbacks(Σ2_w1; G=G_w1, component=Retarded)

        res_w1 = plan_w1([0.3, -0.4], [0.7, 1.0])
        h = 1e-6
        fd_dp =
            (plan_w0([0.3, -0.4], [0.7 + h, 1.0]) - plan_w0([0.3, -0.4], [0.7 - h, 1.0])) /
            (2 * h)
        plan_w0_p = KC.compile_callbacks(Σ2_mom; G=G_w0_at(X0 + h), component=Retarded)
        plan_w0_m = KC.compile_callbacks(Σ2_mom; G=G_w0_at(X0 - h), component=Retarded)
        fd_dX =
            (plan_w0_p([0.3, -0.4], [0.7, 1.0]) - plan_w0_m([0.3, -0.4], [0.7, 1.0])) /
            (2 * h)
        @test res_w1 isa WignerJet{1}
        @test isapprox(res_w1.value, plan_w0([0.3, -0.4], [0.7, 1.0]); rtol=1e-12)
        @test isapprox(res_w1.dp[1], fd_dp; rtol=1e-6)
        @test isapprox(res_w1.dX[1], fd_dX; rtol=1e-6)

        # 1-loop complex boson propagator WignerRep{1} Keldysh matches i*(G^R ⋆ T ⋆ G^K + G^K ⋆ T ⋆ G^A)
        # and is strictly anti-Hermitian (|real| < 1e-12)!
        @qfields ψ_w::Boson
        @params g_w::Real
        S_w = keldysh_action(-(g_w / 2) * bar(ψ_w)^2 * ψ_w^2)
        P1_w1 = wigner_transform(propagator(S_w, 1); gradient_order=Val(1))
        plan_p1_K = KC.compile_callbacks(P1_w1; G=G_w1, component=Keldysh)
        q_w, l_w, g_val = 0.7, 0.3, 0.8
        res_p1_K = plan_p1_K([l_w], (q=q_w, g_w=g_val))
        # Exact tadpole jet T(X) = +g_w * G^K(X, l) (independent of external momentum q)
        G_R_j = G_w1(Retarded(), ψ_w, (q_w,))
        G_A_j = G_w1(Advanced(), ψ_w, (q_w,))
        G_K_j = G_w1(Keldysh(), ψ_w, (q_w,))
        G_K_l = G_w1(Keldysh(), ψ_w, (l_w,))
        T_j = WignerJet(g_val * G_K_l.value, (g_val * G_K_l.dX[1],), (0.0 + 0.0im,))
        # Order-1 Moyal triple product A ⋆ B ⋆ C = A*B*C + (i/2)({A,B}*C + {A*B,C})
        # Wait: exact WignerJet star composition at order 1:
        star1_val(A, B, C) = begin
            # (A ⋆ B) has value A*B + (i/2){A,B}, and its 1st-order derivatives are ∂(A*B)
            AB = A * B
            val_AB = moyal_star(A, B; order=Val(1))
            AB_j = WignerJet(val_AB, AB.dX, AB.dp)
            return moyal_star(AB_j, C; order=Val(1))
        end
        expected_p1_K = im * (star1_val(G_R_j, T_j, G_K_j) + star1_val(G_K_j, T_j, G_A_j))
        @test isapprox(res_p1_K.value, expected_p1_K; rtol=1e-12)
        @test abs(real(res_p1_K.value)) < 1e-12

        # Exact order-2 Moyal star associativity |(A ⋆ B) ⋆ C - A ⋆ (B ⋆ C)| < 1e-13
        # For any three quadratic polynomials in 2D phase space (X1, X2, p1, p2),
        # order-2 Moyal star is exact to all orders, so associativity holds to machine precision!
        function _jet2_2d(f, X, p)
            z0 = vcat(collect(X), collect(p))
            val = f(z0)
            g_re = ForwardDiff.gradient(z -> real(f(z)), z0)
            g_im = ForwardDiff.gradient(z -> imag(f(z)), z0)
            g = Complex.(g_re, g_im)
            H_re = ForwardDiff.hessian(z -> real(f(z)), z0)
            H_im = ForwardDiff.hessian(z -> imag(f(z)), z0)
            H = Complex.(H_re, H_im)
            return WignerJet(
                val, (g[1], g[2]), (g[3], g[4]), H[1:2, 1:2], H[1:2, 3:4], H[3:4, 3:4]
            )
        end
        polyA(z) =
            (1.2 + 0.3im) + 0.5 * z[1] - 0.4 * z[2] + 0.7 * z[3] - 0.2 * z[4] +
            0.3 * z[1]^2 - 0.25 * z[1] * z[4] +
            0.4 * z[2] * z[3] +
            0.15 * z[3]^2
        polyB(z) =
            (0.8 - 0.5im) - 0.3 * z[1] + 0.6 * z[2] - 0.1 * z[3] +
            0.5 * z[4] +
            0.2 * z[2]^2 +
            0.35 * z[1] * z[3] - 0.18 * z[2] * z[4] + 0.22 * z[4]^2
        polyC(z) =
            (-0.6 + 0.4im) + 0.4 * z[1] + 0.2 * z[2] + 0.3 * z[3] - 0.6 * z[4] -
            0.15 * z[1] * z[2] + 0.28 * z[1] * z[4] - 0.33 * z[3] * z[4] + 0.19 * z[1]^2
        star2_fn(f, g) =
            z -> moyal_star(
                _jet2_2d(f, (z[1], z[2]), (z[3], z[4])),
                _jet2_2d(g, (z[1], z[2]), (z[3], z[4]));
                order=Val(2),
            )
        X_pt, p_pt = (0.3, -0.5), (0.7, 0.2)
        lhs_assoc = moyal_star(
            _jet2_2d(star2_fn(polyA, polyB), X_pt, p_pt),
            _jet2_2d(polyC, X_pt, p_pt);
            order=Val(2),
        )
        rhs_assoc = moyal_star(
            _jet2_2d(polyA, X_pt, p_pt),
            _jet2_2d(star2_fn(polyB, polyC), X_pt, p_pt);
            order=Val(2),
        )
        @test abs(lhs_assoc - rhs_assoc) < 1e-13

        # QuenchedDisorder basis invariance: V_imp^+ = V_imp^- = V_imp^c (no spurious √2 factor!)
        @qfields V_imp::KC.QuenchedDisorder c_imp::Fermion
        S_imp_sym = keldysh_action(-V_imp * bar(c_imp) * c_imp; basis=SymmetricRAK())
        S_imp_asy = change_basis(S_imp_sym, AsymmetricRAK())
        @test change_basis(S_imp_asy, SymmetricRAK()) == S_imp_sym
        @test S_imp_asy ==
            keldysh_action(-V_imp * bar(c_imp) * c_imp; basis=AsymmetricRAK())
    end
end
