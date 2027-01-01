using Test
using KeldyshContraction
using KeldyshContraction:
    influence_action,
    bubble,
    vary,
    change_basis,
    fourier_transform,
    check_invariants,
    dyson_expand,
    simplify
using KeldyshContraction:
    AllPinch,
    Anomalous,
    AsymmetricRAK,
    ContourGrid,
    KeldyshContour,
    Lorentzian,
    MomentumGrid,
    PropagatorRule,
    RegularPinch,
    SymmetricRAK,
    WignerJet,
    linearize,
    nambu_self_energy,
    project,
    render,
    shift
const KC = KeldyshContraction

struct _P0CustomBosonKind <: KC.AbstractFieldKind end
KC.exchange_statistics(::Type{_P0CustomBosonKind}) = KC.CommutingExchange()
KC.kms_statistics(::Type{_P0CustomBosonKind}) = KC.PeriodicKMS()
KC.causal_structure(::Type{_P0CustomBosonKind}) = KC.DynamicalCausal()
KC.conjugation_structure(::Type{_P0CustomBosonKind}) = KC.ComplexConjugation()

struct _P0GrassmannDisorderKind <: KC.AbstractFieldKind end
KC.exchange_statistics(::Type{_P0GrassmannDisorderKind}) = KC.GrassmannExchange()
KC.kms_statistics(::Type{_P0GrassmannDisorderKind}) = KC.NoKMS()
KC.causal_structure(::Type{_P0GrassmannDisorderKind}) = KC.StaticDisorderCausal()
KC.conjugation_structure(::Type{_P0GrassmannDisorderKind}) = KC.RealConjugation()

@testset "PR 1 Scientific Trust & Eager Canonicalization Regressions" begin
    @testset "1. CompiledPlan non-normal edges, elastic frequency & emit_code guards" begin
        @coords x y
        @kernels V_ret(retarded=true)
        @qfields ψ::Fermion V_imp::KC.QuenchedDisorder
        @params u_imp::Real

        # 1a. Quenched disorder elastic frequency routing: D_imp receives ω=0 while G keeps ω_ext
        S_imp = keldysh_action(-u_imp * V_imp * bar(ψ) * ψ)
        Σ_imp = self_energy(S_imp, 2; target=ψ)
        @test_throws ArgumentError KC.compile_callbacks(
            Σ_imp; G=(comp, fam, p) -> 1.0, component=Retarded
        )
        seen_D_freq = Float64[]
        seen_G_freq = Float64[]
        plan_imp = KC.compile_callbacks(
            Σ_imp;
            G=(comp, fam, p) -> begin
                push!(seen_G_freq, p[1])
                return 1.0 / (p[1] - p[2]^2 + 0.2im)
            end,
            D=(comp, fam, p) -> begin
                push!(seen_D_freq, p[1])
                return 1.0 / (1.0 + p[2]^2)
            end,
            component=Retarded,
        )
        val_imp = plan_imp([(0.0, 0.4)], (q=(1.7, 0.3), u_imp=0.5))
        @test isfinite(abs(val_imp))
        @test !isempty(seen_D_freq) && all(==(0.0), seen_D_freq)
        @test !isempty(seen_G_freq) && all(w -> isapprox(w, 1.7; atol=1e-12), seen_G_freq)
        @test_throws ArgumentError KC.emit_code(plan_imp)

        # 1b. Bilocal kernel edge requires K= evaluator
        S_dyn = influence_action(V_ret(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_gw = self_energy(S_dyn, 1; target=ψ)
        @test_throws ArgumentError KC.compile_callbacks(
            Σ_gw; G=(comp, fam, p) -> 1.0, component=Retarded
        )
        plan_gw = KC.compile_callbacks(
            Σ_gw;
            G=(comp, fam, p) -> 1.0 / (p[1] + 0.3im),
            K=(comp, name, p) -> 1.0 / (1.0 + p[1]^2),
            component=Retarded,
        )
        @test isfinite(abs(plan_gw([0.2], (q=0.5,))))

        # 1c. WignerRep{1} plan rejected by emit_code
        @qfields b::Boson
        @params g::Real
        Σ_w1 = wigner_transform(
            self_energy(keldysh_action(-(g / 2) * bar(b)^2 * b^2), 1); gradient_order=Val(1)
        )
        plan_w1 = KC.compile_callbacks(
            Σ_w1; G=(c, f, p) -> WignerJet(1.0 + 0.0im, (0.0,), (0.0,)), component=Retarded
        )
        @test_throws ArgumentError KC.emit_code(plan_w1)
    end

    @testset "2. Eager NonPoly radical normalization & fail-loud substitute/simplify" begin
        @params g::Real γ::Real
        @qfields a::Boson

        # 2a. lindblad_action(sqrt(γ) * a^2 => 1) eagerly matches lindblad_action(a^2 => γ)
        S_sqrt = lindblad_action(sqrt(γ) * a^2 => 1)
        S_pair = lindblad_action(a^2 => γ)
        @test S_sqrt == S_pair
        @test KC.kinetic_kernel(S_sqrt, 1) == KC.kinetic_kernel(S_pair, 1)

        # 2b. substitute accepts Dict, Vector{<:Pair}, Pair... across QExpr, Action, DiagramExpr, CollisionKernel
        S = keldysh_action(-(g / 2) * bar(a)^2 * a^2)
        @test substitute(S, Dict(g => 2)) == substitute(S, g => 2)
        @test substitute(S, [g => 2]) == substitute(S, g => 2)
        Σ = self_energy(S, 1)
        @test substitute(Σ, Dict(g => 2)) == substitute(Σ, g => 2)
        @test substitute(Σ, [g => 2]) == substitute(Σ, g => 2)
        @test simplify(Σ) == Σ

        C = KC.kinetic_kernel(S_pair, 1)
        C_sub = substitute(C, γ => 3)
        @test substitute(C, Dict(γ => 3)) == C_sub
        @test substitute(C, [γ => 3]) == C_sub
        @test simplify(C) == C

        # 2c. Unsupported LHS rules throw ArgumentError instead of silent no-op
        @test_throws ArgumentError substitute(Σ, Propagator(a) => 1)
        @test_throws ArgumentError substitute(S, 1 => 2)
    end

    @testset "3. Indexed derivatives in fourier_transform & MomentumMonomial display" begin
        @dims d
        @indices μ::KC.LorentzSpace(d)
        @params λ::Real
        @qfields φ::RealBoson

        # Indexed derivative vertex lowers to MomDot in MomentumRep (not dropped!)
        dφ_dn = partial(φ, KC.down(μ))
        dφ_up = partial(φ, KC.up(μ))
        S_der = keldysh_action(-(λ / 2) * dφ_dn * dφ_up * φ^2)
        Σ_der = self_energy(S_der, 1)
        @test !isempty(Σ_der[Retarded])
        has_mom_tensor = any(
            w -> any(
                p -> any(
                    t ->
                        t.species === KC.TensorSpecies.MomDot ||
                        t.species === KC.TensorSpecies.MomVec,
                    p.first.tensors,
                ),
                w.terms,
            ),
            values(Σ_der[Retarded].terms),
        )
        @test has_mom_tensor

        # Coordinate-axis partial derivative renders MomentumMonomial in Plain, LaTeX, Typst
        S_x = keldysh_action(-(λ / 2) * partial(φ, :x)^2 * φ^2)
        Σ_x = self_energy(S_x, 1)[Retarded]
        @test occursin("_x", repr(MIME"text/plain"(), Σ_x))
        @test occursin("_{x}", String(render(Σ_x, KC.LaTeX)))
        @test occursin("_(x)", String(render(Σ_x, KC.Typst)))
    end

    @testset "4. Cross-species BCS Grassmann sign & canonical anomalous edges" begin
        @qfields c_up::Fermion c_dn::Fermion
        @params U::Real
        S_hub = keldysh_action(-U * bar(c_up) * bar(c_dn) * c_dn * c_up)
        Γ_bcs = twopi_action(
            S_hub, 1; rule=PropagatorRule(; anomalous_pairs=[(c_up, c_dn)])
        )
        Σ_nambu = self_energy(Γ_bcs, (c_up, c_dn))
        ΔR = Σ_nambu.anomalous[Retarded]
        ΔA = Σ_nambu.anomalous[Advanced]
        @test length(ΔR) == 1 && length(ΔA) == 1
        # Static BCS gap must be Hermitian: Δ^R and Δ^A carry the exact same scalar weight (not opposite sign!)
        wR = only(values(ΔR.terms))
        wA = only(values(ΔA.terms))
        @test wR == wA
    end

    @testset "5. QED Metric, 2PI cut without scalar Schur, dyson_expand RAK & ward_reduce guard" begin
        @dims d
        @indices μ ν::KC.LorentzSpace(d)
        @indices α β::KC.SpinorSpace(4)
        @params e_q::Real
        @qfields ψ::Fermion A::RealBoson

        # 5a. Diagonal Minkowski propagator emits Metric, not :edge_prop
        et = KC.edge_index_tensor(
            KC.PropagatorRule(),
            KC.field_spec(A[KC.down(μ)]),
            KC.field_spec(A[KC.down(ν)]),
            KC.SymIndex[KC.down(μ)],
            KC.SymIndex[KC.down(ν)],
            UInt16(1),
        )
        @test length(et) == 1 && et[1].species === KC.TensorSpecies.Metric

        # 5b. QED 2PI cut on photon line yields γ^e1 S_0 γ^e2 S_0 without scalar (1/d) δ
        γ_mu = KC.TensorAtom(:gamma, :γ, KC.SymIndex[KC.up(μ), α, β])
        S_qed = keldysh_action(e_q * bar(ψ[α]) * γ_mu * ψ[β] * A[KC.down(μ)])
        Γ_qed = twopi_action(S_qed, 2; rule=KC.MatrixPropagatorRule(ψ))
        Π_2pi = self_energy(Γ_qed, Propagator(A))
        @test !isempty(Π_2pi[Retarded])
        for w in values(Π_2pi[Retarded].terms)
            for (fk, _) in w.terms
                @test count(
                    t ->
                        t.species === KC.TensorSpecies.Custom &&
                        t.custom_species === :gamma,
                    fk.tensors,
                ) == 2
                @test count(t -> t.species === KC.TensorSpecies.EdgeProp, fk.tensors) == 2
                @test !any(t -> t.species === KC.TensorSpecies.Delta, fk.tensors)
            end
        end

        # 5c. dyson_expand uses bare_family (not fermion from Π) & exact 2x2 Keldysh RAK components
        @coords x y
        @kernels V_ret(retarded=true)
        @qfields c::Fermion
        Π_ph = KC.bubble(c, c; channel=KC.ChannelKind.ParticleHole)
        W = dyson_resum(V_ret, Π_ph; name=:W, channel=KC.ChannelKind.ParticleHole)
        W_exp = KC.dyson_expand(W; max_order=1)
        @test W.bare_family.name === :V_ret
        @test !isempty(W_exp[Retarded]) &&
            !isempty(W_exp[Advanced]) &&
            !isempty(W_exp[Keldysh])

        # 5d. ward_reduce must not falsely zero a scalar-propagator bubble with an arbitrary tensor
        @qfields φ_s::Boson
        T_arb = KC.TensorAtom(:arbitrary_nonconserved, :T, KC.SymIndex[KC.up(μ)])
        Π_sc = KC.bubble(
            bar(φ_s) * T_arb * φ_s,
            bar(φ_s) *
            KC.TensorAtom(:arbitrary_nonconserved, :T, KC.SymIndex[KC.up(ν)]) *
            φ_s;
            basis=KC.ContourPM(),
        )
        q_mom = KC.basis_momentum(KC.MomentumBasis(1), 1)
        @test !iszero(KC.ward_reduce(q_mom[KC.down(μ)] * Π_sc, :q))
    end

    @testset "6. Kinetics: pinch blocking, Beliaev-Landau/Majorana reality, MSR/anomalous guards & projection" begin
        @params g::Real γ::Real g3::Real g_m::Real
        @qfields b::Boson
        Sg = keldysh_action(-(g / 2) * bar(b)^2 * b^2)

        # 6a. 3rd-order pinch=RegularPinch() has zero collinear δ(Δε)*PV(1/Δε) supports
        C3_reg = KC.kinetic_kernel(Sg, 3; pinch=RegularPinch())
        for sec in keys(C3_reg.terms)
            supp = KC.frequency_support(sec)
            @test !KC.has_singular_support_pinch(supp)
        end

        # 6b. Cubic Beliaev-Landau has zero imaginary PV sectors
        S3 = keldysh_action(-g3 * (bar(b)^2 * b + bar(b) * b^2))
        C3 = KC.kinetic_kernel(S3, 2)
        @test !isempty(C3)
        @test all(poly -> all(p -> iszero(imag(p.second)), poly), values(C3.terms))

        # 6c. Majorana 4-fermion reduces to 1 real sector with zero imaginary PV terms
        @qfields η1::Majorana η2::Majorana η3::Majorana η4::Majorana
        C_maj = KC.kinetic_kernel(keldysh_action(-g_m * η1 * η2 * η3 * η4), 2; target=η1)
        @test length(C_maj.terms) == 1
        @test all(poly -> all(p -> iszero(imag(p.second)), poly), values(C_maj.terms))

        # 6d. Anomalous F/Fbar and MSRJField throw ArgumentError in normal quantum collision_kernel
        Δ_anom = self_energy(
            twopi_action(Sg, 1; rule=PropagatorRule(; anomalous=true)), Anomalous(b)
        )
        @test_throws ArgumentError KC.kinetic_kernel(Δ_anom)
        Σ_anom2 = self_energy(
            twopi_action(Sg, 2; rule=PropagatorRule(; anomalous=true)), Propagator(b)
        )
        @test_throws ArgumentError KC.kinetic_kernel(Σ_anom2)
        @qfields φ_msr::KC.MSRJField
        S_msr = keldysh_action(-(g / 2) * φ_msr^4)
        @test_throws ArgumentError KC.kinetic_kernel(S_msr, 2)

        # 6e. project(linearize(...), modes) rejects δ/PV-supported and unparameterized multi-sector kernels
        C_el = KC.kinetic_kernel(Sg, 2)
        @test_throws ArgumentError project(linearize(C_el, 0.5), (:n => Returns(1.0),))
        @test iszero(project(C_el, KC.NumberMoment()))
        @test iszero(project(C_el, KC.EnergyMoment()))

        @params γ1::Real γ2::Real
        S_loss_mix = lindblad_action(b => γ1) + lindblad_action(b^2 => γ2)
        C_loss_mix = KC.kinetic_kernel(S_loss_mix, 1)
        @test_throws ArgumentError project(
            linearize(C_loss_mix, 0.5), (:n => Returns(1.0),)
        )
        P_mix = project(
            linearize(C_loss_mix, 0.5), (:n => Returns(1.0),); params=(γ1=0.2, γ2=0.5)
        )
        @test isfinite(matrix(P_mix)[1, 1])
    end

    @testset "7. Contours: matrix(::ContourBlock), full O(h^4) Gregory & KP :M/:rm/:lm" begin
        grid1 = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=11, dt=0.1, nτ=11)
        grid2 = ContourGrid(KC.KonstantinovPerelContour(1.0); nt=21, dt=0.05, nτ=21)
        G1_a = KC.thermal_propagator(grid1, Fermion; energy=1.2)
        G1_b = KC.thermal_propagator(grid1, Fermion; energy=0.7)
        G2_a = KC.thermal_propagator(grid2, Fermion; energy=1.2)
        G2_b = KC.thermal_propagator(grid2, Fermion; energy=0.7)

        # 7a. matrix(::ContourBlock) returns dense 2N x 2N matrix without MethodError
        M_th = matrix(G1_a)
        @test size(M_th) == (22, 22)

        # 7b. Full langreth_convolution(A, B, grid; order=4) achieves O(h^4) accuracy matching slice
        C1 = KC.langreth_convolution(G1_a, G1_b, grid1; order=4)
        C2 = KC.langreth_convolution(G2_a, G2_b, grid2; order=4)
        exact_R = -(exp(-im * 1.2 * 1.0) - exp(-im * 0.7 * 1.0)) / (-im * (1.2 - 0.7))
        err1 = abs(C1.storage.retarded[end, 1] - exact_R)
        err2 = abs(C2.storage.retarded[end, 1] - exact_R)
        @test err1 / err2 > 14.0
        sl2 = KC.langreth_convolution(G2_a, G2_b, grid2; slice=21, order=4)
        @test isapprox(C2.storage.retarded[21, :], sl2.retarded; atol=1e-14)
        @test isapprox(C2.storage.lesser[21, :], sl2.lesser; atol=1e-14)

        # 7c. Symbolic KP self_energy emits :M, :rm, :lm components
        @qfields b_kp::Boson
        @params g::Real
        C_kp = KC.KonstantinovPerelContour(1.0)
        S_kp = keldysh_action(
            -(g / 2) * bar(b_kp)^2 * b_kp^2; contour=C_kp, basis=KC.ContourPM()
        )
        Σ_kp = self_energy(S_kp, 1:2)
        @test !isempty(Σ_kp[Matsubara])
        @test !isempty(Σ_kp[KC.RightMixing])
        @test !isempty(Σ_kp[KC.LeftMixing])
    end

    @testset "8. Sign conventions (influence_action, QuenchedDisorder, V(x,y)) & Display fixes" begin
        @coords x y
        @kernels V_stat V_ret(retarded=true)
        @qfields ψ::Fermion V_imp::KC.QuenchedDisorder
        @params u_imp::Real

        # 8a. 2-arg bilocal kernel V(x, y) splits into 2-site KernelEdge (no leaked coord KernelAtom)
        S_2arg = keldysh_action(-V_stat(x, y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        Σ_2arg = self_energy(S_2arg, 1; target=ψ)
        @test !isempty(Σ_2arg[Retarded])
        for w in values(Σ_2arg[Retarded].terms)
            for (fk, _) in w.terms
                @test isempty(fk.kernels)
            end
        end

        # 8b. QuenchedDisorder Born self-energy has real u_imp^2 weight (no spurious dynamical i)
        S_imp = keldysh_action(-u_imp * V_imp * bar(ψ) * ψ)
        Σ_imp = self_energy(S_imp, 2; target=ψ)
        for w in values(Σ_imp[Retarded].terms)
            for (_, c) in w.terms
                val = KC.ExactScalars.evaluate(ComplexF64, c, Dict(:u_imp => 1.0))
                @test isapprox(imag(val), 0.0; atol=1e-12)
                @test abs(real(val)) > 0.0
            end
        end

        # 8c. influence_action matches keldysh_action sign in instantaneous limit (no hidden -1)
        S_inf = influence_action(V_ret(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        S_loc = keldysh_action(V_stat(x - y) * bar(ψ(x)) * ψ(x) * bar(ψ(y)) * ψ(y))
        # Both carry positive +1 coefficient on O_q O_cl (same sign!)
        Σ_inf = self_energy(S_inf, 1; target=ψ)[Retarded]
        Σ_loc = self_energy(S_loc, 1; target=ψ)[Retarded]
        c_inf = [
            KC.ExactScalars.evaluate(ComplexF64, c) for w in values(Σ_inf.terms) for
            (_, c) in w.terms
        ]
        c_loc = [
            KC.ExactScalars.evaluate(ComplexF64, c) for w in values(Σ_loc.terms) for
            (_, c) in w.terms
        ]
        @test any(ci -> any(cl -> isapprox(ci, cl; atol=1e-12), c_loc), c_inf)

        # 8d. Display parenthesizes multi-term scalar weights before * δ(e1,e2)
        @dims N
        @indices a b::KC.Orthogonal(N)
        @params u::Real
        @qfields ϕ::RealBoson
        S_on = keldysh_action(-(u / 8) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))
        Σ_on = self_energy(S_on, 1)[Retarded]
        s_plain = repr(MIME"text/plain"(), Σ_on)
        @test occursin("(", s_plain) && occursin(") * δ", s_plain)

        # 8e. Trotter regularization tags render distinctly on Lindblad diagrams
        @params γ::Real
        @qfields a_l::Boson
        l_plain = KC.render(twopi_action(lindblad_action(a_l^2 => γ), 1), KC.Plain)
        @test occursin("[+]", l_plain) || occursin("[-]", l_plain)
    end

    @testset "9. P0 API Correctness & Semantic Regressions" begin
        # 9a. substitute & simplify on NambuSelfEnergy
        @qfields b_n::Boson
        @params g_n::Real λ_n::Real
        S_nambu = keldysh_action(-(g_n / 4) * bar(b_n)^2 * b_n^2)
        Γ_nambu = twopi_action(S_nambu, 1; rule=PropagatorRule(; anomalous=true))
        Σ_nambu = nambu_self_energy(Γ_nambu, b_n)
        Σ_nambu_sub = substitute(Σ_nambu, Dict(g_n => λ_n))
        @test Σ_nambu_sub isa KC.NambuSelfEnergy
        @test simplify(Σ_nambu_sub) isa KC.NambuSelfEnergy

        # 9b. The Nambu Dyson expansion refuses until it has hole lines
        W_nambu = dyson_resum(b_n, Σ_nambu)
        @test_throws ArgumentError dyson_expand(W_nambu; max_order=2)

        # 9c. MetricKind.Euclidean matches default signature=nothing sign
        A_def = WignerJet(1.0, (2.0,), (0.0,))
        B_def = WignerJet(1.0, (0.0,), (3.0,))
        A_can = WignerJet(1.0, (2.0,), (0.0,); signature=KC.MetricKind.Euclidean)
        B_can = WignerJet(1.0, (0.0,), (3.0,); signature=KC.MetricKind.Euclidean)
        @test isapprox(moyal_star(A_def, B_def), moyal_star(A_can, B_can); atol=1e-12)

        # 9d. compile(::CollisionKernel) respects MomentumGrid.measure_factor (radial_momentum_grid)
        @qfields b_rad::Boson
        @params g_rad::Real
        S_rad = keldysh_action(-(g_rad / 4) * bar(b_rad)^2 * b_rad^2)
        Σ_rad = self_energy(S_rad, 2; target=b_rad)
        C_rad = KC.kinetic_kernel(Σ_rad)
        g_rad_1 = KC.radial_momentum_grid(collect(range(0.5, 2.5; length=6)); dim=3)
        g_rad_unit = MomentumGrid(g_rad_1.points, g_rad_1.weights)
        f_rad_w = KC.compile_kernel(
            C_rad; grid=g_rad_1, dispersion=p -> p^2, params=(g_rad=0.5,)
        )
        f_rad_u = KC.compile_kernel(
            C_rad; grid=g_rad_unit, dispersion=p -> p^2, params=(g_rad=0.5,)
        )
        n_test = [0.2 + 0.1 * i for i in 1:6]
        @test !isapprox(f_rad_w(n_test), f_rad_u(n_test); rtol=1e-6)

        # 9e. spectral=KC.StrictQuasiparticle works on disorder & nonlocal; compile(::NonlocalCollisionKernel) accepts D= and errors without evaluator
        @qfields ψ_dis::Fermion V_dis::KC.QuenchedDisorder
        @params u_dis::Real
        S_dis = keldysh_action(-u_dis * V_dis * bar(ψ_dis) * ψ_dis)
        Σ_dis = self_energy(S_dis, 2; target=ψ_dis)
        C_dis = KC.kinetic_kernel(Σ_dis; spectral=KC.StrictQuasiparticle)
        @test C_dis isa KC.CollisionKernel
        @coords x_nl y_nl
        @kernels V_nl
        S_nl = keldysh_action(
            -V_nl(x_nl - y_nl) *
            bar(b_rad(x_nl)) *
            b_rad(x_nl) *
            bar(b_rad(y_nl)) *
            b_rad(y_nl),
        )
        Σ_nl = self_energy(S_nl, 2; target=b_rad)
        C_nl = KC.kinetic_kernel(Σ_nl; spectral=KC.StrictQuasiparticle, pinch=RegularPinch)
        @test C_nl isa KC.NonlocalCollisionKernel
        @test_throws ArgumentError KC.compile_kernel(
            C_nl; grid=MomentumGrid([0.5, 1.0]; weights=[0.5, 0.5]), dispersion=p -> p^2
        )
        f_nl = KC.compile_kernel(
            C_nl;
            grid=MomentumGrid([0.5, 1.0]; weights=[0.5, 0.5]),
            dispersion=p -> p^2,
            D=q -> 1.0 / (1.0 + q[1]^2),
        )
        @test all(isfinite, f_nl([0.3, 0.6]))

        # 9f. collision_kernel rejects parameterized AbstractSpectralModel instances
        @test_throws ArgumentError KC.kinetic_kernel(Σ_rad; spectral=Lorentzian(1.0, 0.2))

        # 9g. substitute(Σ, Retarded => fn, ...) works with component Type keys
        Σ_r_sub = substitute(
            Σ_rad[Retarded],
            Retarded => ((ω, p) -> KC.Symbolics.variable(:gr)),
            Advanced => ((ω, p) -> KC.Symbolics.variable(:ga)),
            Keldysh => ((ω, p) -> KC.Symbolics.variable(:gk)),
        )
        @test !iszero(Σ_r_sub)

        # 9h. substitute(Σ, ::FDTAnsatz) checks species, applies momentum weight, rejects multi-component
        @qfields b_a::Boson b_b::Boson
        @params g_ab::Real
        S_ab = keldysh_action(-g_ab * bar(b_a) * b_a * bar(b_b) * b_b)
        Σ_ab = self_energy(S_ab, 2; target=b_a)
        ans_a = KC.fdt_ansatz(b_a; β=1.0, dispersion=p -> p^2, Γ=0.1)
        ans_b = KC.fdt_ansatz(b_b; β=1.0, dispersion=p -> 2 * p^2, Γ=0.2)
        ans_b2 = KC.fdt_ansatz(b_b; β=2.0, dispersion=p -> 4 * p^2, Γ=0.2)
        @test_throws ArgumentError substitute(Σ_ab, ans_a, ans_b)
        @test_throws ArgumentError substitute(Σ_ab[Retarded], ans_a)
        sub_ab = substitute(Σ_ab[Retarded], ans_a, ans_b)
        sub_ab2 = substitute(Σ_ab[Retarded], ans_a, ans_b2)
        @test !iszero(sub_ab)
        @test !isequal(sub_ab, sub_ab2)

        # 9i. Larkin-Ovchinnikov fermionic integer indexing & bosonic cross-rejection
        @qfields ψ_lo::Fermion ϕ_lo::RealBoson
        @test ψ_lo[1] isa KC.Field{Fermion}
        @test ψ_lo[2] isa KC.Field{Fermion}
        @test bar(ψ_lo)[1] isa KC.FieldAtom
        @test bar(ψ_lo)[2] isa KC.FieldAtom
        @test_throws ArgumentError ψ_lo[Classical]
        @test_throws ArgumentError ψ_lo[Quantum]
        @test_throws ArgumentError bar(ψ_lo)[Classical]
        @test_throws ArgumentError ϕ_lo[1]
        @test_throws ArgumentError ϕ_lo[2]
        @test_throws ArgumentError ψ_lo[1, 2]

        # 9j. Base.length(e::QExpr) matches lastindex(e)
        e_len = ϕ_lo[Classical] + 2 * ϕ_lo[Quantum]
        @test length(e_len) == lastindex(e_len) == 2

        # 9k. covariant_partial: SUNGenerator uses AdjointSpace, fresh dummy indices, QExpr Leibniz
        @dims N_sun
        @indices i_sun::KC.FundamentalSpace(N_sun) μ_sun::KC.LorentzSpace(4)
        @qfields q_sun::Fermion A_sun::RealBoson
        @params g_sun::Real
        D_q = KC.covariant_partial(
            q_sun[i_sun], μ_sun, A_sun; coupling=g_sun, generator=KC.SUNGenerator
        )
        @test D_q isa KC.QExpr
        @test length(D_q) == 2
        D_sum = KC.covariant_partial(
            q_sun[i_sun] + 2 * q_sun[i_sun],
            μ_sun,
            A_sun;
            coupling=g_sun,
            generator=KC.SUNGenerator,
        )
        @test D_sum isa KC.QExpr

        # 9l. Custom AbstractFieldKind preserves traits through field_spec & Grassmann disorder is antisymmetric
        @qfields cb::_P0CustomBosonKind gd::_P0GrassmannDisorderKind
        fs_cb = KC.field_spec(KC.field_atom(cb))
        fs_gd = KC.field_spec(KC.field_atom(gd))
        @test KC.exchange_statistics(fs_cb.family) == KC.CommutingExchange()
        @test KC.causal_structure(fs_gd.family) == KC.StaticDisorderCausal()
        @test KC.exchange_statistics(fs_gd.family) == KC.GrassmannExchange()
        ps_gd = KC.propagator_spec(
            PropagatorRule(), fs_gd, fs_gd, KeldyshContour(), SymmetricRAK()
        )
        @test ps_gd !== nothing && !ps_gd.is_symmetric
        # PopovFedotov (TwistedKMS) rejected by bosonic/fermionic KMS helpers
        @qfields pf_f::KC.PopovFedotov
        S_pf = keldysh_action(-g_rad * bar(pf_f)^2 * pf_f^2)
        Σ_pf = self_energy(S_pf, 2; target=pf_f)
        @test_throws ArgumentError KC.kinetic_kernel(Σ_pf)
    end

    @testset "10. PR 7 Composability, Kwargs & Equality Regressions" begin
        @qfields b_p7::Boson ψ_b::Fermion
        @cfields φ_p7
        @params g_p7::Real γ_p7::Real
        @coords x_p7 y_p7
        @kernels V_p7 V_bs(retarded=true)

        S_p7 = keldysh_action(-(g_p7 / 2) * bar(b_p7)^2 * b_p7^2)
        Σ_p7 = self_energy(S_p7, 1:2)

        # 10a. Structural == and hash on InvariantReport, InvariantCheckResult,
        # WignerGradientExpansion, NonlocalCollisionKernel, NonlocalCollisionTerm,
        # and MultiSectorFiniteWidthCollision
        rep1 = check_invariants(Σ_p7)
        rep2 = check_invariants(Σ_p7)
        @test rep1 isa KC.InvariantReport
        @test rep1 == rep2 && hash(rep1) == hash(rep2)
        @test rep1[1] isa KC.InvariantCheckResult
        @test rep1[1] == rep2[1] && hash(rep1[1]) == hash(rep2[1])

        Σ_w1_p7 = wigner_transform(Σ_p7; gradient_order=Val(1))
        wge1 = KC.wigner_gradient_expand(Σ_w1_p7)
        wge2 = KC.wigner_gradient_expand(Σ_w1_p7)
        @test wge1 isa KC.WignerGradientExpansion
        @test wge1 == wge2 && hash(wge1) == hash(wge2)

        S_nl_p7 = keldysh_action(
            -V_p7(x_p7 - y_p7) * bar(b_p7(x_p7)) * b_p7(x_p7) * bar(b_p7(y_p7)) * b_p7(y_p7)
        )
        Σ_nl_p7 = self_energy(S_nl_p7, 2; target=b_p7)
        C_nl_1 = KC.kinetic_kernel(
            Σ_nl_p7; spectral=KC.StrictQuasiparticle, pinch=RegularPinch
        )
        C_nl_2 = KC.kinetic_kernel(
            Σ_nl_p7; spectral=KC.StrictQuasiparticle, pinch=RegularPinch
        )
        @test C_nl_1 isa KC.NonlocalCollisionKernel
        @test C_nl_1 == C_nl_2 && hash(C_nl_1) == hash(C_nl_2)
        @test !isempty(C_nl_1.terms)
        @test C_nl_1.terms[1] isa KC.NonlocalCollisionTerm
        @test C_nl_1.terms[1] == C_nl_2.terms[1] &&
            hash(C_nl_1.terms[1]) == hash(C_nl_2.terms[1])

        S_mix_p7 = keldysh_action(
            -(g_p7 / 2) * bar(b_p7)^2 * b_p7^2; jump_ops=[b_p7^2 => γ_p7]
        )
        mfw_1 = KC.kinetic_kernel(S_mix_p7, 1; spectral=Lorentzian)
        mfw_2 = KC.kinetic_kernel(S_mix_p7, 1; spectral=Lorentzian)
        @test mfw_1 isa KC.MultiSectorFiniteWidthCollision
        @test mfw_1 == mfw_2 && hash(mfw_1) == hash(mfw_2)

        # 10b. Action indexing and linear algebra: A[2], iszero(A - A), A + A, -A
        S_sh = shift(S_p7, b_p7 => φ_p7)
        A_p7 = S_sh
        @test A_p7[2] == KC.sector(A_p7, 2)
        @test !iszero(A_p7[2])
        @test iszero(A_p7 - A_p7)
        @test A_p7 + A_p7 == 2 * S_sh
        @test -A_p7 == KC.map_coefficients(-, S_sh)
        @test iszero(A_p7 + (-A_p7))

        # 10c. NambuSelfEnergy algebra, change_basis, fourier_transform, wigner_transform
        Γ_n = twopi_action(S_p7, 1; rule=PropagatorRule(; anomalous=true))
        Σ_n = nambu_self_energy(Γ_n, b_p7)
        @test iszero(Σ_n - Σ_n)
        @test Σ_n + Σ_n isa KC.NambuSelfEnergy
        @test iszero((Σ_n + Σ_n) - Σ_n - Σ_n)
        @test iszero(Σ_n + (-Σ_n))
        Σ_n_asym = change_basis(Σ_n, AsymmetricRAK)
        @test Σ_n_asym isa KC.NambuSelfEnergy
        @test change_basis(Σ_n_asym, SymmetricRAK) == Σ_n
        Γ_n_coord = twopi_action(
            S_p7, 1; rule=PropagatorRule(; anomalous=true), representation=KC.CoordinateRep
        )
        Σ_n_coord = nambu_self_energy(Γ_n_coord, b_p7)
        Σ_n_ft = fourier_transform(Σ_n_coord)
        @test Σ_n_ft isa KC.NambuSelfEnergy{KC.MomentumRep}
        @test Σ_n_ft == Σ_n
        Σ_n_wig = wigner_transform(Σ_n)
        @test Σ_n_wig isa KC.NambuSelfEnergy{KC.WignerRep{0}}

        # 10d. render(..., KC.LaTeX) and render(..., KC.Typst) on all 10 PR 7 display targets
        Γ2_sh = twopi_action(S_sh, 1; rule=PropagatorRule(; anomalous=true))
        eom_2pi = one_point_eom(S_sh, Γ2_sh, φ_p7)
        @test eom_2pi isa KC.OnePointEOM
        Π_bs = bubble(b_p7, b_p7; channel=KC.ChannelKind.ParticleHole)
        bs_res = KC.bethe_salpeter_resum(
            V_bs, Π_bs; channel=KC.ChannelKind.ParticleHole, name=:Γ_bs_p7
        )
        @test bs_res isa KC.BetheSalpeterResummation
        W_n = dyson_resum(b_p7, Σ_n)
        @test W_n isa KC.NambuResummedPropagator
        fw_p7 = KC.kinetic_kernel(lindblad_action(b_p7^2 => γ_p7), 1; spectral=Lorentzian)
        @test fw_p7 isa KC.FiniteWidthFrequencyCollision
        rfc_p7 = KC.kinetic_kernel(self_energy(S_p7, 2); pinch=AllPinch())
        @test rfc_p7 isa KC.ReducedFrequencyCollision

        for obj in (eom_2pi, bs_res, W_n, C_nl_1, fw_p7, mfw_1, rfc_p7, rep1, rep1[1])
            r_tex = render(obj, KC.LaTeX)
            r_typ = render(obj, KC.Typst)
            @test r_tex isa String
            @test r_typ isa String
            @test !isempty(String(r_tex))
            @test !isempty(String(r_typ))
        end

        # 10e. SciML (du, u, p, t) and (u, p) call methods on CompiledNonlocalCollision
        # and CompiledFiniteWidthCollision
        grid_p7 = MomentumGrid([0.5, 1.0]; weights=[0.5, 0.5])
        u_p7 = [0.3, 0.6]

        f_nl_p7 = KC.compile_kernel(
            C_nl_1; grid=grid_p7, dispersion=p -> p^2, V=q -> 1.0 / (1.0 + q^2)
        )
        @test f_nl_p7 isa KC.CompiledNonlocalCollision
        du_nl_ref = f_nl_p7(u_p7)
        @test f_nl_p7(u_p7, nothing) == du_nl_ref
        @test f_nl_p7(u_p7, NamedTuple()) == du_nl_ref
        du_nl_buf = similar(u_p7)
        @test f_nl_p7(du_nl_buf, u_p7, nothing, 0.0) === du_nl_buf
        @test du_nl_buf == du_nl_ref

        f_fw_p7 = KC.compile_kernel(
            KC.kinetic_kernel(lindblad_action(b_p7 => γ_p7), 1; spectral=Lorentzian);
            grid=grid_p7,
            model=Lorentzian(1.0, 0.25),
            params=(γ_p7=0.4,),
        )
        @test f_fw_p7 isa KC.CompiledFiniteWidthCollision
        du_fw_ref = f_fw_p7(u_p7)
        @test f_fw_p7(u_p7, nothing) == du_fw_ref
        @test f_fw_p7(u_p7, (γ_p7=0.4,)) == du_fw_ref
        @test isapprox(f_fw_p7(u_p7, (γ_p7=0.8,)), 2.0 .* du_fw_ref; rtol=1e-12)
        du_fw_buf = similar(u_p7)
        @test f_fw_p7(du_fw_buf, u_p7, (γ_p7=0.8,), 0.0) === du_fw_buf
        @test isapprox(du_fw_buf, 2.0 .* du_fw_ref; rtol=1e-12)

        # 10f. KC.emit_code on a LineRole.Full 2PI self-energy diagram
        Σ_full = self_energy(twopi_action(S_p7, 2), Propagator(b_p7))
        @test any(
            any(e -> e.spec.role === KC.LineRole.Full, k.graph.edges) for
            (k, _) in Σ_full.terms
        )
        code_full = KC.emit_code(Σ_full)
        @test code_full isa String && !isempty(code_full)
        @test occursin("function eval_self_energy", code_full)

        # 10g. vary === KC.δ and nameof(vary) === :vary
        @test vary === KC.δ
        @test nameof(vary) === :vary

        # 10h. bubble(J1, J2) on unbranched composite QExpr currents
        J1 = bar(ψ_b) * ψ_b
        J2 = bar(ψ_b) * ψ_b
        Π_j = bubble(J1, J2)
        @test !isempty(Π_j[Retarded])
        @test !isempty(Π_j[Advanced])
        @test !isempty(Π_j[Keldysh])

        # 10i. KC.msrj_action binds unbranched fields to the classical component
        @params r_m::Real u_m::Real D_n::Real
        @qfields φ_m::KC.MSRJField
        S_msr_default = KC.msrj_action(-(r_m * φ_m + u_m * φ_m^3), D_n; field=φ_m)
        S_msr_explicit = KC.msrj_action(
            -(r_m * φ_m[Classical] + u_m * φ_m[Classical]^3), D_n; field=φ_m
        )
        @test S_msr_default == S_msr_explicit

        # 10j. one_point_eom on a ContourPM action matches rotated DefaultBasis
        S_pm = shift(
            keldysh_action(-(g_p7 / 2) * bar(b_p7)^2 * b_p7^2; basis=KC.ContourPM),
            b_p7 => φ_p7,
        )
        S_def = shift(
            keldysh_action(-(g_p7 / 2) * bar(b_p7)^2 * b_p7^2; basis=KC.DefaultBasis),
            b_p7 => φ_p7,
        )
        @test one_point_eom(S_pm, φ_p7) == one_point_eom(S_def, φ_p7)
        @test !iszero(one_point_eom(S_pm, φ_p7))

        # 10k. @indices a_adj::Adjoint(N_adj) creates an AdjointSpace(N_adj) index
        @dims N_adj
        @indices a_adj::Adjoint(N_adj)
        @test a_adj.space == KC.AdjointSpace(N_adj)

        # 10l. dyson_expand(W) default max_order=1 and positional KC.compile_kernel(C, grid; dispersion=...)
        @test dyson_expand(bs_res) == dyson_expand(bs_res; max_order=1)
        W_scalar = dyson_resum(b_p7, self_energy(S_p7, 1))
        @test dyson_expand(W_scalar) == dyson_expand(W_scalar; max_order=1)

        C_pos = KC.kinetic_kernel(S_p7, 2)
        f_pos = KC.compile_kernel(C_pos, grid_p7; dispersion=p -> p^2, params=(g_p7=0.5,))
        f_kw = KC.compile_kernel(
            C_pos; grid=grid_p7, dispersion=p -> p^2, params=(g_p7=0.5,)
        )
        @test f_pos(u_p7) == f_kw(u_p7)
    end
end

@testset "Variation, equal-time lines and derivative signs" begin
    @params g::Real γ::Real m::Real v::Real D::Real
    @qfields ψ::Boson c::Fermion h::KC.MSRJField y::RealBoson z::RealBoson

    # Derivative and time-shifted atoms take part in the variation.
    S_kin = keldysh_action(
        im * bar(ψ) * partial(ψ, :t) - (1 / 2m) * bar(partial(ψ, :x)) * partial(ψ, :x)
    )
    @test iszero(
        vary(S_kin, bar(ψ[Quantum])) -
        (im * partial(ψ[Classical], :t) + (1 / 2m) * partial(ψ[Classical], :x, 2)),
    )
    @test iszero(
        vary(S_kin, ψ[Classical]) -
        (-im * partial(bar(ψ[Quantum]), :t) + (1 / 2m) * partial(bar(ψ[Quantum]), :x, 2)),
    )
    S_loss = lindblad_action(ψ => γ)
    @test iszero(vary(S_loss, ψ[Classical]) - (im * γ / 2) * bar(ψ[Quantum]))
    @test iszero(
        vary(S_loss, bar(ψ[Quantum])) - (im * γ / 2 * ψ[Classical] + im * γ * ψ[Quantum])
    )

    # Multiplicative noise needs a calculus. Stratonovich adds the drift D'(h)/4.
    F = (g / 2) * partial(h, :x)^2
    @test_throws ArgumentError KC.msrj_action(F, 2D * h^2; field=h)
    @test KC.msrj_action(F, 2D * h^2; field=h, calculus=KC.Stratonovich) ==
        KC.msrj_action(F + D * h, 2D * h^2; field=h, calculus=KC.Ito)

    # Dephasing L = n: Σᴿ = -iγ/2, whatever the occupation. An equal-time Gᴿ is -i.
    line(::KC.Retarded, _, _) = -1.0im
    line(::KC.Advanced, _, _) = 1.0im
    line(::KC.Keldysh, _, _) = -0.7im
    value(Σ) = KC.evaluate(Σ, [0.0, 0.0]; G=line, params=(γ=1.0,))
    for f in (ψ, c)
        Σ = self_energy(lindblad_action(bar(f) * f => γ), 1)
        @test value(Σ[Retarded]).R ≈ -0.5im
        @test value(Σ[Advanced]).A ≈ 0.5im
        @test value(Σ[Keldysh]).K ≈ -0.7im
    end
    # The equal-time line is the exact commutator: Σᴿ = iγ + γGᴷ, and nothing else.
    @test length(self_energy(lindblad_action(ψ^2 => γ), 1)[Retarded]) == 2
    # Two-body loss: Σᴿ = -2iγn with iGᴷ = 1 + 2n, which is zero in vacuum.
    @test value(self_energy(lindblad_action(ψ^2 => γ), 1)[Retarded]).R ≈ 1.0im - 0.7im
    # The equal-time Gᴿ and Gᴬ of a Hermitian interaction cancel.
    @test length(self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 1)[Retarded]) == 1

    # Σ of a total derivative vanishes.
    S_total =
        v * partial(bar(ψ[Quantum]), :x) * ψ[Classical] +
        v * bar(ψ[Quantum]) * partial(ψ[Classical], :x)
    S_vertex = KC.one_body_vertices(KC.split_action(S_total))
    @test isempty(self_energy(S_vertex, 1)[Retarded])

    # A mixed line ⟨y z⟩ reaches the callback as an ordered pair.
    Σ_mixed = self_energy(
        keldysh_action(-g * y^2 * z), 2; target=y, rule=PropagatorRule(; mixing=true)
    )
    seen = Set{Any}()
    record(comp, line, p) = (push!(seen, line); 1.0 + 0.0im)
    KC.evaluate(Σ_mixed[Retarded], [0.0, 0.0]; G=record, params=(g=1.0,))
    @test KC.Line(y, z; role=KC.LineRole.Bare, name=first(seen).name) in seen ||
        KC.Line(z, y; role=KC.LineRole.Bare, name=first(seen).name) in seen

    # Consumers without a value for anomalous or mixed lines refuse them.
    ansatz = KC.fdt_ansatz(y; dispersion=k -> k^2, β=1.0, Γ=0.1)
    @test_throws ArgumentError substitute(Σ_mixed, ansatz)

    # A finite-width kernel with unevaluated terms does not compile silently.
    fw = KC.kinetic_kernel(
        keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 2; spectral=Lorentzian
    )
    @test_throws ArgumentError KC.compile_kernel(
        fw;
        grid=MomentumGrid([0.5, 1.0]; weights=[0.5, 0.5]),
        model=Lorentzian(1.0, 0.25),
        params=(g=0.5,),
    )
end

@testset "Quadratic terms belong to the free action" begin
    @qfields a::Boson b::Boson
    @params ε::Real U::Real κ::Real J::Real f::Real
    kinetic = im * bar(a) * partial(a, :t) + im * bar(b) * partial(b, :t)
    hopping = -J * (bar(a) * b + bar(b) * a)
    line(::KC.Retarded, _, _) = 2.0 - 1.0im
    line(::KC.Advanced, _, _) = 2.0 + 1.0im
    line(::KC.Keldysh, _, _) = -3.0im
    params = (ε=1.0, U=1.0, κ=0.4, J=0.5)
    value(Σ) = KC.evaluate(Σ, zeros(1 + maximum(KC.loop_order, Σ)); G=line, params)

    # Integrating out the bath gives Σ = J² G₀[b]; the loss of b is inside G₀[b].
    bath = keldysh_action(kinetic; interaction=hopping, jump_ops=[b => κ])
    Σ = self_energy(bath, 2; target=a)
    @test value(Σ[Retarded]).R ≈ 0.25 * (2.0 - 1.0im)
    @test value(Σ[Keldysh]).K ≈ 0.25 * -3.0im

    # One-body terms of S₀ give no vertex, and one-body loss enters a kernel once.
    quadratic = keldysh_action(kinetic - ε * bar(a) * a; jump_ops=[a => κ])
    @test isempty(self_energy(quadratic, 1; target=a))
    @test KC.kinetic_kernel(quadratic, 1; target=a).terms ==
        KC.kinetic_kernel(lindblad_action(a => κ), 1).terms

    # Normal ordering removes the vacuum part of the Hartree shift: U(2n + 1) → 2Un.
    H = -(U / 2) * bar(a)^2 * a^2
    weyl = value(self_energy(keldysh_action(H), 1)[Retarded]).R
    normal = value(self_energy(keldysh_action(H; ordering=KC.NormalOrdered), 1)[Retarded]).R
    @test weyl ≈ 3.0
    @test normal ≈ 2.0

    # A drive shifts the field first.
    driven = keldysh_action(kinetic + H + f * (a + bar(a)))
    @test_throws ArgumentError self_energy(driven, 1; target=a)
end
