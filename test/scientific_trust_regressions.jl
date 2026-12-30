using Test
using KeldyshContraction
const KC = KeldyshContraction

@testset "PR 1 Scientific Trust & Eager Canonicalization Regressions" begin
    @testset "1. CompiledPlan non-normal edges, elastic frequency & emit_code guards" begin
        @coords x y
        @kernels V_ret(retarded=true)
        @qfields ψ::Fermion V_imp::KC.QuenchedDisorder
        @params u_imp::Real

        # 1a. Quenched disorder elastic frequency routing: D_imp receives ω=0 while G keeps ω_ext
        S_imp = keldysh_action(-u_imp * V_imp * bar(ψ) * ψ)
        Σ_imp = self_energy(S_imp, 2; target=ψ)
        @test_throws ArgumentError compile(
            Σ_imp; G=(comp, fam, p) -> 1.0, component=Retarded
        )
        seen_D_freq = Float64[]
        seen_G_freq = Float64[]
        plan_imp = compile(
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
        @test_throws ArgumentError compile(
            Σ_gw; G=(comp, fam, p) -> 1.0, component=Retarded
        )
        plan_gw = compile(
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
        plan_w1 = compile(
            Σ_w1; G=(c, f, p) -> WignerJet(1.0 + 0.0im, (0.0,), (0.0,)), component=Retarded
        )
        @test_throws ArgumentError KC.emit_code(plan_w1)
    end

    @testset "2. Eager NonPoly radical normalization & fail-loud substitute/simplify" begin
        @params g::Real γ::Real
        @qfields a::Boson

        # 2a. lindblad_action(sqrt(γ) * a^2) eagerly matches lindblad_action(a^2 => γ)
        S_sqrt = lindblad_action(sqrt(γ) * a^2)
        S_pair = lindblad_action(a^2 => γ)
        @test S_sqrt == S_pair
        @test collision_kernel(S_sqrt, 1) == collision_kernel(S_pair, 1)

        # 2b. substitute accepts Dict, Vector{<:Pair}, Pair... across QExpr, Action, DiagramExpr, CollisionKernel
        S = keldysh_action(-(g / 2) * bar(a)^2 * a^2)
        @test substitute(S, Dict(g => 2)) == substitute(S, g => 2)
        @test substitute(S, [g => 2]) == substitute(S, g => 2)
        A = KC.split_action(S)
        @test substitute(A, Dict(g => 2)) == substitute(A, g => 2)
        Σ = self_energy(S, 1)
        @test substitute(Σ, Dict(g => 2)) == substitute(Σ, g => 2)
        @test substitute(Σ, [g => 2]) == substitute(Σ, g => 2)
        @test simplify(Σ) == Σ

        C = collision_kernel(S_pair, 1)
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
        Γ_bcs = twopi_action(S_hub, 1, PropagatorRule(; anomalous_pairs=[(c_up, c_dn)]))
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
            KC.DefaultPropagatorRule(),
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
        Γ_qed = twopi_action(S_qed, 2; propagators=KC.MatrixPropagatorRule(ψ))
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
        C3_reg = collision_kernel(Sg, 3; pinch=RegularPinch())
        for sec in keys(C3_reg.terms)
            supp = KC.frequency_support(sec)
            @test !KC.has_singular_support_pinch(supp)
        end

        # 6b. Cubic Beliaev-Landau has zero imaginary PV sectors
        S3 = keldysh_action(-g3 * (bar(b)^2 * b + bar(b) * b^2))
        C3 = collision_kernel(S3, 2; check_charge=false)
        @test !isempty(C3)
        @test all(poly -> all(p -> iszero(imag(p.second)), poly), values(C3.terms))

        # 6c. Majorana 4-fermion reduces to 1 real sector with zero imaginary PV terms
        @qfields η1::Majorana η2::Majorana η3::Majorana η4::Majorana
        C_maj = collision_kernel(keldysh_action(-g_m * η1 * η2 * η3 * η4), 2; target=η1)
        @test length(C_maj.terms) == 1
        @test all(poly -> all(p -> iszero(imag(p.second)), poly), values(C_maj.terms))

        # 6d. Anomalous F/Fbar and MSRField throw ArgumentError in normal quantum collision_kernel
        Δ_anom = self_energy(twopi_action(Sg, 1; anomalous=true), Anomalous(b))
        @test_throws ArgumentError collision_kernel(Δ_anom)
        Σ_anom2 = self_energy(twopi_action(Sg, 2; anomalous=true), Propagator(b))
        @test_throws ArgumentError collision_kernel(Σ_anom2)
        @qfields φ_msr::KC.MSRField
        S_msr = keldysh_action(-(g / 2) * φ_msr^4)
        @test_throws ArgumentError collision_kernel(S_msr, 2)

        # 6e. project(linearize(...), modes) rejects δ/PV-supported and unparameterized multi-sector kernels
        C_el = collision_kernel(Sg, 2)
        @test_throws ArgumentError project(linearize(C_el, 0.5), (:n => Returns(1.0),))
        @test iszero(project(C_el, KC.NumberMoment()))
        @test iszero(project(C_el, KC.EnergyMoment()))

        @params γ1::Real γ2::Real
        S_loss_mix = lindblad_action(b => γ1) + lindblad_action(b^2 => γ2)
        C_loss_mix = collision_kernel(S_loss_mix, 1)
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
        Σ_kp = self_energy(S_kp, 1:2; contour=C_kp, basis=KC.ContourPM())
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
        Σ_l = self_energy(lindblad_action(a_l^2 => γ), 1)[Retarded]
        l_plain = repr(MIME"text/plain"(), Σ_l)
        @test occursin("[+]", l_plain) || occursin("[-]", l_plain)
    end
end
