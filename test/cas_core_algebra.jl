using Test
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction:
    ExactScalar,
    One,
    Two,
    MomVec,
    MomDot,
    dual,
    covariant_partial,
    Ghost,
    PopovFedotov,
    MSRField,
    QuenchedDisorder,
    LarkinOvchinnikov,
    ContourPM,
    RightMixing,
    LeftMixing,
    Orthogonal,
    FundamentalSpace,
    AdjointSpace,
    LorentzSpace,
    SpinorSpace,
    Delta,
    Metric,
    up,
    down,
    split_action,
    coeff,
    sector,
    rewrite,
    keldysh_op,
    is_keldysh_real,
    is_keldysh_causal,
    collect_terms,
    filter_terms,
    series,
    integrate_by_parts,
    canonicalize_indices,
    large_n_order,
    Unitary,
    BilocalKernel,
    FieldFamily,
    Field,
    KeldyshContour,
    KonstantinovPerelContour,
    SymmetricRAK,
    AsymmetricRAK,
    shift,
    contract_tensors,
    ContourGrid
using TermInterface
using SymbolicUtils

# External custom tensor (zero edits to core!) for 3-hook contraction testing
struct TestDiracGamma <: KC.AbstractTensor
    lorentz::KC.SymIndex
    row::KC.SymIndex
    col::KC.SymIndex
end

KC.tensor_indices(g::TestDiracGamma) = KC.SymIndex[g.lorentz, g.row, g.col]
KC.relabel_indices(g::TestDiracGamma, f) = TestDiracGamma(f(g.lorentz), f(g.row), f(g.col))

function KC.contract_custom_atom(
    ::Val{:TestDiracGamma}, a::KC.TensorAtom, ctx::KC.ContractionContext
)
    # Tr(γ^μ) = 0
    if KC.same_index_label(a.indices[2], a.indices[3]) &&
        KC._is_contracted_label(a.indices[2], ctx.contracted)
        return zero(KC.TensorExpr)
    end
    return nothing
end

function KC.contract_custom_cluster(
    ::Val{:TestDiracGamma},
    atoms::AbstractVector{KC.TensorAtom},
    ::Symbol,
    ctx::KC.ContractionContext,
)
    # Find closed spinor trace cycles of length 2 or 4
    n = length(atoms)
    n in (2, 4) || return nothing
    # Order atoms into a closed spinor chain: a[k].col == a[k+1].row
    ordered = KC.TensorAtom[atoms[1]]
    used = falses(n)
    used[1] = true
    for _ in 2:n
        cur_col = ordered[end].indices[3]
        found = 0
        for j in 1:n
            used[j] && continue
            if KC.same_index_label(cur_col, atoms[j].indices[2]) &&
                KC._is_contracted_label(cur_col, ctx.contracted)
                found = j
                break
            end
        end
        found == 0 && return nothing
        used[found] = true
        push!(ordered, atoms[found])
    end
    # Verify cycle closure
    KC.same_index_label(ordered[end].indices[3], ordered[1].indices[2]) &&
    KC._is_contracted_label(ordered[1].indices[2], ctx.contracted) || return nothing

    ds = KC.space_dim(ordered[1].indices[2].space)
    if n == 2
        μ, ν = ordered[1].indices[1], ordered[2].indices[1]
        return ds * Metric(μ, ν)
    elseif n == 4
        μ, ρ, ν, σ = (
            ordered[1].indices[1],
            ordered[2].indices[1],
            ordered[3].indices[1],
            ordered[4].indices[1],
        )
        return ds * (
            Metric(μ, ρ) * Metric(ν, σ) - Metric(μ, ν) * Metric(ρ, σ) +
            Metric(μ, σ) * Metric(ρ, ν)
        )
    end
    return nothing
end

# External 20-line 2-fold OTOC contour (zero edits to core!)
struct TestOTOCContour{K} <: KC.AbstractContour end

function KC.branches(::TestOTOCContour{K}) where {K}
    return ntuple(2K) do i
        fold = (i + 1) ÷ 2
        slot = isodd(i) ? 1 : -1
        return KC.BranchId(KC.BranchKind.Contour, fold, slot)
    end
end
function KC.branch_sign(::TestOTOCContour, b::KC.BranchId)
    return b.slot > 0 ? one(KC.ExactNum) : -one(KC.ExactNum)
end
KC.is_imaginary(::TestOTOCContour, ::KC.BranchId) = false
KC.default_basis(::TestOTOCContour) = SymmetricRAK()
KC.block_components(::TestOTOCContour{K}) where {K} = ntuple(i -> Symbol(:fold_, i), 2K)

@testset "Phase 1: Frontier Core Weight Ring, Open Protocols & QExpr CAS" begin
    @testset "ExactNum, AD-safe scalar_value, DimPoly over ExactNum & d => 4 - 2ε" begin
        @dims d N
        @params ε

        @test KC.scalar_value(Float64, KC.SQRT2) ≈ sqrt(2.0)
        @test KC.scalar_value(BigFloat, KC.SQRT2) ≈ sqrt(BigFloat(2))
        @test KC.scalar_value(ComplexF64, KC.INV_SQRT2 * im) ≈ im / sqrt(2.0)

        # ExactScalars.ExactScalar powers DimPoly, radicals (√2, √3, √6), phases expim(Ω*t), & d => 4 - 2ε
        s2n = sqrt(2 * N)
        @test s2n * s2n == 2 * N
        @test isequal(
            sqrt(KC.ExactScalar(2)) * sqrt(KC.ExactScalar(3)), sqrt(KC.ExactScalar(6))
        )

        # Exact unit phases for Floquet drives
        @params Ω t
        @qfields ϕ::Boson
        drive = KC.ExactScalars.expim(Ω * t) * bar(ϕ) * ϕ
        @test isequal(KC.ExactScalars.expim(-Ω * t) * drive, KC.qexpr(bar(ϕ) * ϕ))

        # DimPoly substitution d => 4 - 2*ε stays natively in ExactScalars.ExactScalar!
        w = KC.WeightExpr(substitute(d^2 - d, d => 4 - 2 * ε))
        @test w isa KC.WeightExpr
        @test w == KC.WeightExpr(12) - 14 * ε + 4 * ε^2
        @test coeff(w, ε^2) == KC.WeightExpr(4)
        @test w[ε] == -14 * ε
        @test sector(w, 1; vars=(ε,)) + w[ε] + w[ε ^ 2] == w
    end

    @testset "Concrete IndexSpaces, up/down/dual, Metric & MomVec/MomDot" begin
        @dims d N
        lor = LorentzSpace(d)
        fund = FundamentalSpace(N)
        adj = AdjointSpace(N)
        orth = Orthogonal(N)
        spinor = SpinorSpace(4)

        @test KC.space_dim(lor) == d
        @test KC.space_dim(adj) == N^2 - 1
        @test fund.casimir == (N^2 - 1) / (2 * N)
        @test fund.dynkin == KC.DimPoly(1 // 2)
        @test orth.metric === KC.MetricKind.Euclidean
        @test lor.metric === KC.MetricKind.MinkowskiMostlyMinus

        @indices μ ν ρ σ::lor
        @test μ.variance === KC.IndexVariance.Lower
        @test up(μ).variance === KC.IndexVariance.Upper
        @test dual(μ) == up(μ)
        @test dual(up(μ)) == down(μ)
        @test KC.can_contract(up(μ), down(μ))
        @test !KC.can_contract(down(μ), down(μ))

        # Metric trace η^μ_μ = d
        @test contract_tensors(Metric(up(μ), down(μ)), [μ]) == KC.TensorExpr(d)

        # Metric raising + MomVec contraction -> MomDot
        basis = KC.MomentumBasis(2)
        p = KC.basis_momentum(basis, 1)
        q = KC.basis_momentum(basis, 2)
        @test contract_tensors(Metric(up(μ), up(ν)) * p[down(ν)]) == KC.TensorExpr(p[up(μ)])
        @test contract_tensors(p[up(μ)] * q[down(μ)]) == KC.TensorExpr(MomDot(p, q))
    end

    @testset "Open 3-Hook Tensor Contraction: External DiracGamma 2- & 4-Gamma Traces" begin
        @dims d
        lor = LorentzSpace(d)
        sp = SpinorSpace(4)
        @indices μ ν ρ σ::lor
        @indices α β γ δ::sp

        # Single-atom trace Tr(γ^μ) = 0
        @test iszero(contract_tensors(TestDiracGamma(μ, α, α), [α]))

        # 2-gamma trace: Tr(γ^μ γ^ν) = 4 η^{μν}
        tr2 = contract_tensors(TestDiracGamma(μ, α, β) * TestDiracGamma(ν, β, α))
        @test tr2 == 4 * Metric(μ, ν)

        # 4-gamma trace: Tr(γ^μ γ^ρ γ^ν γ^σ) = 4(η^{μρ}η^{νσ} - η^{μν}η^{ρσ} + η^{μσ}η^{ρν})
        tr4 = contract_tensors(
            TestDiracGamma(μ, α, β) *
            TestDiracGamma(ρ, β, γ) *
            TestDiracGamma(ν, γ, δ) *
            TestDiracGamma(σ, δ, α),
        )
        expected =
            4 * (
                Metric(μ, ρ) * Metric(ν, σ) - Metric(μ, ν) * Metric(ρ, σ) +
                Metric(μ, σ) * Metric(ρ, ν)
            )
        @test tr4 == expected

        # Verify contraction inside QExpr directly
        @qfields ψ::Fermion
        q_tr = TestDiracGamma(μ, α, β) * TestDiracGamma(ν, β, α) * bar(ψ) * ψ
        @test contract_tensors(q_tr) == 4 * Metric(μ, ν) * bar(ψ) * ψ
    end

    @testset "Open 6-Method AbstractContour (External OTOCContour{2}), Bases & Auto BasisNormalization" begin
        # Auto-derived BasisNormalization catches AsymmetricRAK factor-of-2!
        n_sym = KC.basis_normalization(KeldyshContour(), SymmetricRAK())
        n_asym = KC.basis_normalization(KeldyshContour(), AsymmetricRAK())
        n_lo = KC.basis_normalization(
            KeldyshContour(), LarkinOvchinnikov(); is_fermion=true
        )
        @test n_sym.sigmak_to_phys == one(KC.ExactNum)
        @test n_lo.sigmak_to_phys == one(KC.ExactNum)
        @test n_asym.gk_scale == KC.exact_scalar(1 // 2)
        @test n_asym.sigmak_to_phys == KC.exact_scalar(2)

        # Exact invertible change_basis round-trips
        @params g γ
        @qfields ϕ::Boson ψ::Fermion
        H_b = (g // 2) * bar(ϕ)^2 * ϕ^2
        S_sym = keldysh_action(-H_b; basis=SymmetricRAK())
        S_asym = keldysh_action(-H_b; basis=AsymmetricRAK())
        @test change_basis(S_sym, AsymmetricRAK()) == S_asym
        @test change_basis(S_asym, SymmetricRAK()) == S_sym
        @test change_basis(change_basis(S_sym, ContourPM()), SymmetricRAK()) == S_sym

        # Keldysh reality & causality on coherent + Lindblad actions
        @test is_keldysh_real(S_sym)
        @test is_keldysh_causal(S_sym)
        S_diss = lindblad_action(ϕ^2 => γ)
        @test is_keldysh_real(S_diss)
        @test is_keldysh_causal(S_diss)
        S_bad = g * bar(ϕ[Classical])^2 * ϕ[Classical]^2
        @test !is_keldysh_causal(S_bad)

        # keldysh_op classical / quantum composite operators
        ρ_cl = keldysh_op(bar(ϕ) * ϕ, Classical; basis=AsymmetricRAK())
        ρ_q = keldysh_op(bar(ϕ) * ϕ, Quantum; basis=AsymmetricRAK())
        @test !iszero(ρ_cl) && !iszero(ρ_q)

        # External 2-fold OTOC contour works natively with keldysh_action & contour_order
        otoc = TestOTOCContour{2}()
        bs = KC.branches(otoc)
        @test length(bs) == 4
        @test KC.contour_order(otoc, bs[1], bs[4]) == -1
        @test KC.contour_order(otoc, bs[3], bs[2]) == 1
        S_otoc = keldysh_action(H_b; contour=otoc, basis=SymmetricRAK())
        @test S_otoc.contour.n_folds == 2
        @test !iszero(S_otoc)
        @test change_basis(
            change_basis(S_otoc, ContourPM(); contour=otoc), SymmetricRAK(); contour=otoc
        ) == S_otoc

        # Konstantinov-Perel contour includes Matsubara branch
        kp = KonstantinovPerelContour(2.0)
        @test length(KC.branches(kp)) == 3
        @test KC.is_imaginary(kp, Matsubara)
        S_kp = keldysh_action(H_b; contour=kp)
        @test S_kp.contour.has_imaginary
    end

    @testset "Orthogonal FieldFamily Traits" begin
        @qfields ϕ::Boson φ::RealBoson ψ::Fermion η::Majorana c::Ghost V::QuenchedDisorder x::MSRField χ::PopovFedotov

        @test KC.exchange_statistics(ϕ) === KC.CommutingExchange()
        @test KC.kms_statistics(ϕ) === KC.PeriodicKMS()
        @test KC.conjugation_structure(φ) === KC.RealConjugation()
        @test KC.exchange_statistics(ψ) === KC.GrassmannExchange()
        @test KC.kms_statistics(ψ) === KC.AntiperiodicKMS()
        @test KC.conjugation_structure(η) === KC.RealConjugation()
        # Faddeev-Popov ghost: Grassmann exchange + Periodic KMS!
        @test KC.exchange_statistics(c) === KC.GrassmannExchange()
        @test KC.kms_statistics(c) === KC.PeriodicKMS()
        # Quenched disorder: Commuting + StaticDisorderCausal + Real
        @test KC.exchange_statistics(V) === KC.CommutingExchange()
        @test KC.causal_structure(V) === KC.StaticDisorderCausal()
        @test KC.conjugation_structure(V) === KC.RealConjugation()
        # MSR & Popov-Fedotov
        @test KC.kms_statistics(x) === KC.ClassicalFDT()
        @test KC.kms_statistics(χ) isa KC.TwistedKMS
    end

    @testset "Indexed Derivatives, Covariant Partial, IBP, split_action & CAS Verbs" begin
        @dims d N
        lor = LorentzSpace(d)
        @indices μ::lor
        @params g γ e
        @qfields ϕ::Boson ψ::Fermion
        @cfields A::Real

        # Indexed derivative & covariant derivative
        dψ = partial(ψ, μ)
        @test KC.indexed_derivatives(dψ) == [μ]
        Dψ = covariant_partial(ψ, μ, A; coupling=e)
        @test Dψ == partial(ψ, μ) - im * e * A[μ] * ψ

        # Integrate by parts (both :x and SymIndex μ)
        expr_x = bar(ϕ) * partial(ϕ, :x)
        @test integrate_by_parts(expr_x, :x; on=ϕ) == -partial(bar(ϕ), :x) * ϕ
        expr_μ = bar(ψ) * partial(ψ, μ)
        @test integrate_by_parts(expr_μ, μ; on=ψ) == -partial(bar(ψ), μ) * ψ

        # split_action -> Action(S_bg, S_lin, S0, S_int)
        @cfields φ
        S_full = shift(keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2), ϕ => φ)
        act = split_action(S_full)
        @test act isa KC.Action
        @test !iszero(act.S_bg) &&
            !iszero(act.S_lin) &&
            !iszero(act.S0) &&
            !iszero(act.S_int)
        @test act.S_bg + act.S_lin + act.S0 + act.S_int == S_full

        # Universal CAS verbs: sector, coeff, series, filter_terms, canonicalize_indices
        S_mix = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2) + lindblad_action(ϕ^2 => γ)
        @test sector(S_mix, g; vars=(g, γ)) == keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)
        @test sector(S_mix, γ; vars=(g, γ)) == lindblad_action(ϕ^2 => γ)
        @test S_mix == S_mix[g] + S_mix[γ]
        @test g * coeff(S_mix, g) == S_mix[g]
        @test series(S_mix, γ, 0) == S_mix[g]

        # Canonicalize dummy indices so δ(a, b)*δ(b, a) == δ(c, d)*δ(d, c)
        @indices a b c d_idx::Orthogonal(N)
        q1 = Delta(a, b) * Delta(b, a) * bar(ϕ) * ϕ
        q2 = Delta(c, d_idx) * Delta(d_idx, c) * bar(ϕ) * ϕ
        @test canonicalize_indices(q1) == canonicalize_indices(q2)
        @test simplify(q1) == N * bar(ϕ) * ϕ
    end

    @testset "Double-Contour influence_action & Retarded BilocalKernel Guards" begin
        @qfields ψ::Fermion
        @coords x y
        V_ret = BilocalKernel(:V; symmetric=true, retarded=true)
        V_stat = BilocalKernel(:V_s; symmetric=true, retarded=false)

        ρ(z) = bar(ψ(z)) * ψ(z)
        # Single-time keldysh_action must reject retarded=true kernel
        @test_throws ArgumentError keldysh_action(-(1 // 2) * V_ret(x - y) * ρ(x) * ρ(y))

        # Double-contour influence_action builds V^R, V^A (= V^R(y-x)), V^K
        S_if = influence_action((1 // 2) * V_ret(x - y) * ρ(x) * ρ(y))
        @test !iszero(S_if)
        comps = Set{KC.KernelComponent.T}()
        for (_, w) in S_if.terms
            for (fk, _) in w.terms
                for k in fk.kernels
                    push!(comps, k.component)
                end
            end
        end
        @test KC.KernelComponent.Retarded in comps
        @test KC.KernelComponent.Keldysh in comps
        # V^A(x - y) was canonicalized into V^R(y - x)!
        @test !(KC.KernelComponent.Advanced in comps)

        # Static-to-dynamic kernel substitution guard
        expr_stat = V_stat(x - y) * ρ(x) * ρ(y)
        @test_throws ArgumentError substitute(expr_stat, V_stat => V_ret)
    end

    @testset "TermInterface v2 & SymbolicUtils Rewriting Extension" begin
        @qfields ϕ::Boson
        @dims N
        @indices a b::Orthogonal(N)

        # Virtual partial call node on Field and FieldAtom
        dϕ = partial(ϕ[Classical], :x)
        @test TermInterface.iscall(dϕ)
        @test TermInterface.operation(dϕ) === partial
        @test TermInterface.arguments(dϕ) == Any[ϕ[Classical], :x]

        dϕ_atom = partial(KC.field_atom(ϕ[Classical]), :x)
        @test TermInterface.iscall(dϕ_atom)
        @test TermInterface.operation(dϕ_atom) === partial
        @test TermInterface.arguments(dϕ_atom) == Any[KC.field_atom(ϕ[Classical]), :x]

        # Flat factor unpacking on QExpr
        e = Delta(a, b) * ϕ[Classical]
        @test TermInterface.iscall(e)
        @test TermInterface.operation(e) === (*)
        @test length(TermInterface.arguments(e)) == 2

        # SymbolicUtils.@rule works seamlessly via TermInterface v2
        r_ibp = @rule partial(~g, ~ax) * (~f) => -partial(~f, ~ax) * (~g)
        rewritten = KC.rewrite(bar(ϕ[Classical]) * partial(ϕ[Classical], :x), r_ibp)
        @test rewritten == KC.qexpr(-partial(bar(ϕ[Classical]), :x) * ϕ[Classical])
    end

    @testset "P0/P1 Regressions: Variational EOM, Influence Reality, Disorder Bases, bar & Block Macros" begin
        # 1. one_point_eom on Gross-Pitaevskii (∂_x^2 φ_c) and Klein-Gordon (-∂_t^2 φ_r + ∂_x^2 φ_r)
        @qfields ψ_gp::Boson ϕ_kg::RealBoson
        @cfields φ_gp φ_r::Real
        @params m_gp::Real g_gp::Real m_kg::Real

        S_gp = keldysh_action(
            -(1 // 2) * (1 / m_gp) * bar(partial(ψ_gp, :x)) * partial(ψ_gp, :x) -
            (g_gp // 2) * bar(ψ_gp)^2 * ψ_gp^2,
        )
        eom_gp = one_point_eom(shift(S_gp, ψ_gp => φ_gp), φ_gp)
        @test !iszero(eom_gp)
        # Expected Euler-Lagrange: (1 / (2 m_gp)) ∂_x^2 φ_gp_c - (g_gp / 2) |φ_gp_c|^2 φ_gp_c
        φ_c = φ_gp[Classical]
        φ_c_bar = bar(φ_c)
        expected_gp = KC.qexpr(
            (1 / (2 * m_gp)) * partial(partial(φ_c, :x), :x) -
            (g_gp // 2) * φ_c_bar * φ_c * φ_c,
        )
        @test eom_gp == expected_gp

        S_kg = keldysh_action(
            (1 // 2) * partial(ϕ_kg, :t)^2 - (1 // 2) * partial(ϕ_kg, :x)^2 -
            (m_kg^2 // 2) * ϕ_kg^2,
        )
        eom_kg = one_point_eom(shift(S_kg, ϕ_kg => φ_r), φ_r)
        @test !iszero(eom_kg)
        φ_rc = φ_r[Classical]
        expected_kg = KC.qexpr(
            -partial(partial(φ_rc, :t), :t) + partial(partial(φ_rc, :x), :x) - m_kg^2 * φ_rc
        )
        @test eom_kg == expected_kg

        # 2. is_keldysh_real(influence_action(...)) == true & QuenchedDisorder across all bases
        @coords x_i y_i
        @kernels V_r(retarded=true)
        @qfields c_i::Fermion V_dis::QuenchedDisorder
        S_inf = influence_action(
            (1 // 2) * V_r(x_i - y_i) * bar(c_i(x_i)) * c_i(x_i) * bar(c_i(y_i)) * c_i(y_i)
        )
        @test is_keldysh_real(S_inf)

        for b_obj in (SymmetricRAK(), AsymmetricRAK(), ContourPM(), KC.DefaultBasis())
            S_dis_b = keldysh_action(-V_dis * bar(c_i) * c_i; basis=b_obj)
            @test !iszero(S_dis_b)
            @test change_basis(change_basis(S_dis_b, ContourPM()), b_obj) == S_dis_b
        end

        # 3. component selectors (Matsubara, RightMixing, LeftMixing) + MethodError/ArgumentError on bogus
        grid_kp = ContourGrid(KonstantinovPerelContour(1.0); nt=4, dt=0.1, nτ=5)
        G_kp = KC.thermal_propagator(grid_kp, Boson; energy=1.0)
        @test KC.component(G_kp, Matsubara) == G_kp.storage.matsubara
        @test KC.component(G_kp, RightMixing) == G_kp.storage.right_mixing
        @test KC.component(G_kp, LeftMixing) == G_kp.storage.left_mixing
        @test_throws MethodError KC.component(G_kp, :not_a_component)
        @test_throws ArgumentError KC.component(G_kp, KC.Formal)

        Σ_kp_sym = self_energy(
            keldysh_action(
                -(g_gp // 2) * bar(ψ_gp)^2 * ψ_gp^2; contour=KonstantinovPerelContour(1.0)
            ),
            1,
        )
        @test KC.component(Σ_kp_sym, Matsubara) == Σ_kp_sym[Matsubara]
        @test KC.component(Σ_kp_sym, RightMixing) == Σ_kp_sym[RightMixing]
        @test KC.component(Σ_kp_sym, LeftMixing) == Σ_kp_sym[LeftMixing]
        @test_throws MethodError KC.component(Σ_kp_sym, :not_a_component)
        @test_throws ArgumentError KC.component(Σ_kp_sym, KC.NormalBlock)

        # 4. sector(A::Action, g)
        @params γ_a::Real
        S_act =
            keldysh_action(bar(ψ_gp) * ψ_gp - (g_gp // 2) * bar(ψ_gp)^2 * ψ_gp^2) +
            lindblad_action(ψ_gp^2 => γ_a)
        A_act = split_action(S_act)
        @test sector(A_act, g_gp; vars=(g_gp, γ_a)) == sector(S_act, g_gp; vars=(g_gp, γ_a))
        @test sector(A_act, γ_a; vars=(g_gp, γ_a)) == sector(S_act, γ_a; vars=(g_gp, γ_a))

        # 5. bar(ϕ) == ϕ for RealBoson and Majorana
        @qfields ϕ_rb::RealBoson η_mj::Majorana
        @test bar(ϕ_rb) == ϕ_rb
        @test bar(η_mj) == η_mj
        @test bar(ϕ_rb[Classical]) == ϕ_rb[Classical]
        @test bar(η_mj[One]) == η_mj[One]

        # 6. Block form (begin ... end) for @cfields, @params, @dims, @coords, @indices, @kernels
        @dims begin
            d_blk
            N_blk
        end
        @params begin
            p_blk1::Real
            p_blk2::Complex
        end
        @coords begin
            x_blk
            y_blk
        end
        @cfields begin
            Φ_blk1
            Φ_blk2::Real
        end
        @indices begin
            i_blk::Orthogonal(N_blk)
            j_blk::Orthogonal(N_blk)
        end
        @kernels begin
            K_blk1
            K_blk2(retarded=true)
        end
        @test d_blk isa ExactScalar && N_blk isa ExactScalar
        @test p_blk1 isa ExactScalar && p_blk2 isa ExactScalar
        @test x_blk isa KC.CoordExpr && y_blk isa KC.CoordExpr
        @test Φ_blk1 isa KC.CFieldFamily && Φ_blk2 isa KC.CFieldFamily
        @test i_blk isa KC.SymIndex && j_blk isa KC.SymIndex
        @test K_blk1 isa BilocalKernel && K_blk2 isa BilocalKernel && K_blk2.retarded
    end
end
