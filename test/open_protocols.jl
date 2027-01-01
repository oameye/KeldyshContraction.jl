using Test
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction:
    BackgroundStyle,
    PointwiseBackground,
    MomentumBackground,
    background_style,
    background_value,
    AbstractSpectralModel,
    Lorentzian,
    AbstractContour,
    ContourPM,
    KeldyshContour,
    KonstantinovPerelContour,
    LeftMixing,
    RightMixing,
    ContourBlock,
    contour,
    restrict_contour,
    langreth_product,
    langreth_convolution,
    WignerJet,
    poisson_bracket,
    moyal_star,
    kadanoff_baym_lhs,
    Forward,
    Backward,
    SymmetricRAK,
    AsymmetricRAK,
    contract_tensors,
    RegularPinch,
    evaluate,
    linearize,
    project,
    MomentumGrid,
    ContourGrid,
    render

# Custom distribution struct opting into BackgroundStyle in 2 methods
struct BoseEinsteinDist{T<:Real}
    β::T
    μ::T
    m::T
end
KC.background_style(::Type{<:BoseEinsteinDist}) = MomentumBackground()
function KC.background_value(bg::BoseEinsteinDist, _family, p)
    ε = sum(abs2, p) / (2 * bg.m)
    return inv(exp(bg.β * (ε - bg.μ)) - 1)
end

# Custom spectral models using ONLY exported + public symbols
struct _ShiftedLorentzian <: AbstractSpectralModel
    E::Float64
    Γ::Float64
    Z::Float64
end
function KC.evaluate(m::_ShiftedLorentzian, ω::Real)
    return evaluate(Lorentzian(m.E, m.Γ, m.Z), ω)
end
function KC.evaluate(
    fw::KC.FiniteWidthFrequencyCollision,
    m::_ShiftedLorentzian;
    ω::Union{Nothing,Real}=nothing,
)
    return evaluate(fw, Lorentzian(m.E, m.Γ, m.Z); ω=ω)
end
function KC.linearize(
    fw::KC.FiniteWidthFrequencyCollision,
    m::_ShiftedLorentzian,
    bg;
    response=nothing,
    ω::Union{Nothing,Real}=nothing,
)
    return linearize(fw, Lorentzian(m.E, m.Γ, m.Z), bg; response=response, ω=ω)
end

struct _UnimplementedSpectralModel <: AbstractSpectralModel end

# Custom AbstractFieldKind combining GrassmannExchange + StaticDisorderCausal
struct _GrassmannDisorderKind <: KC.AbstractFieldKind end
KC.exchange_statistics(::Type{_GrassmannDisorderKind}) = KC.GrassmannExchange()
KC.causal_structure(::Type{_GrassmannDisorderKind}) = KC.StaticDisorderCausal()
KC.kms_statistics(::Type{_GrassmannDisorderKind}) = KC.NoKMS()
KC.conjugation_structure(::Type{_GrassmannDisorderKind}) = KC.RealConjugation()

# Custom AbstractContourBasis returning Matrix{ExactScalar}
struct _ScaledMatrixBasis <: KC.AbstractContourBasis end
function KC.unbarred_rotation_matrix(
    _contour, ::_ScaledMatrixBasis, _is_fermion::Bool, _is_real::Bool
)
    return KC.ExactScalar[
        KC.ExactScalar(1 // 2) KC.ExactScalar(1)
        KC.ExactScalar(-1 // 2) KC.ExactScalar(1)
    ]
end
function KC.barred_rotation_matrix(
    _contour, ::_ScaledMatrixBasis, _is_fermion::Bool, _is_real::Bool
)
    return KC.ExactScalar[
        KC.ExactScalar(1 // 2) KC.ExactScalar(1)
        KC.ExactScalar(-1 // 2) KC.ExactScalar(1)
    ]
end

struct _DegenerateBasis <: KC.AbstractContourBasis end
function KC.unbarred_rotation_matrix(
    _contour, ::_DegenerateBasis, _is_fermion::Bool, _is_real::Bool
)
    return KC.ExactScalar[
        KC.ExactScalar(1) KC.ExactScalar(1)
        KC.ExactScalar(1) KC.ExactScalar(-1)
    ]
end
function KC.barred_rotation_matrix(
    _contour, ::_DegenerateBasis, _is_fermion::Bool, _is_real::Bool
)
    return KC.ExactScalar[
        KC.ExactScalar(1) KC.ExactScalar(1)
        KC.ExactScalar(1) KC.ExactScalar(-1)
    ]
end

# Custom AbstractRenderFormat using ONLY public symbols
struct _BracketFormat <: KC.AbstractRenderFormat end
function KC.render(x, ::_BracketFormat; tag::String="BRK")
    return KC.Rendered{_BracketFormat}("[$tag:" * String(render(x, KC.Plain)) * "]")
end

# Custom AbstractComponent + container testing generic component(x, Type) fallback
struct _CustomComp <: KC.AbstractComponent end
struct _CustomBox
    val::Int
end
KC.component(b::_CustomBox, ::_CustomComp) = b.val

# Custom BackgroundStyle with Int field returning Complex/Rational (must NOT coerce to Int/Float64!)
struct _IntFieldComplexBg
    scale::Int
end
KC.background_style(::Type{_IntFieldComplexBg}) = PointwiseBackground()
KC.background_value(bg::_IntFieldComplexBg, _atom) = complex(bg.scale // 2, 1 // 4)

# Custom AbstractContour (real-time 2-fold and imaginary-time custom contour)
struct _CustomTwoFoldContour <: KC.AbstractContour end
function KC.branches(::_CustomTwoFoldContour)
    return (
        KC.BranchId(KC.BranchKind.Contour, 1, 1),
        KC.BranchId(KC.BranchKind.Contour, 1, -1),
        KC.BranchId(KC.BranchKind.Contour, 2, 1),
        KC.BranchId(KC.BranchKind.Contour, 2, -1),
    )
end
KC.branch_sign(::_CustomTwoFoldContour, b::KC.BranchId) = Int(b.slot)
KC.is_imaginary(::_CustomTwoFoldContour, ::KC.BranchId) = false
KC.default_basis(::_CustomTwoFoldContour) = ContourPM()
KC.block_components(::_CustomTwoFoldContour) = (:G11, :G12, :G21, :G22)

struct _CustomImagContour <: KC.AbstractContour
    β::Float64
end
function KC.branches(::_CustomImagContour)
    return (Forward, Backward, Matsubara)
end
function KC.branch_sign(::_CustomImagContour, b::KC.BranchId)
    b === Forward && return 1
    b === Backward && return -1
    return -im
end
KC.is_imaginary(::_CustomImagContour, b::KC.BranchId) = (b === Matsubara)
KC.default_basis(::_CustomImagContour) = SymmetricRAK()
KC.block_components(::_CustomImagContour) = (:R, :A, :K, :M)

# Custom AbstractIndexSpace with custom metric_kind and index_variance
struct _CustomMinkowskiSpace <: KC.AbstractIndexSpace
    d::KC.ExactScalar
end
KC.space_name(::_CustomMinkowskiSpace) = :CustomMink
KC.space_dim(s::_CustomMinkowskiSpace) = s.d
KC.metric_kind(::_CustomMinkowskiSpace) = KC.MetricKind.MinkowskiMostlyPlus
KC.index_variance(::_CustomMinkowskiSpace) = KC.IndexVariance.Lower

# Custom AbstractPropagatorRule using ONLY exported + public symbols
struct _CustomNormalRule <: KC.AbstractPropagatorRule end
function KC.can_contract(::_CustomNormalRule, f1::KC.FieldSpec, f2::KC.FieldSpec)::Bool
    KC.exchange_statistics(f1.family) === KC.exchange_statistics(f2.family) || return false
    isequal(f1.family, f2.family) || return false
    return f1.orientation !== f2.orientation
end
function KC.propagator_spec(
    ::_CustomNormalRule,
    f1::KC.FieldSpec,
    f2::KC.FieldSpec,
    _contour::KC.AbstractContour,
    _basis::KC.AbstractContourBasis;
    role::KC.LineRole.T=KC.LineRole.Bare,
)::KC.PropagatorLineSpec
    s1, s2 = Int(f1.branch.slot), Int(f2.branch.slot)
    pname = role === KC.LineRole.Full ? :G : :G0
    if s1 == 2 && s2 == 2
        return KC.PropagatorLineSpec(
            pname, role, Keldysh, KC.CausalDirection.NonCausal, false, true, false
        )
    elseif s1 == 2 && s2 == 1
        return KC.PropagatorLineSpec(
            pname, role, Retarded, KC.CausalDirection.Forward, false, true, false
        )
    elseif s1 == 1 && s2 == 2
        return KC.PropagatorLineSpec(
            pname, role, Advanced, KC.CausalDirection.Backward, false, true, false
        )
    else
        return KC.PropagatorLineSpec(
            pname, role, KC.Formal, KC.CausalDirection.NonCausal, false, true, false
        )
    end
end
function KC.edge_index_tensor(
    ::_CustomNormalRule,
    _f1::KC.FieldSpec,
    _f2::KC.FieldSpec,
    idx1::Vector{KC.SymIndex},
    idx2::Vector{KC.SymIndex},
    _edge_id::UInt16,
)
    return KC.Delta[KC.Delta(idx1[r], idx2[r]) for r in eachindex(idx1)]
end

struct _CustomRoleRule <: KC.AbstractPropagatorRule end
function KC.can_contract(::_CustomRoleRule, f1::KC.FieldSpec, f2::KC.FieldSpec)::Bool
    return KC.can_contract(_CustomNormalRule(), f1, f2)
end
function KC.propagator_spec(
    ::_CustomRoleRule,
    f1::KC.FieldSpec,
    f2::KC.FieldSpec,
    contour::KC.AbstractContour,
    basis::KC.AbstractContourBasis;
    role::KC.LineRole.T=KC.LineRole.Custom,
)::KC.PropagatorLineSpec
    return KC.propagator_spec(
        _CustomNormalRule(), f1, f2, contour, basis; role=KC.LineRole.Custom
    )
end
function KC.edge_index_tensor(
    ::_CustomRoleRule,
    f1::KC.FieldSpec,
    f2::KC.FieldSpec,
    idx1::Vector{KC.SymIndex},
    idx2::Vector{KC.SymIndex},
    edge_id::UInt16,
)
    return KC.edge_index_tensor(_CustomNormalRule(), f1, f2, idx1, idx2, edge_id)
end

@testset "PR 5: Open Kinetic, Spectral, Contour, and Wigner Protocols" begin
    @testset "Open BackgroundStyle trait (Number, Dict, Function, custom struct)" begin
        @params γ
        @qfields b::Boson
        S_loss = lindblad_action(b^2, γ)
        C = collision_kernel(S_loss, 1)

        @test background_style(1.0) === PointwiseBackground()
        @test background_style(Dict(b => 2.0)) === PointwiseBackground()
        @test background_style(p -> exp(-p^2)) === MomentumBackground()
        @test background_style(BoseEinsteinDist(1.0, -0.5, 1.0)) === MomentumBackground()

        # Linearize directly with a plain Number (no OccupationBackground wrapper)
        lin_num = linearize(C, 1.0)
        lin_ref = linearize(C, KC.OccupationBackground(1.0))
        @test lin_num == lin_ref

        # Linearize with a Dict keyed directly by FieldFamily{Boson} (no internal promotion needed)
        lin_dict = linearize(C, Dict(b => 1.5))
        @test lin_dict == linearize(C, 1.5)

        # Evaluate occupation polynomial with plain Function and custom BoseEinsteinDist
        poly = only(values(C.terms))
        @test evaluate(poly, 2.0) == -16.0
        @test evaluate(poly, 2.0, (0.5, 1.0)) == -16.0
        f_gauss = p -> exp(-p^2)
        @test isapprox(
            evaluate(poly, f_gauss, (0.5, 1.0)), -4.0 * exp(-0.25) * exp(-1.0); atol=1e-12
        )
        be = BoseEinsteinDist(1.0, -1.0, 1.0)
        val_be = evaluate(poly, be, (1.0, 2.0))
        expected_be = -4.0 * background_value(be, b, 1.0) * background_value(be, b, 2.0)
        @test isapprox(val_be, expected_be; atol=1e-12)

        # MomentumBackground linearization rejects Galerkin pair shorthand cleanly
        lin_mom = linearize(C, be)
        @test_throws ArgumentError project(lin_mom, (:n => Returns(1.0),))

        # Concise Galerkin pair projection shorthand (single-mode and multi-mode under DispatchDoctor)
        K_mat = project(lin_num, (:n => Returns(1.0),))
        @test size(KC.matrix(K_mat)) == (1, 1)
        @test isapprox(KC.matrix(K_mat)[1, 1], -8.0; atol=1e-12)
        K_multi = project(lin_num, (:n => Returns(1.0), :E => _atom -> 2.0))
        @test size(KC.matrix(K_multi)) == (2, 2)
        @test isapprox(KC.matrix(K_multi)[1, 1], -8.0; atol=1e-12)
        @test isapprox(KC.matrix(K_multi)[2, 2], -32.0; atol=1e-12)
        K_cplx = project(lin_num, (:n => Returns(1.0 + 1.0im),); value_type=ComplexF64)
        @test size(KC.matrix(K_cplx)) == (1, 1)
    end

    @testset "Open AbstractSpectralModel & Lorentzian with ω=nothing keyword" begin
        @params g
        @qfields b::Boson
        Sg = keldysh_action(-(g // 2) * bar(b)^2 * b^2)

        # Direct finite-width collision kernel from QExpr (also accepts any AbstractSpectralModel subtype)
        fw = collision_kernel(Sg, 2; spectral=Lorentzian)
        @test_throws ArgumentError collision_kernel(
            Sg, 2; spectral=Lorentzian, pinch=RegularPinch
        )
        lor = Lorentzian(1.0, 0.25)
        @test lor isa AbstractSpectralModel
        @test isapprox(evaluate(lor, 1.0), 4.0 / 0.25; atol=1e-12)
        @test Lorentzian(0 // 1, 1 // 1) isa
            Lorentzian{Rational{Int},Rational{Int},Rational{Int}}
        @test_throws ArgumentError Lorentzian(1.0, -0.5)
        @test_throws ArgumentError Lorentzian(1.0, Inf)
        @test_throws ArgumentError Lorentzian{Float64,Float64,Float64}(1.0, -0.5, 1.0)
        @test !occursin("Dict{", repr(lor))
        @test !occursin("Dict{", repr(MIME"text/plain"(), lor))

        # ω=nothing integrates external frequency; ω::Real fixes it
        ev_ext = evaluate(fw, lor)
        ev_fix = evaluate(fw, lor; ω=1.0)
        @test ev_ext == evaluate(
            fw,
            KC.LorentzianSpectralModel(KC.LorentzianSpectralData(1.0, 0.25), fw),
            KC.IntegrateExternal(),
        )
        @test ev_fix == evaluate(
            fw,
            KC.LorentzianSpectralModel(KC.LorentzianSpectralData(1.0, 0.25), fw),
            KC.FixedFrequency(1.0),
        )

        # Fixed-model and self-consistent finite-width linearization with plain Number background
        lin_ext = linearize(fw, lor, 1.0)
        lin_fix = linearize(fw, lor, 1.0; ω=1.0)
        lin_sc = linearize(fw, lor, 1.0; response=(_atom, _line) -> (0.0, 0.1, 0.0))
        @test !isempty(lin_ext.terms)
        @test !isempty(lin_fix.terms)
        @test !isempty(lin_sc.spectral)
        @test_throws ArgumentError linearize(fw, lor, p -> exp(-p^2))
    end

    @testset "Open AbstractContour, ContourBlock, restrict_contour, auto-dtau Langreth" begin
        β = 2.0
        nt, nτ = 4, 8
        dt = 0.25
        kp = KonstantinovPerelContour(β)
        kel = KeldyshContour()
        @test kp isa AbstractContour
        @test kel isa AbstractContour
        @test_throws ArgumentError KonstantinovPerelContour(-1.0)

        GR = ComplexF64[i >= j ? -im * exp(-0.1 * (i - j)) : 0.0 for i in 1:nt, j in 1:nt]
        GA = ComplexF64.(GR')
        GL = ComplexF64[0.2im * exp(-0.05 * abs(i - j)) for i in 1:nt, j in 1:nt]
        GG = GL + (GR - GA)
        GM = ComplexF64[-0.5 * exp(-0.2 * abs(i - j)) for i in 1:nτ, j in 1:nτ]
        Grm = ComplexF64[0.3 * exp(-0.1 * (i + j)) for i in 1:nt, j in 1:nτ]
        Glm = ComplexF64[0.3 * exp(-0.1 * (i + j)) for i in 1:nτ, j in 1:nt]

        G_kp = ContourBlock(
            kp,
            Fermion;
            retarded=GR,
            advanced=GA,
            lesser=GL,
            greater=GG,
            matsubara=GM,
            right_mixing=Grm,
            left_mixing=Glm,
        )
        @test contour(G_kp) == kp
        @test KC.statistics(G_kp) === Fermion
        @test KC.component(G_kp, Retarded) == GR
        @test !occursin("Matrix{", repr(G_kp))
        @test !occursin("Dict{", repr(MIME"text/plain"(), G_kp))

        # Auto-inferred dtau = β / (nτ - 1) matches explicit dtau convolution
        C_kp = langreth_convolution(G_kp, G_kp; dt=dt)
        C_ref = langreth_convolution(G_kp, G_kp; dt=dt, dtau=β / (nτ - 1))
        @test isapprox(KC.component(C_kp, Lesser), KC.component(C_ref, Lesser); atol=1e-12)
        @test isapprox(
            KC.component(C_kp, Matsubara), KC.component(C_ref, Matsubara); atol=1e-12
        )

        # restrict_contour drops thermal memory cleanly and rejects Matsubara branch queries
        G_kel = restrict_contour(G_kp, kel)
        @test contour(G_kel) === kel
        @test_throws ArgumentError KC.component(G_kel, Matsubara)
        @test_throws ArgumentError KC.component(G_kel, RightMixing)
        @test isapprox(G_kp + G_kp, 2 * G_kp)
        @test iszero(G_kp - G_kp)
        @test ContourBlock(
            KonstantinovPerelContour(2),
            Fermion;
            retarded=GR,
            advanced=GA,
            lesser=GL,
            matsubara=GM,
            right_mixing=Grm,
            left_mixing=Glm,
        ) == G_kp
        G_view = ContourBlock(
            kp,
            Fermion;
            retarded=view(GR, :, :),
            advanced=view(GA, :, :),
            lesser=view(GL, :, :),
            matsubara=view(GM, :, :),
            right_mixing=view(Grm, :, :),
            left_mixing=view(Glm, :, :),
        )
        @test contour(restrict_contour(G_view, kel)) === kel
        C_kel = langreth_convolution(G_kel, G_kel; dt=dt)
        # Difference in lesser component is purely the vertical Matsubara memory integral
        diff_mem = KC.component(C_kp, Lesser) - KC.component(C_kel, Lesser)
        expected_mem = (-im) * (β / (nτ - 1)) * (Grm * Glm)
        @test isapprox(diff_mem, expected_mem; atol=1e-12)
    end

    @testset "WignerJet full arithmetic & exact Botermans-Malfliet cancellation" begin
        # Scalar, tuple, and vector gradient jets
        a = WignerJet(2.0 + 0.5im, (0.3, -0.2), (0.4, 0.1))
        b = WignerJet(1.5 - 0.25im, (-0.1, 0.5), (0.2, -0.3))
        @test +a == a
        @test a + b == b + a
        @test a - a == zero(a)
        @test isapprox(a^2, a * a)
        @test isapprox(abs2(a), real(a * conj(a)))
        @test_throws DimensionMismatch a + WignerJet(1.0, (0.1,), (0.2,))
        bf = WignerJet(big(1.0), (big(1.0),), (big(2.0),))
        @test (bf / 3).value == big(1.0) / 3
        prod_inv = a * inv(a)
        @test isapprox(prod_inv, one(a); atol=1e-12)
        @test isapprox((a / b).value, a.value / b.value; atol=1e-12)
        @test conj(a).value == conj(a.value)
        @test isapprox(moyal_star(a, b; order=Val(0)), a.value * b.value; atol=1e-12)
        @test isapprox(
            moyal_star(a, b),
            a.value * b.value + (im / 2) * poisson_bracket(a, b);
            atol=1e-12,
        )
        @test isapprox(poisson_bracket(a, b), -poisson_bracket(b, a); atol=1e-12)

        # Exact Botermans-Malfliet off-shell cancellation in inhomogeneous equilibrium (constant F0):
        # For GR = inv(M + im * Γ / 2) with M = G0_inv - Σ_re,
        # G_K = -i F0 A = -i F0 (-2 Im GR), Σ_K = -i F0 Γ, G_re = Re GR:
        # {M, G_K}_PB - {Σ_K, G_re}_PB == 0 identically to machine precision!
        M = WignerJet(1.3, [0.4, -0.2], [0.7, 0.3])
        Σ_re = WignerJet(0.5, [-0.15, 0.25], [0.1, -0.35])
        Γ = WignerJet(0.6, [0.12, 0.08], [-0.09, 0.14])
        F0 = 2.75
        GR_jet = inv(M + (im / 2) * Γ)
        lhs = kadanoff_baym_lhs(
            M + Σ_re, Σ_re, (-im * F0) * (-2 * imag(GR_jet)), (-im * F0) * Γ, real(GR_jet)
        )
        @test abs(lhs) < 1e-14
    end

    @testset "Open Protocol Extension Regression Tests (Exported + Public Symbols Only)" begin
        # 1. Callable Lorentzian (2-arg & 3-arg) in evaluate/linearize + custom AbstractSpectralModel
        @params g
        @qfields b::Boson
        Sg = keldysh_action(-(g // 2) * bar(b)^2 * b^2)
        fw = collision_kernel(Sg, 2; spectral=Lorentzian)
        lor_const = Lorentzian(1.0, 0.25)
        lor_fn2 = Lorentzian(_line -> 1.0, _line -> 0.25)
        lor_fn3 = Lorentzian(_line -> 1.0, _line -> 0.25, _line -> 1.0)
        @test evaluate(fw, lor_fn2) == evaluate(fw, lor_const)
        @test evaluate(fw, lor_fn3) == evaluate(fw, lor_const)
        @test evaluate(fw, lor_fn2; ω=1.1) == evaluate(fw, lor_const; ω=1.1)
        @test evaluate(fw, lor_fn3; ω=1.1) == evaluate(fw, lor_const; ω=1.1)
        @test linearize(fw, lor_fn2, 0.5) == linearize(fw, lor_const, 0.5)
        @test linearize(fw, lor_fn3, 0.5; ω=1.1) == linearize(fw, lor_const, 0.5; ω=1.1)

        # Custom AbstractSpectralModel delegation & unimplemented guard
        custom_spec = _ShiftedLorentzian(1.0, 0.25, 1.0)
        @test isapprox(evaluate(custom_spec, 1.0), evaluate(lor_const, 1.0); atol=1e-14)
        @test evaluate(fw, custom_spec) == evaluate(fw, lor_const)
        @test linearize(fw, custom_spec, 0.5) == linearize(fw, lor_const, 0.5)
        @test_throws ArgumentError evaluate(fw, _UnimplementedSpectralModel())
        @test_throws ArgumentError linearize(fw, _UnimplementedSpectralModel(), 0.5)

        # 2. Custom AbstractFieldKind preserving GrassmannExchange + StaticDisorderCausal
        @qfields ξ::_GrassmannDisorderKind
        @test KC.exchange_statistics(ξ) === KC.GrassmannExchange()
        @test KC.causal_structure(ξ) === KC.StaticDisorderCausal()
        @test KC.kms_statistics(ξ) === KC.NoKMS()
        @test KC.conjugation_structure(ξ) === KC.RealConjugation()
        @test bar(ξ) == ξ

        # 3. Custom AbstractContourBasis returning Matrix{Coeff}
        bn_custom = KC.basis_normalization(KeldyshContour(), _ScaledMatrixBasis())
        @test bn_custom isa KC.BasisNormalization
        @test bn_custom == KC.basis_normalization(KeldyshContour(), AsymmetricRAK())
        S_custom = keldysh_action(-(g // 2) * bar(b)^2 * b^2; basis=_ScaledMatrixBasis())
        @test S_custom == keldysh_action(-(g // 2) * bar(b)^2 * b^2; basis=AsymmetricRAK())
        @test change_basis(S_custom, SymmetricRAK()) == Sg
        @test change_basis(Sg, _ScaledMatrixBasis()) == S_custom

        # 4. Custom AbstractContour with ContourGrid and ContourBlock
        c2 = _CustomTwoFoldContour()
        grid_c2 = ContourGrid(c2; nt=4, dt=0.2)
        @test length(grid_c2.times) == 4
        @test isempty(grid_c2.taus)
        M4 = zeros(ComplexF64, 4, 4)
        M4_ones = ones(ComplexF64, 4, 4)
        blk_c2 = ContourBlock(c2, Boson; G11=M4, G12=M4_ones, G21=M4, G22=M4)
        @test KC.component(blk_c2, :G12) == M4_ones
        @test KC.component(blk_c2, :G11) == M4

        ci = _CustomImagContour(2.0)
        grid_ci = ContourGrid(ci; nt=4, dt=0.1, nτ=5)
        @test length(grid_ci.times) == 4
        @test length(grid_ci.taus) == 5
        @test isapprox(grid_ci.taus[end], 2.0; atol=1e-14)

        # 5. Custom AbstractIndexSpace with custom metric_kind/index_variance + contract_tensors(::TensorAtom)
        @dims d_c
        sp_c = _CustomMinkowskiSpace(d_c)
        @indices μ_c ν_c::sp_c
        @test KC.space_name(sp_c) === :CustomMink
        @test KC.space_dim(sp_c) == d_c
        @test KC.metric_kind(sp_c) === KC.MetricKind.MinkowskiMostlyPlus
        @test KC.index_variance(sp_c) === KC.IndexVariance.Lower
        @test μ_c.variance === KC.IndexVariance.Lower
        @test contract_tensors(KC.Metric(KC.up(μ_c), KC.down(μ_c)), [μ_c]) ==
            KC.TensorExpr(d_c)
        delta_atom = KC.to_tensor_atom(KC.Delta(KC.up(μ_c), KC.down(μ_c)))
        @test contract_tensors(delta_atom) == KC.TensorExpr(d_c)
        ctx = KC.ContractionContext(Set{KC.SymIndex}())
        fresh = KC.fresh_index!(ctx, sp_c)
        @test fresh isa KC.SymIndex && fresh.variance === KC.IndexVariance.Lower

        # 6. Custom AbstractPropagatorRule with twopi_action (+ anomalous=true guard)
        Γ_custom = twopi_action(Sg, 1, _CustomNormalRule())
        @test !isempty(Γ_custom)
        @test Γ_custom == twopi_action(Sg, 1)
        @test_throws ArgumentError twopi_action(Sg, 1, _CustomNormalRule(); anomalous=true)
        @test_throws ArgumentError twopi_action(
            Sg, 1; propagators=_CustomNormalRule(), anomalous=true
        )

        # 7. Custom AbstractRenderFormat & IO guard
        @test startswith(String(render(Sg, _BracketFormat)), "[BRK:")
        @test startswith(String(Sg |> render(_BracketFormat; tag="TAG")), "[TAG:")
        io_buf = IOBuffer()
        render(io_buf, Sg, _BracketFormat; tag="IO")
        @test startswith(String(take!(io_buf)), "[IO:")
        @test_throws ArgumentError render(IOBuffer(), KC.LaTeX)
        @test_throws ArgumentError render(IOBuffer(), KC.LaTeX())

        # 8. Generic component(x, ::Type{<:AbstractComponent}) fallback for custom containers
        @test KC.component(_CustomBox(42), _CustomComp) == 42

        # 9. Type-vs-instance uniformity across contours, bases, WignerJet, kadanoff_baym_lhs, check_conservation
        S_type_args = keldysh_action(
            -(g // 2) * bar(b)^2 * b^2; contour=KeldyshContour, basis=AsymmetricRAK
        )
        @test S_type_args == keldysh_action(
            -(g // 2) * bar(b)^2 * b^2; contour=KeldyshContour(), basis=AsymmetricRAK()
        )
        @test change_basis(S_type_args, SymmetricRAK) == Sg
        @test change_basis(self_energy(S_type_args, 1), SymmetricRAK) == self_energy(Sg, 1)
        @test ContourGrid(KeldyshContour; nt=4, dt=0.1) ==
            ContourGrid(KeldyshContour(); nt=4, dt=0.1)
        @test WignerJet(1.0; order=0) == WignerJet(1.0; order=Val(0))
        @test_throws ArgumentError WignerJet(1.0; order=1)
        j_s = WignerJet(1.0, (0.2,), (0.3,))
        @test isapprox(
            kadanoff_baym_lhs(; G0_inv=j_s, G_R=j_s, G_K=j_s, Σ_R=j_s, Σ_K=j_s, order=1),
            kadanoff_baym_lhs(;
                G0_inv=j_s, G_R=j_s, G_K=j_s, Σ_R=j_s, Σ_K=j_s, order=Val(1)
            );
            atol=1e-14,
        )
        C_cons = collision_kernel(Sg, 2)
        @test KC.check_conservation(C_cons; moments=KC.NumberMoment).passed
        @test KC.check_conservation(C_cons; moments=KC.NumberMoment()).passed

        # 10. Custom AbstractSpectralModel on MultiSectorFiniteWidthCollision & compile
        @params γ_fw
        S_multi = keldysh_action(-(g // 2) * bar(b)^2 * b^2; jump_ops=[b^2 => γ_fw])
        mfw = collision_kernel(S_multi, 1:2; spectral=Lorentzian)
        @test mfw isa KC.MultiSectorFiniteWidthCollision
        @test evaluate(mfw, custom_spec) == evaluate(mfw, lor_const)
        @test linearize(mfw, custom_spec, 0.5) == linearize(mfw, lor_const, 0.5)
        grid_fw = MomentumGrid([0.5, 1.0]; weights=[0.5, 0.5])
        @test_throws ArgumentError compile(
            fw; grid=grid_fw, model=custom_spec, params=(g=0.5,)
        )
        S_loss = keldysh_action(-(g // 2) * bar(b)^2 * b^2; jump_ops=[b => γ_fw])
        cmfw = compile(
            collision_kernel(S_loss, 1; spectral=Lorentzian);
            grid=grid_fw,
            model=custom_spec,
            params=(g=0.5, γ_fw=0.1),
        )
        @test cmfw([0.2, 0.4]) ≈ -0.1 .* [0.2, 0.4]

        # 11. BackgroundStyle preserves Complex/Rational without forced Int/Float64 coercion
        C_loss = collision_kernel(lindblad_action(b^2 => γ_fw), 1)
        poly_loss = only(values(C_loss.terms))
        val_cplx = evaluate(poly_loss, _IntFieldComplexBg(3))
        @test val_cplx isa Complex{Rational{Int}}

        # 12. Degenerate custom AbstractContourBasis throws ArgumentError
        @test_throws ArgumentError KC.basis_normalization(
            KeldyshContour(), _DegenerateBasis()
        )

        # 13. LineRole.Custom rejected cleanly in collision_kernel & compile
        Σ_custom_role = self_energy(Sg, 1; propagators=_CustomRoleRule())
        @test_throws ArgumentError collision_kernel(Σ_custom_role)
        @test_throws ArgumentError compile(
            Σ_custom_role; G=(c, f, p) -> 1.0, component=Retarded
        )
    end

    @testset "check_kms_boundary keyword form for RealBoson, Majorana, Ghost" begin
        grid_kp = ContourGrid(KonstantinovPerelContour(1.5); nt=5, dt=0.1, nτ=9)
        for (kind, energy) in ((RealBoson, 1.1), (Majorana, 0.8), (KC.Ghost, 1.3))
            G_k = KC.thermal_propagator(grid_kp, kind; energy=energy)
            @test KC.check_kms_boundary(
                kind;
                gm_tau=G_k[Matsubara][3, end],
                gm_tau_plus_beta=G_k[Matsubara][3, 1],
                g_rm_0=G_k[RightMixing][:, 1],
                g_lesser_t0=G_k[Lesser][:, 1],
                g_rm_beta=G_k[RightMixing][:, end],
                g_greater_t0=G_k[Greater][:, 1],
                g_lm_0=G_k[LeftMixing][1, :],
                g_greater_t0_left=G_k[Greater][1, :],
                g_lm_beta=G_k[LeftMixing][end, :],
                g_lesser_t0_left=G_k[Lesser][1, :],
                atol=1e-12,
            )
        end
    end
end
