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
    KeldyshContour,
    KonstantinovPerelContour,
    ContourBlock,
    contour,
    restrict_contour,
    langreth_product,
    langreth_convolution,
    WignerJet,
    poisson_bracket,
    moyal_star,
    kadanoff_baym_lhs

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
        Sg = coherent_action((g // 2) * bar(b)^2 * b^2)

        # Direct finite-width collision kernel from QExpr (also accepts any AbstractSpectralModel subtype)
        fw = collision_kernel(Sg, 2; spectral=Lorentzian)
        @test_throws ArgumentError collision_kernel(
            Sg, 2; spectral=Lorentzian, resolved_only=true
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
        @test KC.component(G_kp, :retarded) == GR
        @test !occursin("Matrix{", repr(G_kp))
        @test !occursin("Dict{", repr(MIME"text/plain"(), G_kp))

        # Auto-inferred dtau = β / nτ matches explicit MatsubaraKeldyshBlock convolution
        C_kp = langreth_convolution(G_kp, G_kp; dt=dt)
        ref_blk = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=GR,
            advanced=GA,
            lesser=GL,
            greater=GG,
            matsubara=GM,
            right_mixing=Grm,
            left_mixing=Glm,
        )
        C_ref = langreth_convolution(ref_blk, ref_blk; dt=dt, dtau=β / nτ)
        @test isapprox(
            KC.component(C_kp, :lesser), KC.component(C_ref, :lesser); atol=1e-12
        )
        @test isapprox(
            KC.component(C_kp, :matsubara), KC.component(C_ref, :matsubara); atol=1e-12
        )

        # restrict_contour drops thermal memory cleanly and rejects Matsubara branch queries
        G_kel = restrict_contour(G_kp, kel)
        @test contour(G_kel) === kel
        @test_throws ArgumentError KC.component(G_kel, :matsubara)
        @test_throws ArgumentError KC.component(G_kel, :right_mixing)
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
        diff_mem = KC.component(C_kp, :lesser) - KC.component(C_kel, :lesser)
        expected_mem = (-im) * (β / nτ) * (Grm * Glm)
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
end
