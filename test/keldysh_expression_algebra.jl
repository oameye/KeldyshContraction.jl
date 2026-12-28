using Test
using KeldyshContraction
import KeldyshContraction as KC
using KeldyshContraction:
    QExpr,
    DimPoly,
    AbstractIndexSpace,
    IndexSpace,
    SpinSpace,
    PauliSpace,
    AbstractTensor,
    Delta,
    Epsilon,
    Pauli,
    SUNGenerator,
    TensorExpr,
    contract_tensors,
    Kernel,
    DefaultBasis,
    SymmetricRAK,
    AsymmetricRAK,
    LarkinOvchinnikov,
    MajoranaRAK,
    shift,
    fluctuation_sector,
    one_point_eom,
    large_n_order,
    evaluate,
    One,
    Two,
    FieldFamily,
    Regularization

# Custom open AbstractIndexSpace and AbstractTensor to verify user extensibility
struct CustomColorSpace <: AbstractIndexSpace
    dim::DimPoly
end
KC.space_name(::CustomColorSpace) = :custom_color
KC.space_dim(s::CustomColorSpace) = s.dim

struct CustomSymTensor <: AbstractTensor
    i::KC.SymIndex
    j::KC.SymIndex
end
KC.tensor_indices(t::CustomSymTensor) = KC.SymIndex[t.i, t.j]
KC.relabel_indices(t::CustomSymTensor, f) = CustomSymTensor(f(t.i), f(t.j))
KC.tensor_name(::CustomSymTensor) = :M_sym

@testset "Expression-First Keldysh Algebra" begin
    @testset "Exact Sqrt2 scalar ring" begin
        s2 = KC.SQRT2
        is2 = KC.INV_SQRT2
        @test s2 * is2 == one(KC.ExactScalar)
        @test is2 * is2 == KC.exact_scalar(1 // 2)
        @test s2 * s2 == KC.exact_scalar(2)
        @test inv(s2) == is2
        @test inv(is2) == s2
        @test KC.is_rational_scalar(is2 * is2)
        @test !KC.is_rational_scalar(is2)
        @test KC.to_complex_rational(s2 * s2) == KC.ComplexRationals(2, 0)
        @test_throws ArgumentError KC.to_complex_rational(is2)
        z = KC.exact_scalar(im) * is2
        @test conj(z) == KC.exact_scalar(-im) * is2
        @test z * conj(z) == KC.exact_scalar(1 // 2)
    end

    @testset "Multivariate DimPoly and @dims" begin
        @dims N Nc Nf
        @test N isa DimPoly
        @test evaluate(N^2 - 1, N => 3) == DimPoly(8)
        @test evaluate((Nc * Nf) / sqrt(Nc), Nc => 4, Nf => 3) == DimPoly(6)
        @test sqrt(N) * sqrt(N) == N
        @test inv(sqrt(N)) * sqrt(N) == one(DimPoly)
        @test large_n_order(N + 2 + 3 * inv(N); dim=N) == 1 // 1
        @test KC.truncate_large_n(N + 2 + 3 * inv(N), 0; dim=N) == N + 2
        @test KC.truncate_large_n(inv(N) + 2 * inv(N)^2, -1; dim=N) == inv(N)
    end

    @testset "Open IndexSpaces, AbstractTensor, and exact contractions" begin
        @dims N
        flavor = IndexSpace(:flavor, N)
        @indices a b c d::flavor
        @indices (e, f) in N
        @test a.space.dim == e.space.dim

        @test contract_tensors(Delta(a, a)) == TensorExpr(N)
        @test contract_tensors(Delta(a, b) * Delta(b, c)) == TensorExpr(Delta(a, c))
        @test contract_tensors(Delta(a, a) * Delta(a, b)) == TensorExpr(1)
        @test contract_tensors(Delta(a, a) * Delta(a, b) * Delta(a, c)) ==
            TensorExpr(Delta(b, c))
        @test contract_tensors(Delta(a, b) * Delta(a, b)) == TensorExpr(N)

        spin = SpinSpace()
        pauli = PauliSpace()
        @indices α β γ δ::spin
        @indices μ ν::pauli
        @test contract_tensors(Pauli(μ, α, β) * Pauli(μ, γ, δ)) ==
            2 * Delta(α, δ) * Delta(β, γ) - Delta(α, β) * Delta(γ, δ)
        @test contract_tensors(Pauli(μ, α, α)) == zero(TensorExpr)

        @indices i j k l::pauli
        @test contract_tensors(Epsilon(i, j, k) * Epsilon(i, j, l)) == 2 * Delta(k, l)
        @test contract_tensors(Epsilon(i, j, k) * Epsilon(i, j, k)) == TensorExpr(6)

        adj = IndexSpace(:adj, N^2 - 1)
        @indices A::adj
        fierz = contract_tensors(SUNGenerator(A, a, b) * SUNGenerator(A, c, d))
        expected_fierz =
            (1 // 2) * (Delta(a, d) * Delta(b, c) - inv(N) * Delta(a, b) * Delta(c, d))
        @test fierz == expected_fierz
        @test evaluate(
            contract_tensors(SUNGenerator(A, a, b) * SUNGenerator(A, b, a)), N => 3
        ) == TensorExpr(4)

        cspace = CustomColorSpace(N)
        @indices u v w::cspace
        @test contract_tensors(CustomSymTensor(u, v) * Delta(v, w)) ==
            TensorExpr(CustomSymTensor(u, w))
    end

    @testset "Fields, indexing/calling, QExpr algebra, bar vs adjoint, shift, EOM" begin
        @qfields ϕ::Boson(real=true) η::Fermion(real=true)
        @qfields ψ::Boson(charge=1) χ::Boson(charge=2)
        @qfields c::Fermion
        @params g λ
        @cfields φ
        @coords x y

        @test KC.is_self_conjugate(ϕ)
        @test KC.is_self_conjugate(η)
        @test KC.field_charge(ϕ) == 0
        @test KC.field_charge(ψ) == 1
        @test KC.field_charge(χ) == 2
        @test_throws ArgumentError FieldFamily{Boson}(:bad; real=true, charge=1)

        @dims N
        @indices a::N
        atom = c[One, a](x, Regularization.Plus)
        @test atom.branch === KC.BranchId(KC.BranchKind.Rotated, 1, 1)
        @test atom.indices == [a]
        @test atom.coord == x
        @test atom.reg === Regularization.Plus

        @test iszero(c[One] * c[One])
        @test c[One] * c[Two] == -(c[Two] * c[One])

        @test bar(bar(c[One]) * c[One]) == bar(c[One]) * c[One]
        @test bar(bar(c[One] * c[Two])) == c[One] * c[Two]
        @test adjoint(c[One]) == bar(c[Two])
        @test adjoint(c[Two]) == bar(c[One])
        @test bar(c[One]) != adjoint(c[One])

        @test partial(c(x), x) == partial(c(x), :x)
        @test partial(c(x) * c(y), :x) ==
            partial(c(x), :x) * c(y) + c(x) * partial(c(y), :x)
        @test partial(c(x) * c(y), x) == partial(c(x), :x) * c(y)

        S_g = keldysh_action(-(g // 2) * bar(ψ) * bar(ψ) * ψ * ψ)
        S_sh = shift(S_g, ψ => φ)
        @test length(fluctuation_sector(S_sh, 2).terms) > 0
        eom = one_point_eom(S_sh, φ)
        @test !iszero(eom)
        @test all(p -> isempty(p.first), eom.terms)
        @test length(eom.terms) == 1
        @test eom.terms[1].second.terms[1].second == (-1 // 2) * g
    end

    @testset "Contour rotation, Lindblad parity & Trotter shifts, charge neutrality" begin
        @params g γ
        @qfields b::Boson
        @qfields ψ::Fermion
        @coords x

        H = (g // 2) * bar(b) * bar(b) * b * b
        S_comb = keldysh_action(-H; jump_ops=[b * b => γ])
        @test S_comb == keldysh_action(-H) + lindblad_action(b * b, γ)
        @test_throws ArgumentError keldysh_action(-H; jump_ops=[(γ, b * b)])
        @test_throws ArgumentError keldysh_action(-H; jump_ops=[γ => b * b])

        S_f1 = lindblad_action(ψ, γ)
        @test !iszero(S_f1)
        @test lindblad_action(ψ, γ; regularize=false) ==
            KC.ComplexRationals(0, 1 // 2) * γ * bar(ψ[One]) * ψ[One] -
              KC.ComplexRationals(0, 1 // 2) * γ * bar(ψ[Two]) * ψ[Two] +
              KC.ComplexRationals(0, 1) * γ * bar(ψ[One]) * ψ[Two]
        Σ_f1 = self_energy(S_f1, 1)
        @test !isempty(Σ_f1[:R])
        @test !isempty(Σ_f1[:A])
        @test !isempty(Σ_f1[:K])

        # Fermionic p-wave two-body loss preserves derivative momentum factors
        S_pw = lindblad_action(ψ(x) * partial(ψ(x), x), γ)
        Σ_pw = self_energy(S_pw, 1)
        @test !isempty(Σ_pw[:R])
        @test !isempty(Σ_pw[:K])

        # Charge-violating action rejected cleanly when check_charge=true
        S_bad = keldysh_action(-g * (b * b * b + bar(b) * bar(b) * bar(b)))
        @test_throws ArgumentError self_energy(S_bad, 1)
    end

    @testset "Showcases on Unified DiagramExpr IR" begin
        # 1. O(N) real phi^4 1-loop tadpole & 2PI sunset large-N
        @dims N
        @indices (a, b) in N
        @params λ
        @qfields ϕ::RealBoson

        S_on = keldysh_action(-(λ / (4 * N)) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))
        Σ1 = self_energy(S_on, 1)
        @test !isempty(Σ1[:R])
        Γ2 = twopi_action(S_on, 2)
        Σ2 = self_energy(Γ2, G(ϕ))
        @test !isempty(Σ2[:R])
        @test !isempty(Σ2[:K])

        # 2. Electron-phonon Yukawa 2PI
        @dims Ns
        @indices σ in Ns
        @params g_ep
        @qfields ψ::Fermion φ::RealBoson
        S_yuk = keldysh_action(-(g_ep / sqrt(Ns)) * φ * bar(ψ[σ]) * ψ[σ])
        Γ2_y = twopi_action(S_yuk, 2)
        @test !isempty(self_energy(Γ2_y, G(ψ)))
        @test !isempty(self_energy(Γ2_y, G(φ)))

        # 3. Hubbard-Stratonovich AsymmetricRAK (arXiv:2610.19083)
        @params h
        @qfields ψ_c::Boson(charge=1) χ::Boson(charge=2)
        S_hs = keldysh_action(
            -im * h * (ψ_c * ψ_c * bar(χ) + adjoint(ψ_c * ψ_c * bar(χ)));
            basis=AsymmetricRAK(),
        )
        Γ2_hs = twopi_action(S_hs, 2)
        @test !isempty(self_energy(Γ2_hs, G(ψ_c)))
        @test !isempty(self_energy(Γ2_hs, G(χ)))

        # 4. Bosonic 2-body loss exact 1-loop collision coefficient: -4 * n_k * n_q
        @params g_b γ_b
        @qfields bb::Boson
        K1 = collision_kernel(lindblad_action(bb * bb, γ_b), 1)
        @test length(K1.terms) == 1
        poly1 = only(values(K1.terms))
        @test length(poly1.terms) == 1
        @test only(poly1.terms).second == KC.ComplexRationals(-4, 0)
    end
end
