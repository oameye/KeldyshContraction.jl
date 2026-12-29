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
    filter_large_n,
    large_n_order,
    evaluate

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

@testset "PR 3: Expression-First Keldysh Algebra" begin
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

        # Delta contraction and hypercubic multi-way delta fix
        @test contract_tensors(Delta(a, a)) == TensorExpr(N)
        @test contract_tensors(Delta(a, b) * Delta(b, c)) == TensorExpr(Delta(a, c))
        # Multi-way hypercubic delta fix:
        # ∑_a δ(a, a) * δ(a, b) = 1 (NOT N) and ∑_a δ(a, a) * δ(a, b) * δ(a, c) = δ(b, c) (NOT N * δ(b, c))
        @test contract_tensors(Delta(a, a) * Delta(a, b)) == TensorExpr(1)
        @test contract_tensors(Delta(a, a) * Delta(a, b) * Delta(a, c)) ==
            TensorExpr(Delta(b, c))
        @test contract_tensors(Delta(a, b) * Delta(a, b)) == TensorExpr(N)

        # Pauli completeness: σ^μ_{αβ} σ^μ_{γδ} = 2 δ_{αδ} δ_{βγ} - δ_{αβ} δ_{γδ}
        spin = SpinSpace()
        pauli = PauliSpace()
        @indices α β γ δ::spin
        @indices μ ν::pauli
        @test contract_tensors(Pauli(μ, α, β) * Pauli(μ, γ, δ)) ==
            2 * Delta(α, δ) * Delta(β, γ) - Delta(α, β) * Delta(γ, δ)
        @test contract_tensors(Pauli(μ, α, α)) == zero(TensorExpr)

        # Levi-Civita 3D identities
        @indices i j k l::pauli
        @test contract_tensors(Epsilon(i, j, k) * Epsilon(i, j, l)) == 2 * Delta(k, l)
        @test contract_tensors(Epsilon(i, j, k) * Epsilon(i, j, k)) == TensorExpr(6)

        # SU(N) generator Fierz identity
        adj = IndexSpace(:adj, N^2 - 1)
        @indices A::adj
        fierz = contract_tensors(SUNGenerator(A, a, b) * SUNGenerator(A, c, d))
        expected_fierz =
            (1 // 2) * (Delta(a, d) * Delta(b, c) - inv(N) * Delta(a, b) * Delta(c, d))
        @test fierz == expected_fierz
        @test evaluate(
            contract_tensors(SUNGenerator(A, a, b) * SUNGenerator(A, b, a)), N => 3
        ) == TensorExpr(4)

        # Custom open AbstractIndexSpace and AbstractTensor compose without enum edits
        cspace = CustomColorSpace(N)
        @indices u v w::cspace
        @test contract_tensors(CustomSymTensor(u, v) * Delta(v, w)) ==
            TensorExpr(CustomSymTensor(u, w))
    end

    @testset "Fields, indexing/calling, QExpr algebra, bar vs adjoint, substitute, shift, EOM" begin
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

        # Brackets bind branch & internal indices; parentheses bind coords & regulators
        @dims N
        @indices a::N
        atom = c[One, a](x, KC.Regularisation.Plus)
        @test atom.branch === KC.BranchId(KC.BranchKind.Rotated, 1, 1)
        @test atom.indices == [a]
        @test atom.coord == x
        @test atom.reg === KC.Regularisation.Plus

        # Grassmann anticommutation & nilpotency
        @test iszero(c[One] * c[One])
        @test c[One] * c[Two] == -(c[Two] * c[One])

        # bar reverses Grassmann product order and preserves LO index; adjoint swaps One <-> Two
        @test bar(bar(c[One]) * c[One]) == bar(c[One]) * c[One]
        @test bar(bar(c[One] * c[Two])) == c[One] * c[Two]
        @test adjoint(c[One]) == bar(c[Two])
        @test adjoint(c[Two]) == bar(c[One])
        @test bar(c[One]) != adjoint(c[One])

        # Partial derivatives accept both Symbol and CoordExpr
        @test partial(c(x), x) == partial(c(x), :x)
        @test partial(c(x) * c(y), :x) ==
            partial(c(x), :x) * c(y) + c(x) * partial(c(y), :x)
        @test partial(c(x) * c(y), x) == partial(c(x), :x) * c(y)

        # Shift, fluctuation_sector, and Gross-Pitaevskii 1-point EOM
        S_g = coherent_action((g // 2) * bar(ψ) * bar(ψ) * ψ * ψ)
        S_sh = shift(S_g, ψ => φ)
        @test length(fluctuation_sector(S_sh, 2).terms) > 0
        eom = one_point_eom(S_sh, φ)
        # Variation of -(g/2)(|φ_+|^4 - |φ_-|^4) wrt bar(φ_q) at φ_q = 0 gives -g |φ_c|^2 φ_c
        # (up to SymmetricRAK factor 1/√2 per field => -(g/2) |φ_c|^2 φ_c)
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

        # Coherent + dissipative contour_action matches sum (operator-first L => γ)
        H = (g // 2) * bar(b) * bar(b) * b * b
        S_comb = contour_action(H; jump_ops=[b * b => γ])
        @test S_comb == coherent_action(H) + lindblad_action(b * b, γ)
        @test_throws ArgumentError contour_action(H; jump_ops=[(γ, b * b)])
        @test_throws ArgumentError contour_action(H; jump_ops=[γ => b * b])

        # Odd-parity fermionic single-particle loss produces exact causal rotated action:
        # L_D = +(iγ/2) bar(ψ_1) ψ_1 - (iγ/2) bar(ψ_2) ψ_2 + iγ bar(ψ_1) ψ_2 (zero bar(ψ_2) ψ_1)
        S_f1 = lindblad_action(ψ, γ)
        @test !iszero(S_f1)
        @test lindblad_action(ψ, γ; regularise=false) ==
            KC.ComplexRationals(0, 1 // 2) * γ * bar(ψ[One]) * ψ[One] -
              KC.ComplexRationals(0, 1 // 2) * γ * bar(ψ[Two]) * ψ[Two] +
              KC.ComplexRationals(0, 1) * γ * bar(ψ[One]) * ψ[Two]
        G_f1 = propagator(S_f1, 1)
        Σ_f1 = self_energy(G_f1)
        @test length(Σ_f1.retarded) == 1
        @test length(Σ_f1.advanced) == 1
        @test length(Σ_f1.keldysh) == 1
        @test evaluate(Σ_f1, ((x=0.0,),); component=:retarded) == ComplexF64(0, -0.5)
        @test evaluate(Σ_f1, ((x=0.0,),); component=:advanced) == ComplexF64(0, 0.5)
        @test evaluate(Σ_f1, ((x=0.0,),); component=:keldysh) == ComplexF64(0, -1.0)

        # Fermionic p-wave two-body loss reproduces exact -(1/4)(k - q)^2 1-loop self-energy
        S_pw = lindblad_action(ψ(x) * partial(ψ(x), x), γ)
        @test !KC.lower_action(S_pw).has_kernels
        Σ_pw = self_energy(propagator(S_pw, 1; simplify=false))
        @test length(Σ_pw.retarded) == 2
        @test length(Σ_pw.keldysh) == 4
        # Evaluate kinematic factor at (k_x=3, q_x=1): -(1/4)*(3-1)^2 = -1 per diagram, 2 diagrams -> -2
        val_pw = evaluate(Σ_pw, ((x=3.0,), (x=1.0,)); component=:retarded)
        @test isapprox(val_pw, -2.0 + 0.0im; atol=1e-12)

        # Real-boson vanishing equal-time tadpole under simplify=true (simp_sign == 0)
        @qfields ϕ_real::Boson(real=true)
        Σ_real_loss = self_energy(lindblad_action(ϕ_real^2, γ; regularise=false), 1)
        @test isempty(Σ_real_loss.retarded)

        # Multi-parameter action throws instead of silently merging distinct couplings
        @test_throws ArgumentError propagator(S_comb, 1)

        # Condensate-shifted fluctuation sector lowers cleanly (cfields contribute to charge)
        @cfields φ_bg
        S_sh_ok = shift(coherent_action((g // 2) * bar(b)^2 * b^2), b => φ_bg)
        @test !isempty(KC.lower_action(fluctuation_sector(S_sh_ok, 3)).terms)

        # Charge-violating action rejected cleanly at lower_action
        S_bad = coherent_action(g * (b * b * b + bar(b) * bar(b) * bar(b)))
        @test_throws ArgumentError KC.lower_action(S_bad)
    end

    @testset "Showcase 1: O(N) real phi^4 1-loop tadpole & 2PI sunset large-N" begin
        @dims N
        @indices (a, b) in N
        @params λ
        @qfields ϕ::Boson(real=true)

        H_on = (λ / (4 * N)) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b])
        S_on = coherent_action(H_on)

        # 1-loop tadpole: (i/2)(1 + 2/N) δ(a, b)
        Σ1 = self_energy(S_on, 1)
        @test length(Σ1.retarded) == 1
        c1 = only(only(values(Σ1.retarded.diagrams)))
        @test c1.weight == TensorExpr(
            Delta(
                KC.SymIndex(:a, a.space, KC.EXTERNAL_COPY_ID),
                KC.SymIndex(:b, b.space, KC.EXTERNAL_COPY_ID),
            ),
            (KC.ComplexRationals(0, 1 // 2) + KC.ComplexRationals(0, 1) * inv(N)),
        )
        # Leading O(N^0) Hartree tadpole keeps only (i/2) δ(a,b)
        Σ1_lo = filter_large_n(Σ1; dim=N, max_subleading=0)
        c1_lo = only(only(values(Σ1_lo.retarded.diagrams)))
        @test c1_lo.weight == TensorExpr(
            Delta(
                KC.SymIndex(:a, a.space, KC.EXTERNAL_COPY_ID),
                KC.SymIndex(:b, b.space, KC.EXTERNAL_COPY_ID),
            ),
            DimPoly(KC.ComplexRationals(0, 1 // 2)),
        )

        # 2PI sunset at order 2: 7 physical Keldysh diagrams, each scaling as O(N^-1) + O(N^-2)
        Γ2 = twopi_action(S_on, 2)
        Σ2 = self_energy(Γ2; target=ϕ)
        @test length(Σ2.diagrams) == 7
        @test large_n_order(Σ2; dim=N) == -1 // 1
        Σ2_lo = filter_large_n(Σ2; dim=N, max_subleading=0)
        @test length(Σ2_lo.diagrams) == 7
        # Every leading term is purely O(N^-1)
        for w in values(Σ2_lo.diagrams)
            @test large_n_order(w; dim=N) == -1 // 1
            for (_, p) in w.terms
                @test length(KC.ExactCoefficients.poly_terms(p)) == 1
            end
        end
    end

    @testset "Showcase 2: Electron-phonon Yukawa 2PI RPA O(N^0) vs Migdal O(N^-1)" begin
        @dims Ns
        @indices σ in Ns
        @params g_ep
        @qfields ψ::Fermion φ::Boson(real=true)

        S_yuk = coherent_action((g_ep / sqrt(Ns)) * φ * bar(ψ[σ]) * ψ[σ])
        Γ2 = twopi_action(S_yuk, 2)
        Σ_ψ = self_energy(Γ2, ψ)
        Π_φ = self_energy(Γ2, φ)

        @test length(Σ_ψ.diagrams) == 7
        @test length(Π_φ.diagrams) == 7
        # RPA phonon bubble is O(Ns^0) with fermion loop sign -i/2
        @test large_n_order(Π_φ; dim=Ns) == 0 // 1
        for w in values(Π_φ.diagrams)
            @test w == TensorExpr(KC.ComplexRationals(0, -1 // 2))
        end
        # Migdal electron self-energy is O(Ns^-1)
        @test large_n_order(Σ_ψ; dim=Ns) == -1 // 1
    end

    @testset "Showcase 3: Non-local SU(N) fermion Hartree-Fock & evaluate" begin
        @dims Nf
        @indices (α, β) in Nf
        @coords x y
        V = Kernel(:V; symmetric=true)
        @qfields c::Fermion

        H_hf = (1 // 2) * V(x - y) * bar(c[α](x)) * bar(c[β](y)) * c[β](y) * c[α](x)
        S_hf = coherent_action(H_hf)
        Σ_hf = self_energy(S_hf, 1)
        @test length(Σ_hf.retarded) == 1

        # Symbolic substitution Nf => 2
        Σ_hf2 = evaluate(Σ_hf, Nf => 2)
        @test length(Σ_hf2.retarded) == 1

        # Numeric evaluation: (-i/2) * (Nf * V(0) - V(k - q)) at Nf=2, k=1.5, q=0.5
        val = evaluate(Σ_hf, (1.5, 0.5), Nf => 2; kernels=(V=p -> 1.0 / (1.0 + p^2),))
        @test isapprox(val, -0.75im; atol=1e-12)
    end

    @testset "Showcase 4: Hubbard-Stratonovich AsymmetricRAK (arXiv:2610.19083)" begin
        @params h
        @qfields ψ::Boson(charge=1) χ::Boson(charge=2)

        S_hs = coherent_action(
            im * h * (ψ * ψ * bar(χ) + adjoint(ψ * ψ * bar(χ))); basis=AsymmetricRAK()
        )
        Γ2 = twopi_action(S_hs, 2)
        Σ_ψ = self_energy(Γ2, ψ)
        Ω_χ = self_energy(Γ2, χ)
        @test length(Γ2.diagrams) == 10
        @test length(Σ_ψ.diagrams) == 7
        @test length(Ω_χ.diagrams) == 5
    end

    @testset "Showcase 5: Bosonic 2-body loss & elastic collision_kernel directly from QExpr" begin
        @params g γ
        @qfields b::Boson

        S_g = coherent_action((g // 2) * bar(b) * bar(b) * b * b)
        S_γ = lindblad_action(b * b, γ)

        K1 = collision_kernel(S_γ, 1)
        K2 = collision_kernel(S_γ, 2; resolved_only=true)
        Kg = collision_kernel(S_g, 2)

        @test length(K1.terms) == 1
        @test length(K2.terms) == 1
        @test length(Kg.terms) == 1

        # Verify exact 1-loop loss coefficient: -4 * n_k * n_q
        poly1 = only(values(K1.terms))
        @test length(poly1.terms) == 1
        @test only(poly1.terms).second == KC.ComplexRationals(-4, 0)
    end
end
