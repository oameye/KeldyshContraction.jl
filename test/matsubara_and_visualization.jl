using KeldyshContraction
using Test
using SymbolicUtils: SymbolicUtils, @syms, expand
import KeldyshContraction as KC

@testset "3-branch Matsubara-Keldysh contour & Langreth rules" begin
    @testset "ContourBranch enum and MatsubaraKeldyshBlock basics" begin
        @test KC.ContourBranch.Forward != KC.ContourBranch.Backward
        @test KC.ContourBranch.Backward != KC.ContourBranch.Matsubara
        @test KC.ContourBranch.Forward != KC.ContourBranch.Matsubara

        A = KC.MatsubaraKeldyshBlock(
            Boson;
            retarded=1.0 + 0.5im,
            advanced=1.0 - 0.5im,
            lesser=0.2im,
            matsubara=-0.4 + 0.0im,
            right_mixing=0.1 + 0.3im,
            left_mixing=-0.2 + 0.1im,
        )
        @test KC.statistics(A) === Boson
        @test KC.retarded_component(A) == 1.0 + 0.5im
        @test KC.advanced_component(A) == 1.0 - 0.5im
        @test KC.lesser_component(A) == 0.2im
        # Default greater satisfies A^> - A^< = A^R - A^A
        @test KC.greater_component(A) ≈ 0.2im + (1.0 + 0.5im) - (1.0 - 0.5im)
        @test KC.keldysh_component(A) ≈ KC.greater_component(A) + KC.lesser_component(A)
        @test KC.matsubara_component(A) == -0.4 + 0.0im
        @test KC.right_mixing_component(A) == 0.1 + 0.3im
        @test KC.left_mixing_component(A) == -0.2 + 0.1im
        @test A == A
        @test isequal(A, A)
        @test hash(A) == hash(A)
        @test occursin("MatsubaraKeldyshBlock", repr(A))

        # Linear algebra on blocks
        @test (2 * A) ≈ (A + A)
        @test (A - A) ≈ (0 * A)
        @test (-A + A) ≈ (0 * A)

        # Base.eltype, Base.zero, Base.iszero, Base.convert
        @test eltype(A) === ComplexF64
        @test eltype(typeof(A)) === ComplexF64
        Z = @inferred zero(A)
        @test Z == zero(typeof(A))
        @test iszero(Z)
        @test !iszero(A)
        @test Z ≈ (0 * A)

        A_real = KC.MatsubaraKeldyshBlock(
            Boson;
            retarded=1.0,
            advanced=0.5,
            lesser=0.2,
            matsubara=-0.3,
            right_mixing=0.1,
            left_mixing=-0.1,
        )
        @test eltype(A_real) === Float64
        A_cplx = @inferred convert(KC.MatsubaraKeldyshBlock{Boson,ComplexF64}, A_real)
        @test A_cplx isa KC.MatsubaraKeldyshBlock{Boson,ComplexF64}
        @test KC.retarded_component(A_cplx) === ComplexF64(1.0)
        @test convert(typeof(A), A) === A
        @test_throws MethodError convert(KC.MatsubaraKeldyshBlock{Fermion,ComplexF64}, A)

        # ContourBranch indexing & branch_component across all 9 branch pairs
        F_br = KC.ContourBranch.Forward
        B_br = KC.ContourBranch.Backward
        M_br = KC.ContourBranch.Matsubara

        @test @inferred(KC.branch_component(A, F_br, F_br)) ≈
            KC.lesser_component(A) + KC.retarded_component(A)
        @test KC.branch_component(A, F_br, F_br) ≈
            KC.greater_component(A) + KC.advanced_component(A)
        @test @inferred(KC.branch_component(A, B_br, B_br)) ≈
            KC.lesser_component(A) - KC.advanced_component(A)
        @test KC.branch_component(A, B_br, B_br) ≈
            KC.greater_component(A) - KC.retarded_component(A)
        @test KC.branch_component(A, F_br, B_br) == KC.lesser_component(A)
        @test KC.branch_component(A, B_br, F_br) == KC.greater_component(A)
        @test KC.branch_component(A, F_br, M_br) == KC.right_mixing_component(A)
        @test KC.branch_component(A, B_br, M_br) == KC.right_mixing_component(A)
        @test KC.branch_component(A, M_br, F_br) == KC.left_mixing_component(A)
        @test KC.branch_component(A, M_br, B_br) == KC.left_mixing_component(A)
        @test KC.branch_component(A, M_br, M_br) == KC.matsubara_component(A)
        for b1 in (F_br, B_br, M_br), b2 in (F_br, B_br, M_br)
            @test A[b1, b2] == KC.branch_component(A, b1, b2)
        end

        # keldysh_matrix and Keldysh rotation identity L * A_pm * L' == [K R; A 0]
        Kmat = @inferred KC.keldysh_matrix(A)
        @test size(Kmat) == (2, 2)
        @test Kmat[1, 1] ≈ KC.keldysh_component(A)
        @test Kmat[1, 2] == KC.retarded_component(A)
        @test Kmat[2, 1] == KC.advanced_component(A)
        @test iszero(Kmat[2, 2])
        L_rot = (1.0 / sqrt(2.0)) * [1.0 1.0; 1.0 -1.0]
        A_pm = [A[F_br, F_br] A[F_br, B_br]; A[B_br, F_br] A[B_br, B_br]]
        @test L_rot * A_pm * L_rot ≈ Kmat
    end

    @testset "Symbolic generalized Langreth rules & associativity" begin
        @syms aR aA aL aG aM aRM aLM
        @syms bR bA bL bG bM bRM bLM
        @syms cR cA cL cG cM cRM cLM

        A = KC.MatsubaraKeldyshBlock{Boson}(aR, aA, aL, aG, aM, aRM, aLM)
        B = KC.MatsubaraKeldyshBlock{Boson}(bR, bA, bL, bG, bM, bRM, bLM)
        C = KC.MatsubaraKeldyshBlock{Boson}(cR, cA, cL, cG, cM, cRM, cLM)

        AB = KC.langreth_product(A, B)
        @test SymbolicUtils._iszero(expand(KC.retarded_component(AB) - aR * bR))
        @test SymbolicUtils._iszero(expand(KC.advanced_component(AB) - aA * bA))
        @test SymbolicUtils._iszero(expand(KC.matsubara_component(AB) - aM * bM))
        @test SymbolicUtils._iszero(
            expand(KC.right_mixing_component(AB) - (aR * bRM + aRM * bM))
        )
        @test SymbolicUtils._iszero(
            expand(KC.left_mixing_component(AB) - (aM * bLM + aLM * bA))
        )
        @test SymbolicUtils._iszero(
            expand(KC.lesser_component(AB) - (aR * bL + aL * bA - im * aRM * bLM))
        )
        @test SymbolicUtils._iszero(
            expand(KC.greater_component(AB) - (aR * bG + aG * bA - im * aRM * bLM))
        )
        @test SymbolicUtils._iszero(
            expand(
                KC.keldysh_component(AB) -
                (aR * (bG + bL) + (aG + aL) * bA - 2im * aRM * bLM),
            ),
        )

        # Associativity (A ∘ B) ∘ C == A ∘ (B ∘ C) for all 7 components
        lhs = KC.langreth_product(AB, C)
        rhs = KC.langreth_product(A, KC.langreth_product(B, C))
        for accessor in (
            KC.retarded_component,
            KC.advanced_component,
            KC.lesser_component,
            KC.greater_component,
            KC.matsubara_component,
            KC.right_mixing_component,
            KC.left_mixing_component,
        )
            @test SymbolicUtils._iszero(expand(accessor(lhs) - accessor(rhs)))
        end
    end

    @testset "Numerical matrix Langreth convolution & t0 -> -Inf limit" begin
        A = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=ComplexF64[1.0 + 0.2im 0.3; 0.0 0.8 - 0.1im],
            advanced=ComplexF64[1.0 - 0.2im 0.0; 0.3 0.8 + 0.1im],
            lesser=ComplexF64[0.1im 0.2; -0.2 0.3im],
            matsubara=ComplexF64[-0.5 0.1; 0.1 -0.6],
            right_mixing=ComplexF64[0.2 + 0.1im -0.1; 0.05 0.3 - 0.2im],
            left_mixing=ComplexF64[-0.1 + 0.2im 0.15; 0.25 0.1 + 0.05im],
        )
        B = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=ComplexF64[0.7 - 0.1im 0.15; 0.0 0.9 + 0.2im],
            advanced=ComplexF64[0.7 + 0.1im 0.0; 0.15 0.9 - 0.2im],
            lesser=ComplexF64[0.25im -0.1; 0.1 0.15im],
            matsubara=ComplexF64[-0.4 0.05; 0.05 -0.7],
            right_mixing=ComplexF64[0.1 - 0.2im 0.2; -0.1 0.15 + 0.1im],
            left_mixing=ComplexF64[0.3 + 0.05im -0.05; 0.1 0.2 - 0.1im],
        )
        dt = 0.05
        dtau = 0.1
        AB = @inferred KC.langreth_convolution(A, B; dt=dt, dtau=dtau)
        @test KC.retarded_component(AB) ≈
            dt * (KC.retarded_component(A) * KC.retarded_component(B))
        @test KC.advanced_component(AB) ≈
            dt * (KC.advanced_component(A) * KC.advanced_component(B))
        @test KC.matsubara_component(AB) ≈
            dtau * (KC.matsubara_component(A) * KC.matsubara_component(B))
        # Exact identity C^> - C^< = C^R - C^A is preserved even with non-zero mixing!
        @test (KC.greater_component(AB) - KC.lesser_component(AB)) ≈
            (KC.retarded_component(AB) - KC.advanced_component(AB))

        # t0 -> -Inf limit: zero mixing recovers standard 2-branch Keldysh Langreth rules
        A_inf = @inferred KC.asymptotic_keldysh_block(A)
        B_inf = @inferred KC.asymptotic_keldysh_block(B)
        AB_inf = @inferred KC.langreth_convolution(A_inf, B_inf; dt=dt, dtau=dtau)
        @test iszero(KC.right_mixing_component(AB_inf))
        @test iszero(KC.left_mixing_component(AB_inf))
        @test KC.lesser_component(AB_inf) ≈
            dt * (
            KC.retarded_component(A) * KC.lesser_component(B) +
            KC.lesser_component(A) * KC.advanced_component(B)
        )
        @test KC.keldysh_component(AB_inf) ≈
            dt * (
            KC.retarded_component(A) * KC.keldysh_component(B) +
            KC.keldysh_component(A) * KC.advanced_component(B)
        )
        # Difference between full 3-branch and 2-branch is exactly the vertical-leg term
        @test (KC.lesser_component(AB) - KC.lesser_component(AB_inf)) ≈
            (-im * dtau) * (KC.right_mixing_component(A) * KC.left_mixing_component(B))

        # Matrix associativity of langreth_convolution: (A ∘ B) ∘ C ≈ A ∘ (B ∘ C)
        C_mat = KC.MatsubaraKeldyshBlock(
            Fermion;
            retarded=ComplexF64[0.5 + 0.1im -0.2; 0.1 0.6 - 0.05im],
            advanced=ComplexF64[0.5 - 0.1im 0.1; -0.2 0.6 + 0.05im],
            lesser=ComplexF64[0.05im 0.12; -0.08 0.2im],
            matsubara=ComplexF64[-0.3 0.04; 0.04 -0.45],
            right_mixing=ComplexF64[0.15 - 0.05im 0.08; -0.06 0.1 + 0.12im],
            left_mixing=ComplexF64[0.09 + 0.1im -0.07; 0.11 0.05 - 0.04im],
        )
        lhs_mat = KC.langreth_convolution(AB, C_mat; dt=dt, dtau=dtau)
        rhs_mat = KC.langreth_convolution(
            A, KC.langreth_convolution(B, C_mat; dt=dt, dtau=dtau); dt=dt, dtau=dtau
        )
        @test lhs_mat ≈ rhs_mat

        # Matrix keldysh_matrix keeps 2x2 block structure rather than concatenating
        Kmat_block = @inferred KC.keldysh_matrix(A)
        @test size(Kmat_block) == (2, 2)
        @test Kmat_block[1, 1] ≈ KC.keldysh_component(A)
        @test Kmat_block[1, 2] == KC.retarded_component(A)
        @test Kmat_block[2, 1] == KC.advanced_component(A)
        @test iszero(Kmat_block[2, 2])
        @test size(Kmat_block[2, 2]) == size(KC.retarded_component(A))

        # Rectangular real-time (Nt=2) vs Matsubara (Ntau=3) grids
        A_rect = KC.MatsubaraKeldyshBlock(
            Boson;
            retarded=ComplexF64[1.0 + 0.1im 0.2; 0.0 0.9 - 0.1im],
            advanced=ComplexF64[1.0 - 0.1im 0.0; 0.2 0.9 + 0.1im],
            lesser=ComplexF64[0.1im 0.05; -0.05 0.2im],
            matsubara=ComplexF64[-0.5 0.1 0.0; 0.1 -0.6 0.05; 0.0 0.05 -0.4],
        )
        @test size(KC.right_mixing_component(A_rect)) == (2, 3)
        @test size(KC.left_mixing_component(A_rect)) == (3, 2)
        @test iszero(KC.right_mixing_component(A_rect))
        @test iszero(KC.left_mixing_component(A_rect))

        B_rect = KC.MatsubaraKeldyshBlock(
            Boson;
            retarded=ComplexF64[0.8 + 0.2im 0.1; 0.0 0.7 - 0.1im],
            advanced=ComplexF64[0.8 - 0.2im 0.0; 0.1 0.7 + 0.1im],
            lesser=ComplexF64[0.15im 0.02; -0.02 0.1im],
            matsubara=ComplexF64[-0.3 0.02 0.0; 0.02 -0.4 0.01; 0.0 0.01 -0.5],
            right_mixing=ComplexF64[0.1 0.2 0.3; 0.4 0.5 0.6],
            left_mixing=ComplexF64[0.1 0.4; 0.2 0.5; 0.3 0.6],
        )
        AB_rect = @inferred KC.langreth_convolution(A_rect, B_rect; dt=dt, dtau=dtau)
        @test size(KC.retarded_component(AB_rect)) == (2, 2)
        @test size(KC.matsubara_component(AB_rect)) == (3, 3)
        @test size(KC.right_mixing_component(AB_rect)) == (2, 3)
        @test size(KC.left_mixing_component(AB_rect)) == (3, 2)
        @test (KC.greater_component(AB_rect) - KC.lesser_component(AB_rect)) ≈
            (KC.retarded_component(AB_rect) - KC.advanced_component(AB_rect))

        Z_rect = @inferred zero(B_rect)
        @test size(KC.right_mixing_component(Z_rect)) == (2, 3)
        @test size(KC.left_mixing_component(Z_rect)) == (3, 2)
        @test iszero(Z_rect)

        # Shape guards on inconsistent matrix / non-matrix array sizes
        @test_throws DimensionMismatch KC.MatsubaraKeldyshBlock(
            Boson;
            retarded=zeros(ComplexF64, 2, 2),
            advanced=zeros(ComplexF64, 2, 2),
            lesser=zeros(ComplexF64, 2, 2),
            matsubara=zeros(ComplexF64, 3, 3),
            right_mixing=zeros(ComplexF64, 2, 2),
            left_mixing=zeros(ComplexF64, 3, 2),
        )
        @test_throws ArgumentError KC.MatsubaraKeldyshBlock(
            Boson;
            retarded=zeros(ComplexF64, 2),
            advanced=zeros(ComplexF64, 2),
            lesser=zeros(ComplexF64, 2),
            matsubara=zeros(ComplexF64, 3),
        )
    end

    @testset "KMS boundary conditions for Boson and Fermion" begin
        @test KC.kms_statistics_sign(Boson) == 1
        @test KC.kms_statistics_sign(Fermion) == -1

        ω = 1.7
        β = 2.3
        t = 0.8
        t0 = 0.0
        τ_neg = -0.6

        for S in (Boson, Fermion)
            ξ = KC.kms_statistics_sign(S)
            n = 1.0 / (exp(β * ω) - ξ)
            G_greater(t1, t2) = -im * (1.0 + ξ * n) * exp(-im * ω * (t1 - t2))
            G_lesser(t1, t2) = -im * ξ * n * exp(-im * ω * (t1 - t2))
            # Stefanucci & van Leeuwen convention: G^M(τ) = -i G(t0 - iτ, t0) (real for free mode)
            G_M(τ) = τ >= 0 ? -(1.0 + ξ * n) * exp(-ω * τ) : -ξ * n * exp(-ω * τ)
            G_rm(t1, τ) = -im * ξ * n * exp(-im * ω * (t1 - t0)) * exp(ω * τ)
            G_lm(τ, t2) = -im * (1.0 + ξ * n) * exp(-ω * τ) * exp(-im * ω * (t0 - t2))

            @test KC.check_kms_boundary(S, G_M(τ_neg), G_M(τ_neg + β))
            # Opposite statistics must fail KMS check
            OtherS = S === Boson ? Fermion : Boson
            @test !KC.check_kms_boundary(OtherS, G_M(τ_neg), G_M(τ_neg + β))

            @test KC.check_kms_boundary(
                S;
                gm_tau=G_M(τ_neg),
                gm_tau_plus_beta=G_M(τ_neg + β),
                g_rm_0=G_rm(t, 0.0),
                g_lesser_t0=G_lesser(t, t0),
                g_rm_beta=G_rm(t, β),
                g_greater_t0=G_greater(t, t0),
                g_lm_0=G_lm(0.0, t),
                g_greater_t0_left=G_greater(t0, t),
                g_lm_beta=G_lm(β, t),
                g_lesser_t0_left=G_lesser(t0, t),
            )

            # Half-supplied boundary pair must throw ArgumentError
            @test_throws ArgumentError KC.check_kms_boundary(
                S; gm_tau=G_M(τ_neg), gm_tau_plus_beta=G_M(τ_neg + β), g_rm_0=G_rm(t, 0.0)
            )
            @test_throws ArgumentError KC.check_kms_boundary(
                S; gm_tau=G_M(τ_neg), gm_tau_plus_beta=G_M(τ_neg + β), g_lm_beta=G_lm(β, t)
            )
        end

        # FieldFamily overloads, including FieldFamily{Mixed}
        @qfields ϕ_kms::Boson ψ_kms::Fermion
        ϕ_mix = KC.promote_family(Mixed, ϕ_kms)
        ψ_mix = KC.promote_family(Mixed, ψ_kms)
        @test KC.kms_statistics_sign(ϕ_kms) == 1
        @test KC.kms_statistics_sign(ψ_kms) == -1
        @test KC.kms_statistics_sign(ϕ_mix) == 1
        @test KC.kms_statistics_sign(ψ_mix) == -1

        for (fam, other_fam, ξ) in
            ((ϕ_kms, ψ_kms, 1), (ψ_kms, ϕ_kms, -1), (ϕ_mix, ψ_mix, 1), (ψ_mix, ϕ_mix, -1))
            n = 1.0 / (exp(β * ω) - ξ)
            G_greater(t1, t2) = -im * (1.0 + ξ * n) * exp(-im * ω * (t1 - t2))
            G_lesser(t1, t2) = -im * ξ * n * exp(-im * ω * (t1 - t2))
            G_M(τ) = τ >= 0 ? -(1.0 + ξ * n) * exp(-ω * τ) : -ξ * n * exp(-ω * τ)
            G_rm(t1, τ) = -im * ξ * n * exp(-im * ω * (t1 - t0)) * exp(ω * τ)
            G_lm(τ, t2) = -im * (1.0 + ξ * n) * exp(-ω * τ) * exp(-im * ω * (t0 - t2))

            @test @inferred(KC.check_kms_boundary(fam, G_M(τ_neg), G_M(τ_neg + β)))
            @test !KC.check_kms_boundary(other_fam, G_M(τ_neg), G_M(τ_neg + β))
            @test KC.check_kms_boundary(
                fam;
                gm_tau=G_M(τ_neg),
                gm_tau_plus_beta=G_M(τ_neg + β),
                g_rm_0=G_rm(t, 0.0),
                g_lesser_t0=G_lesser(t, t0),
                g_rm_beta=G_rm(t, β),
                g_greater_t0=G_greater(t, t0),
                g_lm_0=G_lm(0.0, t),
                g_greater_t0_left=G_greater(t0, t),
                g_lm_beta=G_lm(β, t),
                g_lesser_t0_left=G_lesser(t0, t),
            )
        end
    end
end

@testset "Feynman diagram visualization (TikZ, DOT, SVG)" begin
    @qfields ϕ::Boson ψ::Fermion
    c, q = ϕ[Classical], ϕ[Quantum]
    L_b = InteractionLagrangian(
        -(
            (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) +
            (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
        ),
        :g,
    )
    G_b = DressedPropagator(L_b, Val(1), Val(3))
    Σ_b = SelfEnergy(G_b)
    Γ2_b = TwoPIEffectiveAction(L_b, Val(1), Val(2))

    # Bosonic DressedPropagator & SelfEnergy (includes self-loop tadpole)
    tikz_G = @inferred KC.to_tikz(G_b; component=:retarded)
    @test occursin("\\begin{tikzpicture}", tikz_G)
    @test occursin("\\begin{feynman}", tikz_G)
    @test occursin("boson", tikz_G)
    @test occursin("loop", tikz_G)
    @test occursin("\\end{tikzpicture}", tikz_G)

    tikz_standalone = KC.to_tikz(
        Σ_b; component=:retarded, standalone=true, boson_style="scalar"
    )
    @test occursin("\\documentclass", tikz_standalone)
    @test occursin("tikz-feynman", tikz_standalone)
    @test occursin("scalar", tikz_standalone)

    dot_G = @inferred KC.to_dot(G_b; component=:retarded)
    @test occursin("digraph \"FeynmanDiagram\"", dot_G)
    @test occursin("style=dashed", dot_G)
    @test occursin("->", dot_G)

    svg_G = @inferred KC.to_svg(G_b; component=:retarded)
    @test startswith(svg_G, "<svg ")
    @test endswith(svg_G, "</svg>")
    @test occursin("stroke-dasharray", svg_G)
    @test occursin("<path ", svg_G) # tadpole loop

    # MIME"image/svg+xml" show method
    svg_mime = sprint(show, MIME("image/svg+xml"), Σ_b)
    @test startswith(svg_mime, "<svg ")
    @test endswith(svg_mime, "</svg>")

    # Topologies & single Diagram / Edge / Contraction
    topos = topologies(KC.retarded_component(G_b))
    @test occursin("\\begin{tikzpicture}", KC.to_tikz(topos))
    @test occursin("digraph ", KC.to_dot(topos))
    @test startswith(KC.to_svg(topos), "<svg ")

    d_first, coeff_first = first(KC.retarded_component(G_b))
    e_first = first(KC.contractions(d_first))
    c_first = KC.Contraction(KC.fields(e_first))
    @test occursin("\\begin{tikzpicture}", KC.to_tikz(d_first))
    @test occursin("coeff =", KC.to_tikz(d_first => coeff_first))
    @test occursin("\\begin{tikzpicture}", KC.to_tikz(e_first))
    @test occursin("\\begin{tikzpicture}", KC.to_tikz(c_first))
    @test occursin("digraph ", KC.to_dot(e_first))
    @test startswith(KC.to_svg(c_first), "<svg ")

    # 2PI effective action (vacuum multi-edge / tadpole diagram)
    @test occursin("Γ2", KC.to_tikz(Γ2_b))
    @test occursin("digraph ", KC.to_dot(Γ2_b))
    @test startswith(KC.to_svg(Γ2_b), "<svg ")

    # Mixed Boson-Fermion interaction (tests both boson & fermion line styling + multi-edge bending)
    ψ1, ψ2 = ψ[One], ψ[Two]
    L_bf = InteractionLagrangian(
        (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (bar(c) * q + bar(q) * c) +
        (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (bar(c) * c + bar(q) * q),
        :g_bf,
    )
    Σ_bf = SelfEnergy(L_bf, Val(2), Val(5); target=ψ)
    tikz_bf = KC.to_tikz(Σ_bf; component=:retarded)
    @test occursin("fermion", tikz_bf)
    @test occursin("boson", tikz_bf)
    @test occursin("bend", tikz_bf)

    dot_bf = KC.to_dot(Σ_bf; component=:retarded)
    @test occursin("arrowhead=normal", dot_bf)
    @test occursin("style=dashed", dot_bf)

    svg_bf = KC.to_svg(Σ_bf; component=:retarded)
    @test occursin("<polygon ", svg_bf) # fermionic arrow
    @test occursin("stroke-dasharray", svg_bf) # bosonic line

    # Invalid component throws ArgumentError
    @test_throws ArgumentError KC.to_tikz(G_b; component=:invalid)
    @test_throws ArgumentError KC.to_dot(G_b; component=:invalid)
    @test_throws ArgumentError KC.to_svg(G_b; component=:invalid)

    # Counter-propagating multi-edges must bend to opposite sides (distinct Bezier control points)
    v1 = KC.Bulk(1)
    v2 = KC.Bulk(2)
    e_fwd = KC.Edge(c(v2), bar(q)(v1)) # source=v1 -> target=v2
    e_bwd = KC.Edge(c(v1), bar(q)(v2)) # source=v2 -> target=v1
    d_bubble = KC.Diagram(KC.Edge{Boson}[e_fwd, e_bwd], Val(2), Val(1))
    tikz_bubble = KC.to_tikz(d_bubble)
    # For counter-propagating edges (v1 -> v2 and v2 -> v1), using the same TikZ bend side
    # (both bend left or both bend right) arcs them onto opposite physical sides of the chord.
    @test count("bend left=", tikz_bubble) == 2 || count("bend right=", tikz_bubble) == 2
    svg_bubble = KC.to_svg(d_bubble)
    q_matches = collect(eachmatch(r"Q ([0-9.\-]+) ([0-9.\-]+)", svg_bubble))
    @test length(q_matches) == 2
    cy1 = parse(Float64, q_matches[1].captures[2])
    cy2 = parse(Float64, q_matches[2].captures[2])
    @test !isapprox(cy1, cy2; atol=1.0)

    # Empty diagram collection handling
    empty_ds = KC.Diagrams{KC.ComplexRationals,Boson,1,0}()
    @test occursin("empty", KC.to_tikz(empty_ds))
    @test occursin("digraph \"FeynmanDiagram\"", KC.to_dot(empty_ds))
    @test occursin("empty diagram", KC.to_svg(empty_ds))

    # Special-character escaping & Greek mapping in LaTeX, DOT, and SVG/XML
    @qfields api_ϕ::Boson
    e_us = KC.Edge(api_ϕ[Classical](v2), bar(api_ϕ[Quantum])(v1))
    tikz_esc = KC.to_tikz(e_us; caption="a_b#c\$d%e&f^g~h{i}\\j")
    @test occursin("G^{R}_{\\mathrm{api\\_}\\phi}", tikz_esc)
    @test !occursin("\\mathrm{ϕ}", tikz_esc)
    @test occursin("\\#", tikz_esc)
    @test occursin("\\\$", tikz_esc)
    @test occursin("\\%", tikz_esc)
    @test occursin("\\&", tikz_esc)
    @test occursin("\\textasciicircum{}", tikz_esc)
    @test occursin("\\textasciitilde{}", tikz_esc)
    @test occursin("\\{i\\}", tikz_esc)
    @test occursin("\\textbackslash{}", tikz_esc)

    # Pure Greek symbols map directly to LaTeX math commands without \mathrm
    @qfields Φ::Boson Ψ::Fermion
    tikz_phi = KC.to_tikz(KC.Edge(ϕ[Classical](v2), bar(ϕ[Quantum])(v1)))
    @test occursin("G^{R}_{\\phi}", tikz_phi)
    @test !occursin("\\mathrm{ϕ}", tikz_phi)
    tikz_psi = KC.to_tikz(KC.Edge(ψ[One](v2), bar(ψ[Two])(v1)))
    @test occursin("G^{K}_{\\psi}", tikz_psi)
    tikz_Phi = KC.to_tikz(KC.Edge(Φ[Classical](v2), bar(Φ[Quantum])(v1)))
    @test occursin("G^{R}_{\\Phi}", tikz_Phi)
    tikz_Psi = KC.to_tikz(KC.Edge(Ψ[One](v2), bar(Ψ[One])(v1)))
    @test occursin("G^{R}_{\\Psi}", tikz_Psi)

    # Momentum LaTeX formatting (Unicode subscripts & special characters)
    e_mom = KC.Edge(
        KC.Edge(ϕ[Classical](v2), bar(ϕ[Quantum])(v1)),
        KC.Momenta([1, -1], [KC.Momentum(0), KC.Momentum(1)]),
    )
    tikz_mom = KC.to_tikz(e_mom)
    @test occursin("G^{R}_{\\phi}(k - q_{1})", tikz_mom)
    @test !occursin("q₁", tikz_mom)
    @test KC._format_latex_momentum("k_ext#1\$a") == "k\\_ext\\#1\\\$a"

    # Majorana fermion component labels (symmetric Keldysh basis) and arrowless styling
    χ = KC.real_field(:χ, Fermion)
    χ1, χ2 = χ[One], χ[Two]
    c_maj_K = KC.Contraction(χ1(v2), χ1(v1))
    c_maj_R = KC.Contraction(χ1(v2), χ2(v1))
    c_maj_A = KC.Contraction(χ2(v2), χ1(v1))
    c_maj_0 = KC.Contraction(χ2(v2), χ2(v1))
    @test occursin("G^{K}_{\\chi}", KC.to_tikz(c_maj_K))
    @test occursin("G^{R}_{\\chi}", KC.to_tikz(c_maj_R))
    @test occursin("G^{A}_{\\chi}", KC.to_tikz(c_maj_A))
    @test occursin("G^{22}_{\\chi}", KC.to_tikz(c_maj_0))
    @test occursin("plain", KC.to_tikz(c_maj_R))
    @test !occursin("fermion", KC.to_tikz(c_maj_R))
    @test occursin("arrowhead=none", KC.to_dot(c_maj_R))
    @test !occursin("<polygon ", KC.to_svg(c_maj_R))

    # Anomalous Nambu contractions use F and \bar{F} (F̄ in plain labels)
    c_anom_K = KC.Contraction(ψ1(v2), ψ1(v1))
    c_anom_R = KC.Contraction(ψ1(v2), ψ2(v1))
    c_anom_A = KC.Contraction(ψ2(v2), ψ1(v1))
    c_anom_0 = KC.Contraction(ψ2(v2), ψ2(v1))
    @test occursin("F^{K}_{\\psi}", KC.to_tikz(c_anom_K))
    @test occursin("F^{R}_{\\psi}", KC.to_tikz(c_anom_R))
    @test occursin("F^{A}_{\\psi}", KC.to_tikz(c_anom_A))
    @test occursin("F^{22}_{\\psi}", KC.to_tikz(c_anom_0))
    @test occursin("F_ψ^R", KC.to_dot(c_anom_R))

    c_abar_K = KC.Contraction(bar(ψ2)(v2), bar(ψ2)(v1))
    c_abar_R = KC.Contraction(bar(ψ2)(v2), bar(ψ1)(v1))
    c_abar_A = KC.Contraction(bar(ψ1)(v2), bar(ψ2)(v1))
    c_abar_0 = KC.Contraction(bar(ψ1)(v2), bar(ψ1)(v1))
    @test occursin("\\bar{F}^{K}_{\\psi}", KC.to_tikz(c_abar_K))
    @test occursin("\\bar{F}^{R}_{\\psi}", KC.to_tikz(c_abar_R))
    @test occursin("\\bar{F}^{A}_{\\psi}", KC.to_tikz(c_abar_A))
    @test occursin("\\bar{F}^{11}_{\\psi}", KC.to_tikz(c_abar_0))
    @test occursin("F̄_ψ^R", KC.to_dot(c_abar_R))

    c_banom_R = KC.Contraction(c(v2), q(v1))
    c_babar_R = KC.Contraction(bar(c)(v2), bar(q)(v1))
    @test occursin("F^{R}_{\\phi}", KC.to_tikz(c_banom_R))
    @test occursin("\\bar{F}^{R}_{\\phi}", KC.to_tikz(c_babar_R))

    # Complex boson (arrows) vs real self-conjugate boson (no arrows)
    e_cplx_b = KC.Edge(c(v2), bar(q)(v1))
    @test occursin("charged boson", KC.to_tikz(e_cplx_b))
    @test occursin("charged scalar", KC.to_tikz(e_cplx_b; boson_style="scalar"))
    @test occursin("arrowhead=normal", KC.to_dot(e_cplx_b))
    @test !occursin("arrowhead=none", KC.to_dot(e_cplx_b))
    @test occursin("<polygon ", KC.to_svg(e_cplx_b))

    e_cplx_loop = KC.Edge(c(v1), bar(c)(v1))
    @test occursin("<polygon ", KC.to_svg(e_cplx_loop))

    φ_real = KC.real_field(:φ, Boson)
    e_real_b = KC.Edge(φ_real[Classical](v2), φ_real[Quantum](v1))
    @test occursin("G^{R}_{\\varphi}", KC.to_tikz(e_real_b))
    @test !occursin("charged boson", KC.to_tikz(e_real_b))
    @test occursin("boson", KC.to_tikz(e_real_b))
    @test occursin("arrowhead=none", KC.to_dot(e_real_b))
    @test !occursin("arrowhead=normal", KC.to_dot(e_real_b))
    @test !occursin("<polygon ", KC.to_svg(e_real_b))

    e_real_loop = KC.Edge(φ_real[Classical](v1), φ_real[Classical](v1))
    @test !occursin("<polygon ", KC.to_svg(e_real_loop))

    # Narrowed Dict signatures reject unrelated Dict types
    @test_throws MethodError KC.to_tikz(Dict("a" => 1))
    @test_throws MethodError KC.to_dot(Dict("a" => 1))
    @test_throws MethodError KC.to_svg(Dict("a" => 1))

    dot_esc = KC.to_dot(e_us; graph_name="My \"Graph\" 1")
    @test occursin("digraph \"My \\\"Graph\\\" 1\"", dot_esc)

    svg_esc = KC.to_svg(e_us; caption="a < b & c > 'd' \"e\"")
    @test occursin("a &lt; b &amp; c &gt; &apos;d&apos; &quot;e&quot;", svg_esc)
end
