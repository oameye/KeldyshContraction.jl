using Test
using KeldyshContraction
using KeldyshContraction:
    BubbleMode,
    CeTZ,
    ContourPM,
    Delta,
    DiracGamma,
    LaTeX,
    Metric,
    OTOCContour,
    QuenchedDisorder,
    RightMixing,
    SelfEnergyMode,
    Wightman,
    contract_vacuum,
    down,
    edges,
    k_convolution,
    restrict_contour,
    sector,
    shift_momentum,
    terms,
    up,
    ward_reduce,
    Forward,
    KeldyshContour,
    KonstantinovPerelContour,
    at_branch,
    contract_tensors,
    component,
    ContourGrid,
    langreth_convolution,
    render

const KC = KeldyshContraction

@testset "PR 4: Specialized Domains, OTOC, Lattice FFT, Curried Pipelines & CeTZ" begin
    @testset "1. Built-in DiracGamma & d-Dimensional Clifford Trace Reduction" begin
        @dims d ds
        @indices (μ, ν, ρ, σ, τ, λ) in Lorentz(d) (α, β, γ, δ, ε, ζ) in Spinor(ds)

        # 1a. Odd Dirac traces vanish identically in every dimension
        @test iszero(contract_tensors(DiracGamma(up(μ), α, α)))
        tr3 = DiracGamma(up(μ), α, β) * DiracGamma(up(ν), β, γ) * DiracGamma(up(ρ), γ, α)
        @test iszero(contract_tensors(tr3))

        # 1b. Tr(γ^μ γ^ν) = ds * η^{μν}
        tr2 = DiracGamma(up(μ), α, β) * DiracGamma(up(ν), β, α)
        res2 = contract_tensors(tr2)
        @test res2 == ds * Metric(up(μ), up(ν))

        # 1c. Tr(γ^μ γ_μ) = d * ds and γ^μ γ_μ = d * δ
        tr2_c = DiracGamma(up(μ), α, β) * DiracGamma(down(μ), β, α)
        @test contract_tensors(tr2_c) == KC.TensorExpr(d * ds)

        open_gg = DiracGamma(up(μ), α, β) * DiracGamma(down(μ), β, γ)
        @test contract_tensors(open_gg) == d * Delta(α, γ)

        # 1d. γ^μ γ^ν γ_μ = (2 - d) γ^ν and γ^μ γ^ν γ^ρ γ_μ = 4 η^{νρ} δ + (d - 4) γ^ν γ^ρ
        g_sand =
            DiracGamma(up(μ), α, β) * DiracGamma(up(ν), β, γ) * DiracGamma(down(μ), γ, δ)
        @test contract_tensors(g_sand) == (2 - d) * DiracGamma(up(ν), α, δ)

        g_sand2 =
            DiracGamma(up(μ), α, β) *
            DiracGamma(up(ν), β, γ) *
            DiracGamma(up(ρ), γ, δ) *
            DiracGamma(down(μ), δ, ε)
        expected_sand2 =
            4 * Metric(up(ν), up(ρ)) * Delta(α, ε) +
            (d - 4) * DiracGamma(up(ν), α, γ) * DiracGamma(up(ρ), γ, ε)
        @test contract_tensors(g_sand2) == expected_sand2

        # 1e. 4-gamma trace: Tr(γ^μ γ^ν γ^ρ γ^σ) = ds (η^{μν}η^{ρσ} - η^{μρ}η^{νσ} + η^{μσ}η^{νρ})
        tr4 =
            DiracGamma(up(μ), α, β) *
            DiracGamma(up(ν), β, γ) *
            DiracGamma(up(ρ), γ, δ) *
            DiracGamma(up(σ), δ, α)
        res4 = contract_tensors(tr4)
        expected4 =
            ds * (
                Metric(up(μ), up(ν)) * Metric(up(ρ), up(σ)) -
                Metric(up(μ), up(ρ)) * Metric(up(ν), up(σ)) +
                Metric(up(μ), up(σ)) * Metric(up(ν), up(ρ))
            )
        @test res4 == expected4

        # 1f. 6-gamma trace contracted with η_{μν} η_{ρσ} η_{τλ} = d^3 * ds
        tr6 =
            DiracGamma(up(μ), α, β) *
            DiracGamma(down(μ), β, γ) *
            DiracGamma(up(ρ), γ, δ) *
            DiracGamma(down(ρ), δ, ε) *
            DiracGamma(up(τ), ε, ζ) *
            DiracGamma(down(τ), ζ, α)
        @test contract_tensors(tr6) == KC.TensorExpr(d^3 * ds)

        # 1g. Exact 6-gamma uncontracted trace has 15 pairings (5!! = 15)
        tr6_free =
            DiracGamma(up(μ), α, β) *
            DiracGamma(up(ν), β, γ) *
            DiracGamma(up(ρ), γ, δ) *
            DiracGamma(up(σ), δ, ε) *
            DiracGamma(up(τ), ε, ζ) *
            DiracGamma(up(λ), ζ, α)
        res6_free = contract_tensors(tr6_free)
        @test length(res6_free.terms) == 15

        # 1h. Seamless QED Ward-Takahashi identity with built-in DiracGamma
        @params e::Real
        @qfields ψ::Fermion
        J_mu = bar(ψ)[α] * DiracGamma(up(μ), α, β) * ψ[β]
        J_nu = bar(ψ)[γ] * DiracGamma(up(ν), γ, δ) * ψ[δ]
        rule_dirac = KC.MatrixPropagatorRule(ψ)
        Π_qed = correlator(
            zero(KC.QExpr), (J_mu, J_nu), 0; propagators=rule_dirac, basis=ContourPM()
        )
        @test !isempty(Π_qed)
        q_dot_Π = KC.momentum(:q)[down(μ)] * Π_qed
        @test iszero(ward_reduce(q_dot_Π, :q))

        # 1i. Display formatting of DiracGamma (respecting contravariant vs covariant Lorentz index)
        @test occursin("γ(^μ", string(DiracGamma(up(μ), α, β)))
        @test occursin("γ(μ", string(DiracGamma(down(μ), α, β)))
        @test occursin(
            "\\gamma^{\\mu}",
            String(render(bar(ψ)[α] * DiracGamma(up(μ), α, β) * ψ[β], LaTeX)),
        )
        @test occursin(
            "\\gamma_{\\mu",
            String(render(bar(ψ)[α] * DiracGamma(down(μ), α, β) * ψ[β], LaTeX)),
        )
    end

    @testset "2. First-Class OTOCContour(k), Algebraic Inter-Fold RAK Pruning & ContourBlock" begin
        c2 = OTOCContour(2)
        c3 = OTOCContour(3)
        @test c2 == OTOCContour()
        @test length(KC.branches(c2)) == 4
        @test length(KC.branches(c3)) == 6
        @test !any(b -> KC.is_imaginary(c2, b), KC.branches(c2))
        @test KC.default_basis(c2) == KC.DefaultBasis()
        @test KC.block_components(c2) ==
            (:retarded, :advanced, :lesser, :greater, :wightman_12, :wightman_21)

        # Causal ordering along the 2-fold contour: 1+ < 1- < 2+ < 2-
        b1p, b1m, b2p, b2m = KC.branches(c2)
        @test KC.contour_order(c2, b1p, b1m) == -1
        @test KC.contour_order(c2, b1m, b2p) == -1
        @test KC.contour_order(c2, b2p, b2m) == -1
        @test KC.contour_order(c2, b2m, b1p) == 1
        @test KC.branch_sign(c2, b1p) == 1
        @test KC.branch_sign(c2, b1m) == -1
        @test KC.branch_sign(c2, b2p) == 1
        @test KC.branch_sign(c2, b2m) == -1

        # Ergonomic fold syntax: ϕ[Classical, 2], at_branch(bar(ψ), 1; fold=2), ϕ[Forward, 2]
        @qfields ϕ::RealBoson ψ::Fermion
        ϕ_c1 = ϕ[Classical, 1]
        ϕ_q1 = ϕ[Quantum, 1]
        ϕ_c2 = ϕ[Classical, 2]
        ϕ_q2 = ϕ[Quantum, 2]
        @test ϕ_c2.branch.fold == Int16(2)
        @test occursin("f2", string(ϕ_c2))
        @test ϕ[Forward, 2].branch == b2p
        @test bar(ψ)[Forward, 2].branch == b2p
        @test at_branch(bar(ψ), 1; fold=2).branch.fold == Int16(2)
        @test at_branch(ϕ, Forward; fold=2).branch == b2p
        @test at_branch(ϕ, Classical; fold=2) == ϕ_c2
        @test_throws ArgumentError KC.BranchId(Forward; fold=0)
        @test_throws ArgumentError ϕ[Classical, 0]
        @test_throws ArgumentError ψ[Classical]
        @test_throws ArgumentError ψ[Quantum]
        @test_throws ArgumentError ϕ[1]
        @test_throws ArgumentError ψ[1, 2]

        # Algebraic inter-fold RAK pruning (bosons): ONLY cl-cl Wightman survives!
        S_free = zero(KC.QExpr)
        G_cc = physical_project(correlator(S_free, (ϕ_c1, ϕ_c2), 0; contour=c2))
        G_qq = physical_project(correlator(S_free, (ϕ_q1, ϕ_q2), 0; contour=c2))
        G_cq = physical_project(correlator(S_free, (ϕ_c1, ϕ_q2), 0; contour=c2))
        G_qc = physical_project(correlator(S_free, (ϕ_q1, ϕ_c2), 0; contour=c2))
        @test !isempty(G_cc)
        spec_cc = only(edges(only(terms(G_cc)))).spec
        @test spec_cc.component === KC.PropagatorComponent.Wightman
        @test spec_cc.fold_pair == (Int16(1), Int16(2))
        @test iszero(G_qq)
        @test iszero(G_cq)
        @test iszero(G_qc)

        # Algebraic inter-fold RAK pruning (Larkin-Ovchinnikov fermions):
        # ψ_1 (symmetric) & ψ̄_2 (symmetric) survive; antisymmetric components vanish!
        ψ_1_f1 = at_branch(ψ, 1; fold=1)
        ψ_2_f1 = at_branch(ψ, 2; fold=1)
        ψb_1_f2 = at_branch(bar(ψ), 1; fold=2)
        ψb_2_f2 = at_branch(bar(ψ), 2; fold=2)
        @test !isempty(
            physical_project(correlator(S_free, (ψ_1_f1, ψb_2_f2), 0; contour=c2))
        )
        @test iszero(physical_project(correlator(S_free, (ψ_1_f1, ψb_1_f2), 0; contour=c2)))
        @test iszero(physical_project(correlator(S_free, (ψ_2_f1, ψb_1_f2), 0; contour=c2)))
        @test iszero(physical_project(correlator(S_free, (ψ_2_f1, ψb_2_f2), 0; contour=c2)))

        # ContourGrid & ContourBlock on OTOCContour(2) with GenericContourStorage
        grid_otoc = ContourGrid(c2; nt=5, dt=0.1)
        @test length(grid_otoc.times) == 5
        R = ComplexF64[i >= j ? -im * exp(-0.1 * (i - j)) : 0.0 for i in 1:5, j in 1:5]
        A = Matrix(R')
        L = fill(0.2im, 5, 5)
        Gg = L + (R - A)
        W12 = fill(0.15im, 5, 5)
        W21 = fill(-0.15im, 5, 5)
        G_otoc = KC.ContourBlock(
            c2,
            Boson;
            retarded=R,
            advanced=A,
            lesser=L,
            greater=Gg,
            wightman_12=W12,
            wightman_21=W21,
        )
        @test G_otoc[Retarded] == R
        @test G_otoc[Keldysh] == Gg + L
        @test G_otoc[Wightman(1, 2)] == W12
        @test G_otoc[b1p, b2p] == W12
        @test G_otoc[b2m, b1p] == W21
        @test_throws BoundsError G_otoc[KC.BranchId(Forward; fold=3), b1p]
        @test size(matrix(G_otoc)) == (10, 10)
        G_k = restrict_contour(G_otoc, KeldyshContour())
        @test G_k[Retarded] == R
        @test G_k[Keldysh] == Gg + L
    end

    @testset "3. Lattice 3D & Multi-Orbital 4D ContourBlock + Periodic FFT k_convolution" begin
        # 3a. 3D lattice ContourBlock (nk, nt, nt) langreth_convolution
        nk, nt = 4, 3
        R3 = randn(ComplexF64, nk, nt, nt)
        A3 = randn(ComplexF64, nk, nt, nt)
        L3 = randn(ComplexF64, nk, nt, nt)
        B_R3 = randn(ComplexF64, nk, nt, nt)
        B_A3 = randn(ComplexF64, nk, nt, nt)
        B_L3 = randn(ComplexF64, nk, nt, nt)
        G3 = KC.ContourBlock(KeldyshContour(), Boson; retarded=R3, advanced=A3, lesser=L3)
        S3 = KC.ContourBlock(
            KeldyshContour(), Boson; retarded=B_R3, advanced=B_A3, lesser=B_L3
        )
        C3 = langreth_convolution(G3, S3; dt=0.25)
        @test size(C3[Retarded]) == (nk, nt, nt)
        for k in 1:nk
            @test isapprox(
                C3[Retarded][k, :, :], 0.25 * (R3[k, :, :] * B_R3[k, :, :]); atol=1e-12
            )
            @test isapprox(
                C3[Lesser][k, :, :],
                0.25 * (R3[k, :, :] * B_L3[k, :, :] + L3[k, :, :] * B_A3[k, :, :]);
                atol=1e-12,
            )
        end

        # 3b. 4D multi-orbital / Nambu ContourBlock (norb, norb, nt, nt) langreth_convolution
        norb = 2
        R4 = randn(ComplexF64, norb, norb, nt, nt)
        A4 = randn(ComplexF64, norb, norb, nt, nt)
        L4 = randn(ComplexF64, norb, norb, nt, nt)
        B_R4 = randn(ComplexF64, norb, norb, nt, nt)
        B_A4 = randn(ComplexF64, norb, norb, nt, nt)
        B_L4 = randn(ComplexF64, norb, norb, nt, nt)
        G4 = KC.ContourBlock(KeldyshContour(), Fermion; retarded=R4, advanced=A4, lesser=L4)
        S4 = KC.ContourBlock(
            KeldyshContour(), Fermion; retarded=B_R4, advanced=B_A4, lesser=B_L4
        )
        C4 = langreth_convolution(G4, S4; dt=0.5)
        @test size(C4[Retarded]) == (norb, norb, nt, nt)
        # Verify exact (orbital x time) contraction against explicit nested sum
        ref_R4 = zeros(ComplexF64, norb, norb, nt, nt)
        for a in 1:norb, b in 1:norb, i in 1:nt, j in 1:nt
            ref_R4[a, b, i, j] =
                0.5 * sum(R4[a, c, i, s] * B_R4[c, b, s, j] for c in 1:norb, s in 1:nt)
        end
        @test isapprox(C4[Retarded], ref_R4; atol=1e-12)

        # 3c. Periodic FFT k_convolution (both power-of-2 radix-2 FFT and prime DFT fallback)
        for N_k in (8, 7)
            a = randn(ComplexF64, N_k)
            b = randn(ComplexF64, N_k)
            # Self-energy convolution: (1/N_k) Σ_q a[q] b[k - q mod N_k]
            c_se = k_convolution(a, b; mode=SelfEnergyMode())
            ref_se = [
                sum(a[q] * b[mod(k - q, N_k) + 1] for q in 1:N_k) / N_k for k in 1:N_k
            ]
            @test isapprox(c_se, ref_se; atol=1e-12)

            # Bubble cross-correlation: (1/N_k) Σ_k a[k + q mod N_k] b[k]
            c_bub = k_convolution(a, b; mode=BubbleMode())
            ref_bub = [
                sum(a[mod((k - 1) + (q - 1), N_k) + 1] * b[k] for k in 1:N_k) / N_k for
                q in 1:N_k
            ]
            @test isapprox(c_bub, ref_bub; atol=1e-12)
        end

        # 3d. Lattice ContourBlock `*`, 3D KP ContourBlock, and `k_convolution` (SelfEnergyMode & BubbleMode)
        @test isapprox(
            (G3 * S3)[Retarded], langreth_convolution(G3, S3; dt=1)[Retarded]; atol=1e-12
        )
        M3 = randn(ComplexF64, nk, 5, 5)
        G3_kp = KC.ContourBlock(
            KonstantinovPerelContour(2.0),
            Boson;
            retarded=R3,
            advanced=A3,
            lesser=L3,
            matsubara=M3,
        )
        @test size(G3_kp[RightMixing]) == (nk, nt, 5)
        @test size(langreth_convolution(G3_kp, G3_kp; dt=0.1)[Matsubara]) == (nk, 5, 5)

        K_blk = k_convolution(G3, S3; mode=SelfEnergyMode())
        @test K_blk isa KC.ContourBlock
        @test size(K_blk[Lesser]) == (nk, nt, nt)
        @test isapprox(
            K_blk[Lesser][:, 1, 2],
            k_convolution(L3[:, 1, 2], B_L3[:, 1, 2]; mode=SelfEnergyMode());
            atol=1e-12,
        )

        # Bubble mode must transpose time on B (Π^<(t1, t2) = A^<(t1, t2) B^>(t2, t1)) and
        # satisfy exact causal identity Π^R - Π^A == Π^> - Π^< on causal Green's functions!
        R3_c = zeros(ComplexF64, nk, nt, nt)
        A3_c = zeros(ComplexF64, nk, nt, nt)
        L3_c = randn(ComplexF64, nk, nt, nt)
        G3_gt = randn(ComplexF64, nk, nt, nt)
        for k in 1:nk, i in 1:nt, j in 1:nt
            if i > j
                R3_c[k, i, j] = G3_gt[k, i, j] - L3_c[k, i, j]
            elseif i < j
                A3_c[k, i, j] = -(G3_gt[k, i, j] - L3_c[k, i, j])
            else
                R3_c[k, i, i] = 0.5 * (G3_gt[k, i, i] - L3_c[k, i, i])
                A3_c[k, i, i] = -0.5 * (G3_gt[k, i, i] - L3_c[k, i, i])
            end
        end
        G3_f = KC.ContourBlock(
            KeldyshContour(),
            Fermion;
            retarded=R3_c,
            advanced=A3_c,
            lesser=L3_c,
            greater=G3_gt,
        )
        Π_blk = k_convolution(G3_f, G3_f; mode=BubbleMode())
        @test KC.statistics(Π_blk) === Boson
        @test isapprox(
            Π_blk[Lesser][:, 1, 3],
            k_convolution(L3_c[:, 1, 3], G3_gt[:, 3, 1]; mode=BubbleMode());
            atol=1e-12,
        )
        @test isapprox(
            Π_blk[Retarded] - Π_blk[Advanced], Π_blk[Greater] - Π_blk[Lesser]; atol=1e-12
        )
        # Mixed Fermion-Boson GW self-energy k_convolution returns Fermion statistics
        Σ_gw = k_convolution(G3_f, G3; mode=SelfEnergyMode())
        @test KC.statistics(Σ_gw) === Fermion
    end

    @testset "4. Curried `|>` Pipeline Combinators" begin
        @params g::Real
        @dims N
        @indices (a, b) in O(N)
        @qfields ψ::Boson ϕ::RealBoson

        S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        # Curried component(Retarded), render(LaTeX), render(CeTZ)
        Σ_R_tex = S |> (s -> self_energy(s, 2)) |> component(Retarded) |> render(LaTeX)
        @test !isempty(String(Σ_R_tex))
        @test occursin("G_0^", String(Σ_R_tex))

        # Curried sector(g^2)
        C = collision_kernel(S, 2)
        @test (C |> sector(g^2)) == C[g ^ 2]

        # Curried shift_momentum (single and chained rules)
        Π = bubble(ψ, ψ)
        @test (Π |> shift_momentum(:l1 => :(l1 - q))) == shift_momentum(Π, :l1 => :(l1 - q))
        @test (Π |> shift_momentum(:l1 => :(l1 + q), :l1 => :(l1 - q))) == Π

        # Curried truncate_large_n
        Γ2_tr = contract_vacuum(
            twopi_action(keldysh_action(-(g / 24) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b])), 1)
        )
        @test (Γ2_tr |> KC.truncate_large_n(1; dim=N)) ==
            KC.truncate_large_n(Γ2_tr, 1; dim=N)
    end

    @testset "5. Typst `:cetz` Diagram Renderer" begin
        @params g::Real
        @qfields ψ::Boson

        S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
        Σ1 = self_energy(S, 1)
        Σ2 = self_energy(S, 2)

        # Tadpole diagram (self-loop circle)
        cetz1 = render(Σ1, CeTZ; component=Retarded, standalone=true)
        s1 = String(cetz1)
        @test occursin("#import \"@preview/cetz:0.3.4\"", s1)
        @test occursin("#cetz.canvas", s1)
        @test occursin("import cetz.draw: *", s1)
        @test occursin("circle(", s1)
        @test occursin("content(", s1)

        # Sunset diagram (bent bezier edges + mid-edge arrow + curried pipe)
        cetz2 = Σ2 |> component(Retarded) |> render(CeTZ)
        s2 = String(cetz2)
        @test occursin("bezier(", s2)
        @test occursin("mark: (pos: 0.55, end: \">\")", s2)
        @test occursin("G_0^", s2)

        # Undirected disorder edges must omit arrow marks in CeTZ
        @params u_d::Real
        @qfields ψ_d::Fermion V_d::QuenchedDisorder
        Σ_d = self_energy(keldysh_action(-u_d * V_d * bar(ψ_d) * ψ_d), 2; target=ψ_d)
        s_d = String(render(Σ_d, CeTZ; component=Retarded))
        @test occursin("dash: \"dotted\"", s_d)
        for line in split(s_d, '\n')
            if occursin("dash: \"dotted\"", line)
                @test !occursin("mark:", line)
            end
        end

        # MIME"text/typst" display emits CeTZ canvas cleanly
        typ_mime = sprint(show, MIME"text/typst"(), cetz2)
        @test occursin("#cetz.canvas", typ_mime)
    end
end
