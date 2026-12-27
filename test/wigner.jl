using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using KeldyshContraction: kinetic_expression
import KeldyshContraction as KC
using KeldyshContraction:
    Bulk, Contraction, Diagram, In, LinearMomentum, MomentumVariable, Out

function wigner_recursively_concrete(@nospecialize(T::Type), seen=Set{Type}())
    isconcretetype(T) || return false
    T in seen && return true
    push!(seen, T)
    if T <: AbstractArray
        wigner_recursively_concrete(eltype(T), seen) || return false
    elseif T <: AbstractDict
        wigner_recursively_concrete(keytype(T), seen) || return false
        wigner_recursively_concrete(valtype(T), seen) || return false
    end
    for FT in fieldtypes(T)
        wigner_recursively_concrete(FT, seen) || return false
    end
    return true
end

function assert_wigner_preserves_fourier(wigner, fourier)
    @test length(wigner) == length(fourier)
    @test wigner_context(wigner) == HomogeneousWignerContext()
    @test gradient_order(wigner) == Val(0)

    fourier_by_graph = Dict(graph => contributions for (graph, contributions) in fourier)
    for (wigner_graph, wigner_contributions) in wigner
        fourier_graph = wigner_graph.fourier
        @test haskey(fourier_by_graph, fourier_graph)
        @test gradient_order(wigner_graph) == Val(0)
        @test KC.external_momentum_count(wigner_graph) == 1
        @test external_wigner_momentum(wigner_graph) == KC.momentum_basis(fourier_graph)[1]
        @test KC.momentum_basis(wigner_graph) == KC.momentum_basis(fourier_graph)
        @test KC.edge_momenta(wigner_graph) == KC.edge_momenta(fourier_graph)
        @test KC.loop_momentum_count(wigner_graph) == KC.loop_momentum_count(fourier_graph)
        @test KC.coordinate_diagram(wigner_graph) == KC.coordinate_diagram(fourier_graph)

        fourier_contributions = fourier_by_graph[fourier_graph]
        @test length(wigner_contributions) == length(fourier_contributions)
        for (wc, fc) in zip(wigner_contributions, fourier_contributions)
            @test wc.coefficient == fc.coefficient
            @test wc.kinematic == fc.kinematic
        end
    end
end

@qfields wigner_pwave_ψ::Fermion

@testset "homogeneous Wigner self-energy preserves exact Fourier data" begin
    ψ₁ = wigner_pwave_ψ[One]
    ψ₂ = wigner_pwave_ψ[Two]
    ∂xψ₂ = partial(ψ₂, :x)
    vertex = @inferred ψ₁ * ∂xψ₂ * bar(ψ₁) * bar(∂xψ₂)

    L = @inferred InteractionLagrangian(vertex, :γ)
    G = @inferred DressedPropagator(L, Val(1), Val(3); simplify=false)
    Gk = @inferred fourier_transform(G)
    Σk = @inferred SelfEnergy(Gk)
    ΣW = @inferred wigner_transform(Σk; gradient_order=Val(0))
    ΣW_default = @inferred wigner_transform(Σk)

    @test ΣW isa WignerSelfEnergy
    @test ΣW_default == ΣW
    @test KC.statistics(ΣW) === Fermion
    @test KC.order(ΣW) == 1
    @test parameters(ΣW) == parameters(Σk)
    @test gradient_order(ΣW) == Val(0)
    @test wigner_recursively_concrete(typeof(ΣW))
    @test wigner_context(ΣW) == HomogeneousWignerContext()
    @test wigner_context(ΣW).center_coordinate === nothing

    assert_wigner_preserves_fourier(ΣW.retarded, Σk.retarded)
    assert_wigner_preserves_fourier(ΣW.keldysh, Σk.keldysh)
    assert_wigner_preserves_fourier(ΣW.advanced, Σk.advanced)

    ΣW_again = @inferred wigner_transform(Σk; gradient_order=Val(0))
    @test ΣW == ΣW_again
    @test isequal(ΣW, ΣW_again)
    @test hash(ΣW) == hash(ΣW_again)

    @test_throws ArgumentError wigner_transform(Σk; gradient_order=Val(2))
    @test_throws ArgumentError wigner_transform(@inferred(SelfEnergy(G)))
end

@testset "homogeneous Wigner dressed propagator public path" begin
    ψ₁ = wigner_pwave_ψ[One]
    ψ₂ = wigner_pwave_ψ[Two]
    ∂xψ₂ = partial(ψ₂, :x)
    L = @inferred InteractionLagrangian(ψ₁ * ∂xψ₂ * bar(ψ₁) * bar(∂xψ₂), :γ)
    G = @inferred DressedPropagator(L, Val(1), Val(3); simplify=false)
    Gk = @inferred fourier_transform(G)

    GW = @inferred wigner_transform(Gk; gradient_order=Val(0))
    GW_default = @inferred wigner_transform(Gk)
    GW_coordinate = @inferred wigner_transform(G; gradient_order=Val(0))

    @test GW isa WignerDressedPropagator
    @test GW_default == GW
    @test GW == GW_coordinate
    @test KC.statistics(GW) === Fermion
    @test KC.order(GW) == 1
    @test parameters(GW) == parameters(Gk)
    @test gradient_order(GW) == Val(0)
    @test wigner_recursively_concrete(typeof(GW))

    assert_wigner_preserves_fourier(GW.retarded, Gk.retarded)
    assert_wigner_preserves_fourier(GW.keldysh, Gk.keldysh)
    assert_wigner_preserves_fourier(GW.advanced, Gk.advanced)

    @test KC.matrix(GW)[1, 1] == GW.retarded
    @test KC.matrix(GW)[1, 2] == GW.keldysh
    @test KC.matrix(GW)[2, 2] == GW.advanced
    @test_throws ArgumentError wigner_transform(Gk; gradient_order=Val(2))
end

@qfields wigner_boson_ϕ::Boson
@qfields wigner_fermion_ψ::Fermion

function routing_parity_diagram(::Type{Boson})
    c = wigner_boson_ϕ[Classical]
    q = wigner_boson_ϕ[Quantum]
    contractions = Contraction{Boson}[
        Contraction(c(Out()), bar(q)(Bulk(1))),
        Contraction(c(Bulk(1)), bar(q)(Bulk(1))),
        Contraction(c(Bulk(1)), bar(q)(In())),
    ]
    return Diagram(contractions, Val(3), Val(0))
end

function routing_parity_diagram(::Type{Fermion})
    one = wigner_fermion_ψ[One]
    two = wigner_fermion_ψ[Two]
    contractions = Contraction{Fermion}[
        Contraction(one(Out()), bar(two)(Bulk(1))),
        Contraction(one(Bulk(1)), bar(two)(Bulk(1))),
        Contraction(one(Bulk(1)), bar(two)(In())),
    ]
    return Diagram(contractions, Val(3), Val(0))
end

@testset "Wigner routing is statistics-neutral" begin
    boson_fourier = @inferred fourier_transform(routing_parity_diagram(Boson))
    fermion_fourier = @inferred fourier_transform(routing_parity_diagram(Fermion))
    boson_wigner = @inferred wigner_transform(boson_fourier; gradient_order=Val(0))
    fermion_wigner = @inferred wigner_transform(fermion_fourier; gradient_order=Val(0))

    @test KC.momentum_basis(boson_wigner) == KC.momentum_basis(fermion_wigner)
    @test KC.edge_momenta(boson_wigner) == KC.edge_momenta(fermion_wigner)
    @test KC.external_momentum_count(boson_wigner) == 1
    @test KC.external_momentum_count(fermion_wigner) == 1
    @test KC.loop_momentum_count(boson_wigner) == KC.loop_momentum_count(fermion_wigner)
    @test external_wigner_momentum(boson_wigner) == MomentumVariable(1)
    @test external_wigner_momentum(fermion_wigner) == MomentumVariable(1)
    @test KC.statistics(boson_wigner) === Boson
    @test KC.statistics(fermion_wigner) === Fermion
end

@qfields wigner_order2_ϕ::Boson

@testset "representative second-order homogeneous Wigner self-energy" begin
    c = wigner_order2_ϕ[Classical]
    q = wigner_order2_ϕ[Quantum]
    interaction = -(
        1 // 2 * (c^2 + q^2) * bar(c) * bar(q) + 1 // 2 * c * q * (bar(c)^2 + bar(q)^2)
    )
    L = InteractionLagrangian(interaction)
    G = DressedPropagator(L, Val(2), Val(5); simplify=false)
    Σk = SelfEnergy(fourier_transform(G))
    ΣW = @inferred wigner_transform(Σk; gradient_order=Val(0))

    @test ΣW isa WignerSelfEnergy
    @test KC.statistics(ΣW) === Boson
    @test KC.order(ΣW) == 2
    @test wigner_recursively_concrete(typeof(ΣW))
    assert_wigner_preserves_fourier(ΣW.retarded, Σk.retarded)
    assert_wigner_preserves_fourier(ΣW.keldysh, Σk.keldysh)
    assert_wigner_preserves_fourier(ΣW.advanced, Σk.advanced)

    M = KC.matrix(ΣW)
    @test iszero(M[1, 1])
    @test M[1, 2] == ΣW.advanced
    @test M[2, 1] == ΣW.retarded
    @test M[2, 2] == ΣW.keldysh
end

function higher_order_wigner_diagram()
    c = wigner_boson_ϕ[Classical]
    q = wigner_boson_ϕ[Quantum]
    contractions = Contraction{Boson}[
        Contraction(c(Out()), bar(q)(Bulk(1))),
        Contraction(c(Bulk(2)), bar(q)(Bulk(1))),
        Contraction(c(Bulk(2)), bar(q)(Bulk(1))),
        Contraction(c(Bulk(3)), bar(q)(Bulk(2))),
        Contraction(c(Bulk(3)), bar(q)(Bulk(2))),
        Contraction(c(Bulk(1)), bar(q)(Bulk(3))),
        Contraction(c(Bulk(3)), bar(q)(In())),
    ]
    return Diagram(contractions, Val(7), Val(3))
end

@testset "higher-order loop routing survives Wigner representation" begin
    fourier = @inferred fourier_transform(higher_order_wigner_diagram())
    wigner = @inferred wigner_transform(fourier; gradient_order=Val(0))

    @test KC.loop_momentum_count(fourier) == 3
    @test KC.loop_momentum_count(wigner) == 3
    @test KC.fourier_diagram(wigner) == fourier
    @test KC.momentum_basis(wigner) == KC.momentum_basis(fourier)
    @test KC.edge_momenta(wigner) == KC.edge_momenta(fourier)
    @test external_wigner_momentum(wigner) == KC.momentum_basis(fourier)[1]
    @test gradient_order(wigner) == Val(0)
    @test wigner_recursively_concrete(typeof(wigner))
end

@testset "first-gradient inhomogeneous Wigner representation and Moyal bracket" begin
    ψ₁ = wigner_pwave_ψ[One]
    ψ₂ = wigner_pwave_ψ[Two]
    ∂xψ₂ = partial(ψ₂, :x)
    L = InteractionLagrangian(ψ₁ * ∂xψ₂ * bar(ψ₁) * bar(∂xψ₂), :γ)
    G = DressedPropagator(L, Val(1), Val(3); simplify=false)
    Gk = fourier_transform(G)
    Σk = SelfEnergy(Gk)

    ΣW1 = @inferred wigner_transform(Σk; gradient_order=Val(1))
    @test ΣW1 isa WignerSelfEnergy
    @test gradient_order(ΣW1) == Val(1)
    @test wigner_context(ΣW1) == KC.InhomogeneousWignerContext(:X)
    @test wigner_context(ΣW1).center_coordinate === :X
    @test wigner_recursively_concrete(typeof(ΣW1))
    @test KC.matrix(ΣW1)[1, 1] == ΣW1.retarded
    @test KC.matrix(ΣW1)[1, 2] == ΣW1.keldysh
    @test KC.matrix(ΣW1)[2, 2] == ΣW1.advanced

    ctxR = KC.InhomogeneousWignerContext(:R)
    ΣW1_R = @inferred wigner_transform(Σk, ctxR)
    @test wigner_context(ΣW1_R) == ctxR
    @test gradient_order(ΣW1_R) == Val(1)
    @test_throws ArgumentError wigner_transform(Σk, ctxR; gradient_order=Val(0))

    GW1 = @inferred wigner_transform(Gk; gradient_order=Val(1))
    @test GW1 == @inferred wigner_transform(G; gradient_order=Val(1))
    @test gradient_order(GW1) == Val(1)
    @test wigner_context(GW1) == KC.InhomogeneousWignerContext(:X)
    @test wigner_recursively_concrete(typeof(GW1))

    # Downstream homogeneous kinetic lowering still rejects Val(1) honestly.
    @test_throws ArgumentError kinetic_expression(ΣW1)

    # First-gradient Moyal star product and Poisson bracket on 1D and 2D phase-space jets.
    A = KC.WignerPhaseSpaceJet(2.5, (1.2, -0.7), (0.4, 1.5))
    B = KC.WignerPhaseSpaceJet(-1.3, (0.6, 0.9), (-1.1, 0.3))
    C = KC.WignerPhaseSpaceJet(0.8, (-0.5, 0.2), (0.7, -0.4))

    pb_AB = @inferred KC.moyal_poisson_bracket(A, B)
    pb_BA = @inferred KC.moyal_poisson_bracket(B, A)
    @test pb_AB ≈ (1.2 * (-1.1) + (-0.7) * 0.3) - (0.4 * 0.6 + 1.5 * 0.9) atol = 1e-14
    @test pb_AB ≈ -pb_BA atol = 1e-14
    @test (@allocated KC.moyal_poisson_bracket(A, B)) == 0

    star0 = @inferred KC.moyal_star_product(A, B; gradient_order=Val(0))
    star1_AB = @inferred KC.moyal_star_product(A, B; gradient_order=Val(1))
    star1_BA = @inferred KC.moyal_star_product(B, A; gradient_order=Val(1))
    @test star0 ≈ A.value * B.value atol = 1e-14
    @test star1_AB ≈ A.value * B.value + (im / 2) * pb_AB atol = 1e-14
    @test (star1_AB + star1_BA) ≈ 2 * A.value * B.value atol = 1e-14
    @test (star1_AB - star1_BA) ≈ im * pb_AB atol = 1e-14
    @test (@allocated KC.moyal_star_product(A, B; gradient_order=Val(1))) == 0
    @test_throws ArgumentError KC.moyal_star_product(A, B; gradient_order=Val(2))

    # Leibniz rule: {A * B, C}_PB = A * {B, C}_PB + {A, C}_PB * B.
    AB = KC.WignerPhaseSpaceJet(
        A.value * B.value,
        (A.dX[1] * B.value + A.value * B.dX[1], A.dX[2] * B.value + A.value * B.dX[2]),
        (A.dp[1] * B.value + A.value * B.dp[1], A.dp[2] * B.value + A.value * B.dp[2]),
    )
    @test KC.moyal_poisson_bracket(AB, C) ≈
        A.value * KC.moyal_poisson_bracket(B, C) +
          KC.moyal_poisson_bracket(A, C) * B.value atol = 1e-14

    # Homogeneous limit (∂_X = 0): first-gradient star product reduces to ordinary product.
    A_hom = KC.WignerPhaseSpaceJet(2.5, (0.0, 0.0), (0.4, 1.5))
    B_hom = KC.WignerPhaseSpaceJet(-1.3, (0.0, 0.0), (-1.1, 0.3))
    @test KC.moyal_star_product(A_hom, B_hom; gradient_order=Val(1)) ≈
        A_hom.value * B_hom.value atol = 1e-14

    # 1D scalar jets, AbstractVector jets, complex jets (bilinear without conj), and
    # Float32 / Rational precision preservation.
    A1 = @inferred KC.WignerPhaseSpaceJet(2.0f0, 1.5f0, -0.5f0)
    B1 = @inferred KC.WignerPhaseSpaceJet(3.0f0, -0.25f0, 2.0f0)
    @test @inferred(KC.moyal_poisson_bracket(A1, B1)) isa Float32
    @test @inferred(KC.moyal_star_product(A1, B1; gradient_order=Val(1))) isa ComplexF32
    @test KC.moyal_poisson_bracket(A1, B1) ≈ 1.5f0 * 2.0f0 - (-0.5f0) * (-0.25f0)

    Ar = KC.WignerPhaseSpaceJet(1 // 2, 1 // 3, 2 // 5)
    Br = KC.WignerPhaseSpaceJet(3 // 4, 5 // 7, 1 // 2)
    @test @inferred(KC.moyal_star_product(Ar, Br; gradient_order=Val(1))) isa
        Complex{Rational{Int}}

    Ac = KC.WignerPhaseSpaceJet(
        1.0 + 2.0im, (1.0 + im, 0.0 + 2.0im), (2.0 - im, 1.0 + 0.0im)
    )
    Bc = KC.WignerPhaseSpaceJet(0.5 - im, (0.0 + im, 1.0 - im), (1.0 + im, -1.0 + 2.0im))
    @test KC.moyal_poisson_bracket(Ac, Bc) ≈
        ((1.0 + im) * (1.0 + im) + (2.0im) * (-1.0 + 2.0im)) -
          ((2.0 - im) * (im) + (1.0) * (1.0 - im)) atol = 1e-14

    Av = @inferred KC.WignerPhaseSpaceJet(2.5, [1.2, -0.7], [0.4, 1.5])
    Bv = @inferred KC.WignerPhaseSpaceJet(-1.3, [0.6, 0.9], [-1.1, 0.3])
    @test KC.moyal_poisson_bracket(Av, Bv) ≈ pb_AB atol = 1e-14
    @test KC.moyal_star_product(Av, Bv; gradient_order=Val(1)) ≈ star1_AB atol = 1e-14

    # Mixed-type tuple construction promotes elementwise to concrete NTuple{N,T}.
    Amix = @inferred KC.WignerPhaseSpaceJet(1.0, (1, 2), (3.0, 4.0))
    @test Amix isa KC.WignerPhaseSpaceJet{Float64,NTuple{2,Float64}}

    # Validation guards: mismatched lengths, empty gradients, coordinate SelfEnergy + context.
    @test_throws DimensionMismatch KC.WignerPhaseSpaceJet(1.0, (1.0,), (3.0, 4.0))
    @test_throws DimensionMismatch KC.WignerPhaseSpaceJet(1.0, [1.0, 2.0], [3.0])
    @test_throws ArgumentError KC.WignerPhaseSpaceJet(1.0, (), ())
    @test_throws ArgumentError KC.WignerPhaseSpaceJet(1.0, Float64[], Float64[])
    @test_throws DimensionMismatch KC.moyal_poisson_bracket(
        KC.WignerPhaseSpaceJet(1.0, (1.0,), (2.0,)), A
    )
    @test_throws ArgumentError wigner_transform(SelfEnergy(G), ctxR)
    @test wigner_context(KC.matrix(ΣW1)[2, 1]) == KC.InhomogeneousWignerContext(:X)
end

@testset "inhomogeneous Vlasov drift and Kadanoff-Baym gradient LHS" begin
    # 1. Stationary equilibrium in a 2D harmonic trap H(r, p) = (r² + p²)/2:
    #    F_eq(r, p) = exp(-(r² + p²)/2) has zero Vlasov drift everywhere.
    r = (0.7, -0.4)
    p = (-0.5, 1.1)
    r2 = r[1]^2 + r[2]^2
    p2 = p[1]^2 + p[2]^2
    H_trap = KC.WignerPhaseSpaceJet(0.5 * (r2 + p2), r, p)
    f0 = exp(-0.5 * (r2 + p2))
    F_eq = KC.WignerPhaseSpaceJet(f0, (-r[1] * f0, -r[2] * f0), (-p[1] * f0, -p[2] * f0))
    drift_eq = @inferred KC.vlasov_drift_term(H_trap, F_eq)
    @test drift_eq ≈ 0.0 atol = 1e-15
    @test (@allocated KC.vlasov_drift_term(H_trap, F_eq)) == 0

    # 2. Breathing-mode basis {r², r⋅p, p²} action of Vlasov streaming:
    #    {r², H} = 2 r⋅p,  {r⋅p, H} = p² - r²,  {p², H} = -2 r⋅p.
    J_r2 = KC.WignerPhaseSpaceJet(r2, (2 * r[1], 2 * r[2]), (0.0, 0.0))
    J_rp = KC.WignerPhaseSpaceJet(r[1] * p[1] + r[2] * p[2], p, r)
    J_p2 = KC.WignerPhaseSpaceJet(p2, (0.0, 0.0), (2 * p[1], 2 * p[2]))
    @test KC.vlasov_drift_term(H_trap, J_r2) ≈ 2.0 * (r[1] * p[1] + r[2] * p[2]) atol =
        1e-14
    @test KC.vlasov_drift_term(H_trap, J_rp) ≈ p2 - r2 atol = 1e-14
    @test KC.vlasov_drift_term(H_trap, J_p2) ≈ -2.0 * (r[1] * p[1] + r[2] * p[2]) atol =
        1e-14

    # 3. Mean-field Hartree Vlasov shift Σ_re = c_mf * r² / 2 shifts force to -(1 + c_mf) r.
    c_mf = 0.35
    Σ_mf = KC.WignerPhaseSpaceJet(0.5 * c_mf * r2, (c_mf * r[1], c_mf * r[2]), (0.0, 0.0))
    drift_mf = @inferred KC.vlasov_drift_term(H_trap, Σ_mf, J_rp)
    @test drift_mf ≈ p2 - (1.0 + c_mf) * r2 atol = 1e-14
    @test (@allocated KC.vlasov_drift_term(H_trap, Σ_mf, J_rp)) == 0

    # 4. Kadanoff-Baym first-gradient LHS reduces to Vlasov drift when G_re = 0 and includes
    #    the exact Botermans-Malfliet {Σ_K, G_re}_PB backflow term when G_re != 0.
    G0_inv = KC.WignerPhaseSpaceJet(1.5 - 0.5 * (r2 + p2), (-r[1], -r[2]), (-p[1], -p[2]))
    Σ_K = KC.WignerPhaseSpaceJet(0.4, (0.2, -0.3), (0.1, 0.5))
    G_re_zero = KC.WignerPhaseSpaceJet(0.0, (0.0, 0.0), (0.0, 0.0))
    G_re = KC.WignerPhaseSpaceJet(0.8, (-0.1, 0.4), (0.3, -0.2))

    lhs_qp = @inferred KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_mf, J_rp, Σ_K, G_re_zero)
    @test lhs_qp ≈ drift_mf atol = 1e-14
    @test (@allocated KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_mf, J_rp, Σ_K, G_re_zero)) ==
        0

    lhs_full = @inferred KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_mf, J_rp, Σ_K, G_re)
    @test lhs_full ≈ drift_mf - KC.moyal_poisson_bracket(Σ_K, G_re) atol = 1e-14
    @test (@allocated KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_mf, J_rp, Σ_K, G_re)) == 0

    # 5. Off-shell inhomogeneous equilibrium cancellation (non-trivial sign check for the
    #    Botermans-Malfliet backflow term):
    #    For constant distribution F with M = G_0^{-1} - Re Σ^R, Γ > 0,
    #    Re G^R = M / (M^2 + Γ^2/4), A = Γ / (M^2 + Γ^2/4), G^K = -i F A, Σ^K = -i F Γ,
    #    we have {M, A}_PB = {Γ, Re G^R}_PB identically, so the full gradient LHS vanishes
    #    even though both individual brackets are non-zero.
    M_val = 1.5 - 0.5 * (r2 + p2) - 0.5 * c_mf * r2
    M_dX = (-(1.0 + c_mf) * r[1], -(1.0 + c_mf) * r[2])
    M_dp = (-p[1], -p[2])
    Γ_val = 0.6 + 0.25 * r[1] - 0.15 * p[2]
    Γ_dX = (0.25, 0.0)
    Γ_dp = (0.0, -0.15)
    D_val = M_val^2 + 0.25 * Γ_val^2
    # ∂(M / D) = ((Γ^2/4 - M^2) ∂M - (M Γ / 2) ∂Γ) / D^2
    # ∂(Γ / D) = (-2 M Γ ∂M + (M^2 - Γ^2/4) ∂Γ) / D^2
    c_re_M = (0.25 * Γ_val^2 - M_val^2) / D_val^2
    c_re_Γ = (-0.5 * M_val * Γ_val) / D_val^2
    c_A_M = (-2.0 * M_val * Γ_val) / D_val^2
    c_A_Γ = (M_val^2 - 0.25 * Γ_val^2) / D_val^2
    G_re_eq = KC.WignerPhaseSpaceJet(
        M_val / D_val,
        (c_re_M * M_dX[1] + c_re_Γ * Γ_dX[1], c_re_M * M_dX[2] + c_re_Γ * Γ_dX[2]),
        (c_re_M * M_dp[1] + c_re_Γ * Γ_dp[1], c_re_M * M_dp[2] + c_re_Γ * Γ_dp[2]),
    )
    F_const = 2.3
    G_K_eq = KC.WignerPhaseSpaceJet(
        -im * F_const * (Γ_val / D_val),
        (
            -im * F_const * (c_A_M * M_dX[1] + c_A_Γ * Γ_dX[1]),
            -im * F_const * (c_A_M * M_dX[2] + c_A_Γ * Γ_dX[2]),
        ),
        (
            -im * F_const * (c_A_M * M_dp[1] + c_A_Γ * Γ_dp[1]),
            -im * F_const * (c_A_M * M_dp[2] + c_A_Γ * Γ_dp[2]),
        ),
    )
    Σ_K_eq = KC.WignerPhaseSpaceJet(
        -im * F_const * Γ_val,
        (-im * F_const * Γ_dX[1], -im * F_const * Γ_dX[2]),
        (-im * F_const * Γ_dp[1], -im * F_const * Γ_dp[2]),
    )
    pb_drift_eq =
        KC.moyal_poisson_bracket(G0_inv, G_K_eq) - KC.moyal_poisson_bracket(Σ_mf, G_K_eq)
    pb_backflow_eq = KC.moyal_poisson_bracket(Σ_K_eq, G_re_eq)
    @test abs(pb_drift_eq) > 1e-2
    @test abs(pb_backflow_eq) > 1e-2
    lhs_eq = @inferred KC.kadanoff_baym_gradient_lhs(G0_inv, Σ_mf, G_K_eq, Σ_K_eq, G_re_eq)
    @test lhs_eq ≈ 0.0 + 0.0im atol = 1e-14

    # 6. Additional dimensions (1D scalar, 3D tuple, AbstractVector with 0 allocations),
    #    mixed numeric types, and DimensionMismatch guards.
    H_1d = KC.WignerPhaseSpaceJet(1, 2, 3)
    Σ_1d = KC.WignerPhaseSpaceJet(0.5, 0.25, 0.0)
    F_1d = KC.WignerPhaseSpaceJet(1.0 + 0.5im, 4.0, -1.0)
    @test @inferred(KC.vlasov_drift_term(H_1d, Σ_1d, F_1d)) ≈ 4.0 * 3.0 - (-1.0) * 2.25 atol =
        1e-14
    @test (@allocated KC.vlasov_drift_term(H_1d, Σ_1d, F_1d)) == 0

    H_3d = KC.WignerPhaseSpaceJet(0.0, (1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    F_3d = KC.WignerPhaseSpaceJet(0.0, (0.5, -1.0, 2.0), (1.0, 0.5, -0.5))
    @test @inferred(KC.vlasov_drift_term(H_3d, F_3d)) ≈
        (0.5 * 4.0 - 1.0 * 5.0 + 2.0 * 6.0) - (1.0 * 1.0 + 0.5 * 2.0 - 0.5 * 3.0) atol =
        1e-14

    H_vec = KC.WignerPhaseSpaceJet(0.5 * (r2 + p2), [r[1], r[2]], [p[1], p[2]])
    Σ_vec = KC.WignerPhaseSpaceJet(0.5 * c_mf * r2, [c_mf * r[1], c_mf * r[2]], [0.0, 0.0])
    F_vec = KC.WignerPhaseSpaceJet(r[1] * p[1] + r[2] * p[2], [p[1], p[2]], [r[1], r[2]])
    @test @inferred(KC.vlasov_drift_term(H_vec, Σ_vec, F_vec)) ≈ drift_mf atol = 1e-14
    @test (@allocated KC.vlasov_drift_term(H_vec, Σ_vec, F_vec)) == 0

    @test_throws DimensionMismatch KC.vlasov_drift_term(H_3d, F_eq)
    @test_throws DimensionMismatch KC.kadanoff_baym_gradient_lhs(
        H_3d, Σ_mf, J_rp, Σ_K, G_re
    )
end

@testset "Mixed Wigner matrix layouts for bosonic, Dirac, and Majorana targets" begin
    ψ1, ψ2 = wigner_fermion_ψ[One], wigner_fermion_ψ[Two]
    φc, φq = wigner_boson_ϕ[Classical], wigner_boson_ϕ[Quantum]
    L_bf = InteractionLagrangian(
        (bar(ψ1) * ψ2 + bar(ψ2) * ψ1) * (bar(φc) * φq + bar(φq) * φc) +
        (bar(ψ1) * ψ1 + bar(ψ2) * ψ2) * (bar(φc) * φc + bar(φq) * φq),
        :g,
    )

    # Bosonic target: [[K, R], [A, 0]] for G and [[0, A], [R, K]] for Σ
    G_φ = DressedPropagator(L_bf, Val(1), Val(3); target=wigner_boson_ϕ, simplify=false)
    GF_φ = fourier_transform(G_φ)
    ΣF_φ = SelfEnergy(GF_φ)
    GW_φ = @inferred wigner_transform(GF_φ; gradient_order=Val(0))
    ΣW_φ = @inferred wigner_transform(ΣF_φ; gradient_order=Val(0))
    MG_φ = @inferred KC.matrix(GW_φ)
    MΣ_φ = @inferred KC.matrix(ΣW_φ)
    @test MG_φ[1, 1] == GW_φ.keldysh
    @test MG_φ[1, 2] == GW_φ.retarded
    @test MG_φ[2, 1] == GW_φ.advanced
    @test iszero(MG_φ[2, 2])
    @test iszero(MΣ_φ[1, 1])
    @test MΣ_φ[1, 2] == ΣW_φ.advanced
    @test MΣ_φ[2, 1] == ΣW_φ.retarded
    @test MΣ_φ[2, 2] == ΣW_φ.keldysh

    # Dirac fermionic target: [[R, K], [0, A]] for both G and Σ (also at Val(1))
    G_ψ = DressedPropagator(L_bf, Val(1), Val(3); target=wigner_fermion_ψ, simplify=false)
    GF_ψ = fourier_transform(G_ψ)
    ΣF_ψ = SelfEnergy(GF_ψ)
    GW_ψ = @inferred wigner_transform(GF_ψ; gradient_order=Val(1))
    ΣW_ψ = @inferred wigner_transform(ΣF_ψ; gradient_order=Val(1))
    MG_ψ = @inferred KC.matrix(GW_ψ)
    MΣ_ψ = @inferred KC.matrix(ΣW_ψ)
    @test MG_ψ[1, 1] == GW_ψ.retarded
    @test MG_ψ[1, 2] == GW_ψ.keldysh
    @test iszero(MG_ψ[2, 1])
    @test wigner_context(MG_ψ[2, 1]) == KC.InhomogeneousWignerContext(:X)
    @test MG_ψ[2, 2] == GW_ψ.advanced
    @test MΣ_ψ[1, 1] == ΣW_ψ.retarded
    @test MΣ_ψ[1, 2] == ΣW_ψ.keldysh
    @test iszero(MΣ_ψ[2, 1])
    @test wigner_context(MΣ_ψ[2, 1]) == KC.InhomogeneousWignerContext(:X)
    @test MΣ_ψ[2, 2] == ΣW_ψ.advanced

    # Self-conjugate Majorana target in Mixed: symmetric Keldysh [[K, R], [A, 0]] / [[0, A], [R, K]]
    χ = FieldFamily{Fermion}(:wigner_maj_χ; self_conjugate=true)
    χ1, χ2 = χ[One], χ[Two]
    L_maj = InteractionLagrangian((χ1 * χ2) * (bar(φc) * φc + bar(φq) * φq), :g)
    G_χ = DressedPropagator(L_maj, Val(1), Val(3); target=χ, simplify=false)
    GF_χ = fourier_transform(G_χ)
    ΣF_χ = SelfEnergy(GF_χ)
    GW_χ = @inferred wigner_transform(GF_χ; gradient_order=Val(0))
    ΣW_χ = @inferred wigner_transform(ΣF_χ; gradient_order=Val(0))
    MG_χ = @inferred KC.matrix(GW_χ)
    MΣ_χ = @inferred KC.matrix(ΣW_χ)
    @test MG_χ[1, 1] == GW_χ.keldysh
    @test MG_χ[1, 2] == GW_χ.retarded
    @test MG_χ[2, 1] == GW_χ.advanced
    @test iszero(MG_χ[2, 2])
    @test iszero(MΣ_χ[1, 1])
    @test MΣ_χ[1, 2] == ΣW_χ.advanced
    @test MΣ_χ[2, 1] == ΣW_χ.retarded
    @test MΣ_χ[2, 2] == ΣW_χ.keldysh
end
