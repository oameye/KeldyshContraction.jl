using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian
using SymbolicUtils: @syms, arguments
using KeldyshContraction: In, Out, Diagram, Diagrams, Edge
using KeldyshContraction: is_physical, is_conserved, _wick_contraction
using KeldyshContraction: Regularisation.Plus as Plus
using KeldyshContraction: Regularisation.Minus as Minus
import KeldyshContraction as KC
@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
@syms Γ g

inelastic_terms =
    im * (
        0.5 * bar(c) * bar(q) * (c(Minus) * c(Minus) + q(Minus) * q(Minus)) -
        0.5 * c(Plus) * q(Plus) * (bar(c) * bar(c) + bar(q) * bar(q)) +
        bar(c) * bar(q) * (c(Plus) * q(Plus) + c(Minus) * q(Minus))
    )
elastic_terms = -(0.5 * (c^2 + q^2) * bar(c) * bar(q) + 0.5 * c * q * (bar(c)^2 + bar(q)^2))

L_inelastic = InteractionLagrangian(inelastic_terms, Γ)
L_elastic = InteractionLagrangian(elastic_terms, g)

L = @inferred L_inelastic + L_elastic

@testset "Conversion" begin
    @test typeof(L_inelastic) === KC.InteractionLagrangian{ComplexF64,Boson}
    @test typeof(L_elastic) === KC.InteractionLagrangian{Float64,Boson}
    @test typeof(L) === KC.LagrangianSum{ComplexF64,Boson}
    @test typeof(L_inelastic.lagrangian) === KC.QAdd{ComplexF64,Boson}
    @test typeof(L_elastic.lagrangian) === KC.QAdd{Float64,Boson}
end

@testset "Accessing" begin
    @test parameters(L) == [parameter_monomial(Γ), parameter_monomial(g)]
    @test field_families(L_inelastic) == [ϕ]
    @test field_families(L_elastic) == [ϕ]
    @test target_family(L_inelastic) === ϕ
    @test target_family(L) === ϕ
end

@testset "Correctness first order" begin
    GF1 = DressedPropagator(L, Val(1), Val(3); simplify=false)
    GF1_targeted = DressedPropagator(L, Val(1), Val(3); target=ϕ, simplify=false)
    @test isequal(arguments(GF1_targeted), arguments(GF1))

    GF1_elastic = GF1[g]
    GF1_inelastic = GF1[Γ]

    trued_elastic = DressedPropagator(L_elastic, Val(1), Val(3); simplify=false)
    targeted_elastic = DressedPropagator(
        L_elastic, Val(1), Val(3); target=ϕ, simplify=false
    )
    @test isequal(targeted_elastic.keldysh, trued_elastic.keldysh)
    @test isequal(targeted_elastic.retarded, trued_elastic.retarded)
    @test isequal(targeted_elastic.advanced, trued_elastic.advanced)
    @test isequal(trued_elastic.keldysh, GF1_elastic.keldysh)
    @test isequal(trued_elastic.retarded, GF1_elastic.retarded)
    @test isequal(trued_elastic.advanced, GF1_elastic.advanced)

    trued_inelastic = DressedPropagator(L_inelastic, Val(1), Val(3); simplify=false)
    @test isequal(trued_inelastic.keldysh, GF1_inelastic.keldysh)
    @test isequal(trued_inelastic.retarded, GF1_inelastic.retarded)
    @test isequal(trued_inelastic.advanced, GF1_inelastic.advanced)
end

@testset "Correctness second order" begin
    GF2 = DressedPropagator(L, Val(2), Val(5); simplify=false)
    GF2_elastic = GF2[g ^ 2]
    GF2_inelastic = GF2[Γ ^ 2]

    trued_elastic = DressedPropagator(L_elastic, Val(2), Val(5); simplify=false)
    @test isequal(trued_elastic.keldysh, GF2_elastic.keldysh)
    @test isequal(trued_elastic.retarded, GF2_elastic.retarded)
    @test isequal(trued_elastic.advanced, GF2_elastic.advanced)

    trued_inelastic = DressedPropagator(L_inelastic, Val(2), Val(5); simplify=false)
    @test isequal(trued_inelastic.keldysh, GF2_inelastic.keldysh)
    @test isequal(trued_inelastic.retarded, GF2_inelastic.retarded)
    @test isequal(trued_inelastic.advanced, GF2_inelastic.advanced)

    @testset "cross-terms are swappable" begin
        term12 = L_elastic(1).lagrangian * L_inelastic(2).lagrangian
        term21 = L_elastic(2).lagrangian * L_inelastic(1).lagrangian
        regularise = KeldyshContraction.should_regularise(term12)
        diagrams12 = Diagrams{ComplexF64,Boson}()
        diagrams21 = Diagrams{ComplexF64,Boson}()
        for arg in arguments(term12)
            KeldyshContraction.wick_contraction!(
                diagrams12, c(Out()) * bar(c)(In()) * arg; simplify=false, regularise
            )
        end
        for arg in arguments(term21)
            KeldyshContraction.wick_contraction!(
                diagrams21, c(Out()) * bar(c)(In()) * arg; simplify=false, regularise
            )
        end
        @test isequal(diagrams21, diagrams12)
    end
end

@testset "SelfEnergy" begin
    GF2 = DressedPropagator(L, Val(2), Val(5))
    Σ2 = @inferred SelfEnergy(GF2)
    @test KC.order(Σ2) == 2
    @test all(
        Σ -> all(d -> length(KC.contractions(d)) == 3, keys(Σ.keldysh.diagrams)),
        values(arguments(Σ2)),
    )
    @test all(
        Σ -> all(d -> length(KC.topology(d)) == 1, keys(Σ.keldysh.diagrams)),
        values(arguments(Σ2)),
    )
end
