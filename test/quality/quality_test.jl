using KeldyshContraction
using Test
using Aqua
using CheckConcreteStructs: all_concrete
using ExplicitImports

@testset "Concretely typed" begin
    all_concrete(KeldyshContraction.FieldFamily{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.Field{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.FieldIndex)
    all_concrete(KeldyshContraction.FieldIndices)
    all_concrete(KeldyshContraction.ParameterPower)
    all_concrete(KeldyshContraction.ParameterMonomial)
    all_concrete(KeldyshContraction.QMul)
    all_concrete(KeldyshContraction.QAdd)
    all_concrete(KeldyshContraction.InteractionLagrangian)

    all_concrete(KeldyshContraction.Momentum)
    all_concrete(KeldyshContraction.Momenta)
    all_concrete(KeldyshContraction.LinearMomentum)
    all_concrete(KeldyshContraction.Contraction{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.Edge{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.Diagram{KeldyshContraction.Boson,5,3})
    all_concrete(
        KeldyshContraction.Diagrams{
            KeldyshContraction.ComplexRationals,KeldyshContraction.Boson,5,3
        },
    )
    all_concrete(
        KeldyshContraction.DressedPropagator{
            KeldyshContraction.ComplexRationals,KeldyshContraction.Boson,2,5,1
        },
    )
    all_concrete(
        KeldyshContraction.SelfEnergy{
            KeldyshContraction.ComplexRationals,KeldyshContraction.Boson,2,3,1
        },
    )
    all_concrete(
        KeldyshContraction.OffShellCollisionExpression{
            ComplexF64,
            KeldyshContraction.Boson,
            1,
            1,
            0,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(KeldyshContraction.SpectralDispersiveTerm{KeldyshContraction.Boson,3,1})
    all_concrete(
        KeldyshContraction.SpectralDispersiveExpression{
            ComplexF64,
            KeldyshContraction.Boson,
            3,
            1,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(
        KeldyshContraction.SpectralDispersiveCollision{
            ComplexF64,
            KeldyshContraction.Boson,
            2,
            3,
            1,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(KeldyshContraction.SpectralLineIdentity{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.LorentzianSpectralData{Rational{Int64}})
    all_concrete(
        KeldyshContraction.LorentzianSpectralModel{Rational{Int64},KeldyshContraction.Boson}
    )
    all_concrete(KeldyshContraction.LorentzianSpectralFactor{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.LorentzianSpectralWeight{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.LorentzianSpectralReduction{KeldyshContraction.Boson})
    all_concrete(
        KeldyshContraction.LorentzianConvolutionReduction{KeldyshContraction.Boson}
    )
    all_concrete(KeldyshContraction.LinewidthPower{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.WidthAwarePowerCounting{KeldyshContraction.Boson})
    all_concrete(
        KeldyshContraction.OccupationLinearization{
            KeldyshContraction.ComplexRationals,KeldyshContraction.Boson
        },
    )
    all_concrete(
        KeldyshContraction.LinearizedCollisionKernel{
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Boson,
            1,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(
        KeldyshContraction.CollisionMomentProjection{
            KeldyshContraction.NumberMoment,
            KeldyshContraction.CollisionKernel{
                KeldyshContraction.ComplexRationals,
                KeldyshContraction.Boson,
                1,
                0,
                KeldyshContraction.HomogeneousWignerContext,
            },
        },
    )
    all_concrete(KeldyshContraction.OccupationBackground{Rational{Int64},typeof(identity)})
    all_concrete(KeldyshContraction.MomentumOccupationBackground{Float64,typeof(identity)})
    all_concrete(
        KeldyshContraction.OccupationPolynomialIntegrand{
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Boson,
            Float64,
            typeof(identity),
        },
    )
    all_concrete(
        KeldyshContraction.OccupationLinearizationIntegrand{
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Boson,
            Float64,
            typeof(identity),
        },
    )
    all_concrete(
        KeldyshContraction.BackgroundOccupationLinearization{
            Rational{Int64},KeldyshContraction.Boson
        },
    )
    all_concrete(
        KeldyshContraction.BackgroundLinearizedCollisionKernel{
            Rational{Int64},
            KeldyshContraction.Boson,
            1,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(
        KeldyshContraction.LinearizedCollisionIntegrandKernel{
            Float64,
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Boson,
            typeof(identity),
            1,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(
        KeldyshContraction.SpectralSelfEnergyIntegrandKernel{
            Float64,
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Boson,
            typeof(identity),
            1,
            3,
            1,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(KeldyshContraction.CollisionProjectionBasis{Tuple{Symbol},Tuple{Symbol}})
    all_concrete(
        KeldyshContraction.CollisionPerturbationClosure{Rational{Int64},typeof(identity)}
    )
    all_concrete(KeldyshContraction.MomentumPerturbationClosure{Float64,typeof(identity)})
    all_concrete(
        KeldyshContraction.ClosedCollisionResponseIntegrand{
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Boson,
            Float64,
            typeof(identity),
            Symbol,
            Float64,
            typeof(identity),
        },
    )
    all_concrete(
        KeldyshContraction.CollisionProjectionFunctional{Rational{Int64},typeof(identity)}
    )
    all_concrete(KeldyshContraction.MomentumProjectionFunctional{Float64,typeof(identity)})
    all_concrete(
        KeldyshContraction.ProjectedCollisionMatrix{
            Rational{Int64},Tuple{Symbol},Tuple{Symbol}
        },
    )
    all_concrete(KeldyshContraction.CollectiveModePole{Float64})
    all_concrete(KeldyshContraction.InhomogeneousWignerContext)
    all_concrete(KeldyshContraction.WignerPhaseSpaceJet{Float64,Tuple{Float64,Float64}})
    all_concrete(
        KeldyshContraction.FrequencyDependentProjectedOperator{
            Tuple{Symbol},Tuple{Symbol},typeof(identity)
        },
    )
    all_concrete(
        KeldyshContraction.ExceptionalFrequencyClassification{KeldyshContraction.Boson,2,0}
    )

    all_concrete(KeldyshContraction.BosonicDistributionTerm)
    all_concrete(KeldyshContraction.BosonicDistributions{ComplexF64})
    all_concrete(KeldyshContraction.CollisionIntegral{ComplexF64,1})
    all_concrete(KeldyshContraction.ResummedPairResponseValue{ComplexF64})
    all_concrete(KeldyshContraction.PhysicalPropagatorData{ComplexF64,Float64})
    all_concrete(
        KeldyshContraction.PhysicalPropagatorModel{ComplexF64,Float64,typeof(identity)}
    )
    all_concrete(KeldyshContraction.PairPolarizationModel{ComplexF64,typeof(identity)})
    all_concrete(KeldyshContraction.BackgroundField)
    all_concrete(KeldyshContraction.BackgroundMonomial)
    all_concrete(KeldyshContraction.BackgroundPolynomial{KeldyshContraction.ComplexRationals})
    all_concrete(
        KeldyshContraction.ShiftedInteractionLagrangian{
            KeldyshContraction.BackgroundPolynomial{KeldyshContraction.ComplexRationals},
            KeldyshContraction.Boson,
        },
    )
    all_concrete(KeldyshContraction.TadpoleTerm{KeldyshContraction.Boson})
    all_concrete(
        KeldyshContraction.OnePointEOM{
            KeldyshContraction.ComplexRationals,KeldyshContraction.Boson
        },
    )
    all_concrete(
        KeldyshContraction.TwoPIOnePointEOM{
            KeldyshContraction.ComplexRationals,KeldyshContraction.Boson,2,3,1
        },
    )
    all_concrete(KeldyshContraction.MatsubaraKeldyshBlock{KeldyshContraction.Boson,ComplexF64})
    all_concrete(KeldyshContraction.MatsubaraKeldyshBlock{KeldyshContraction.Fermion,Matrix{ComplexF64}})
    all_concrete(KeldyshContraction._DiagramVertex)
    all_concrete(KeldyshContraction._DiagramEdge)
    all_concrete(KeldyshContraction._DiagramGraph)
end

@testset "No DispatchDoctor exemptions" begin
    src = joinpath(pkgdir(KeldyshContraction), "src")
    for (root, _, files) in walkdir(src)
        for file in files
            endswith(file, ".jl") || continue
            path = joinpath(root, file)
            @test !occursin("@unstable", read(path, String))
        end
    end
end

@testset "ExplicitImports" begin
    allow_unanalyzable = (
        KeldyshContraction.Regularisation,
        KeldyshContraction.PropagatorType,
        KeldyshContraction.KeldyshIndex,
        KeldyshContraction.Orientation,
        KeldyshContraction.IndexKind,
        KeldyshContraction.FieldStatistics,
        KeldyshContraction.TadpoleKind,
        KeldyshContraction.ContourBranch,
    )

    @test check_no_implicit_imports(KeldyshContraction; allow_unanalyzable) == nothing
    @test check_all_explicit_imports_via_owners(KeldyshContraction) == nothing
    @test check_all_explicit_imports_are_public(KeldyshContraction) == nothing
    @test check_no_stale_explicit_imports(KeldyshContraction; allow_unanalyzable) == nothing
    @test check_all_qualified_accesses_via_owners(KeldyshContraction) == nothing
    @test check_no_self_qualified_accesses(KeldyshContraction) == nothing
end

@testset "best practices" begin
    Aqua.test_ambiguities([KeldyshContraction]; broken=false)
    Aqua.test_all(KeldyshContraction; ambiguities=false)
end
