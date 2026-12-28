using KeldyshContraction
using Test
using Aqua
using CheckConcreteStructs: all_concrete
using ExplicitImports

@testset "Concretely typed" begin
    # Layer 1: Core field traits, exact coefficients, spaces, tensors, contours, QExpr
    all_concrete(KeldyshContraction.FieldFamily{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.FieldFamily{KeldyshContraction.Fermion})
    all_concrete(KeldyshContraction.FieldFamily{KeldyshContraction.Mixed})
    all_concrete(KeldyshContraction.Field{KeldyshContraction.Boson})
    all_concrete(KeldyshContraction.FieldIndex)
    all_concrete(KeldyshContraction.FieldIndices)
    all_concrete(KeldyshContraction.ParameterPower)
    all_concrete(KeldyshContraction.ParameterMonomial)
    all_concrete(KeldyshContraction.LinearMomentum)
    all_concrete(KeldyshContraction.MomentumVariable)
    all_concrete(KeldyshContraction.MomentumBasis)
    all_concrete(KeldyshContraction.MomentumComponent)
    all_concrete(KeldyshContraction.MomentumMonomial)
    all_concrete(KeldyshContraction.MomentumPolynomial{KeldyshContraction.ComplexRationals})
    all_concrete(KeldyshContraction.BranchId)
    all_concrete(KeldyshContraction.Mat2{KeldyshContraction.ExactNum})
    all_concrete(KeldyshContraction.BasisNormalization)
    all_concrete(KeldyshContraction.ContourMeta)
    all_concrete(KeldyshContraction.KeldyshContour)
    all_concrete(KeldyshContraction.KonstantinovPerelContour{Float64})
    all_concrete(KeldyshContraction.IndexSpace)
    all_concrete(KeldyshContraction.SymIndex)
    all_concrete(KeldyshContraction.TensorAtom)
    all_concrete(KeldyshContraction.FieldAtom)
    all_concrete(KeldyshContraction.CFieldAtom)
    all_concrete(KeldyshContraction.KernelAtom)
    all_concrete(KeldyshContraction.FactorKey)
    all_concrete(KeldyshContraction.WeightExpr)
    all_concrete(KeldyshContraction.FieldMonomial)
    all_concrete(KeldyshContraction.QExpr)
    all_concrete(KeldyshContraction.Action)

    # Layer 3: Unified Diagram IR & Resummation
    all_concrete(KeldyshContraction.FieldSpec)
    all_concrete(KeldyshContraction.PropagatorLineSpec)
    all_concrete(KeldyshContraction.ExternalLeg)
    all_concrete(KeldyshContraction.PropagatorEdge)
    all_concrete(KeldyshContraction.IndexSkeleton)
    all_concrete(KeldyshContraction.FeynmanGraph)
    all_concrete(KeldyshContraction.MomentumEdgeFlow)
    all_concrete(KeldyshContraction.MomentumFlowData)
    all_concrete(KeldyshContraction.DiagramKey{KeldyshContraction.CoordinateRep})
    all_concrete(KeldyshContraction.DiagramKey{KeldyshContraction.MomentumRep})
    all_concrete(
        KeldyshContraction.DiagramExpr{
            KeldyshContraction.MomentumRep,KeldyshContraction.SelfEnergyRole
        },
    )
    all_concrete(
        KeldyshContraction.DiagramExpr{
            KeldyshContraction.MomentumRep,KeldyshContraction.EffectiveActionRole
        },
    )
    all_concrete(KeldyshContraction.NambuSelfEnergy{KeldyshContraction.MomentumRep})
    all_concrete(KeldyshContraction.PropagatorHandle)
    all_concrete(KeldyshContraction.ResummedPropagator)
    all_concrete(KeldyshContraction.PropagatorRule)

    # Layer 4: Kinetics, WignerJet, Contours, Finite-Width & Compilation
    all_concrete(KeldyshContraction.HomogeneousWignerContext)
    all_concrete(KeldyshContraction.InhomogeneousWignerContext)
    all_concrete(
        KeldyshContraction.KineticSelfEnergy{
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Mixed,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(
        KeldyshContraction.OffShellCollisionExpression{
            ComplexF64,
            KeldyshContraction.Boson,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(KeldyshContraction.SpectralDispersiveTerm{KeldyshContraction.Boson})
    all_concrete(
        KeldyshContraction.CollisionKernel{
            KeldyshContraction.ComplexRationals,
            KeldyshContraction.Mixed,
            0,
            KeldyshContraction.HomogeneousWignerContext,
        },
    )
    all_concrete(KeldyshContraction.Lorentzian{Float64,Float64,Float64})
    all_concrete(KeldyshContraction.Quasiparticle)
    all_concrete(KeldyshContraction.MomentumGrid{1,Float64})
    all_concrete(KeldyshContraction.WignerJet{1,Float64,Float64,Nothing,Nothing})
    all_concrete(
        KeldyshContraction.WignerJet{
            2,
            Matrix{Float64},
            Tuple{Matrix{Float64},Matrix{Float64}},
            Matrix{Matrix{Float64}},
            Nothing,
        },
    )
    all_concrete(KeldyshContraction.KeldyshStorage{Matrix{ComplexF64}})
    all_concrete(KeldyshContraction.KPStorage{Matrix{ComplexF64}})
    all_concrete(
        KeldyshContraction.ContourBlock{
            KeldyshContraction.KeldyshContour,
            KeldyshContraction.Boson,
            KeldyshContraction.KeldyshStorage{Matrix{ComplexF64}},
        },
    )
    all_concrete(KeldyshContraction.ContourGrid{KeldyshContraction.KeldyshContour,Float64})
    all_concrete(
        KeldyshContraction.CompiledContourSelfEnergy{
            KeldyshContraction.KeldyshContour,Float64,NamedTuple{(),Tuple{}}
        },
    )

    # Layer 5: Unified Display Projection Trait & Rendered wrapper
    all_concrete(KeldyshContraction.Rendered{:svg})
    all_concrete(KeldyshContraction.DisplayWeight)
    all_concrete(KeldyshContraction.DisplayExternalLeg)
    all_concrete(KeldyshContraction.DisplayEdge)
    all_concrete(KeldyshContraction.DisplayVertex)
    all_concrete(KeldyshContraction.DisplayChain)
    all_concrete(KeldyshContraction.DisplayTerm)
    all_concrete(KeldyshContraction.DisplayDocument)
    all_concrete(KeldyshContraction.PlainMath)
    all_concrete(KeldyshContraction.LatexMath)
    all_concrete(KeldyshContraction.TypstMath)
end

@testset "No global mutable Ref state" begin
    src = joinpath(pkgdir(KeldyshContraction), "src")
    for (root, _, files) in walkdir(src)
        for file in files
            endswith(file, ".jl") || continue
            path = joinpath(root, file)
            @test !occursin("const show_brackets = Ref", read(path, String))
        end
    end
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
        KeldyshContraction.Regularization,
        KeldyshContraction.KeldyshIndex,
        KeldyshContraction.Orientation,
        KeldyshContraction.IndexKind,
        KeldyshContraction.FieldStatistics,
        KeldyshContraction.BranchKind,
        KeldyshContraction.IndexVariance,
        KeldyshContraction.MetricKind,
        KeldyshContraction.FieldKindTag,
        KeldyshContraction.LineRole,
        KeldyshContraction.CausalDirection,
        KeldyshContraction.HandleKind,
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
