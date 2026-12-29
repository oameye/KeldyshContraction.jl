using KeldyshContraction
using Test
using Aqua
using CheckConcreteStructs: all_concrete
using ExplicitImports

@testset "Concretely typed" begin
    # Concrete instantiations for structs whose fields contain NTuple{N, ...} (where
    # CheckConcreteStructs v0.1 cannot call fieldtypes on an unbound N TypeVar).
    ntuple_instantiations = Dict{Symbol,Type}(
        :CausalFrequencyReductionPlan => KeldyshContraction.CausalFrequencyReductionPlan{2},
        :CausalFrequencyReductionResult =>
            KeldyshContraction.CausalFrequencyReductionResult{
                KeldyshContraction.ComplexRationals,KeldyshContraction.Boson,2
            },
        :CausalFrequencySupportReductionResult =>
            KeldyshContraction.CausalFrequencySupportReductionResult{
                KeldyshContraction.ComplexRationals,KeldyshContraction.Boson,2
            },
        :_GridLookup => KeldyshContraction._GridLookup{1,Float64},
        :CompiledCollision => KeldyshContraction.CompiledCollision{
            1,
            Float64,
            Float64,
            KeldyshContraction.Boson,
            typeof(identity),
            NamedTuple{(),Tuple{}},
            (:ψ,),
            (),
        },
        :GenericContourStorage =>
            KeldyshContraction.GenericContourStorage{(:G11, :G12),Matrix{ComplexF64},2},
    )

    checked = 0
    for name in names(KeldyshContraction; all=true)
        x = getproperty(KeldyshContraction, name)
        x isa Type || continue
        uw = Base.unwrap_unionall(x)
        uw isa Union && continue
        isabstracttype(uw) && continue
        isstructtype(uw) || continue
        uw <: Function && continue
        parentmodule(uw) === KeldyshContraction || continue
        target_T = get(ntuple_instantiations, name, x)
        @test all_concrete(target_T; verbose=true)
        checked += 1
    end
    @test checked >= 200
end

@testset "No global mutable Ref state" begin
    src = joinpath(pkgdir(KeldyshContraction), "src")
    ref_pat = r"^(?:const\s+)?[A-Za-z_]\w*\s*=\s*(?:Base\.)?Ref(?:\{|\()"m
    for (root, _, files) in walkdir(src)
        for file in files
            endswith(file, ".jl") || continue
            path = joinpath(root, file)
            @test !occursin(ref_pat, read(path, String))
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
