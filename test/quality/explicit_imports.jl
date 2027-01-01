using Test
using ExplicitImports:
    check_no_implicit_imports,
    check_all_explicit_imports_via_owners,
    check_all_explicit_imports_are_public,
    check_no_stale_explicit_imports,
    check_all_qualified_accesses_via_owners,
    check_no_self_qualified_accesses
using ForwardDiff
using KeldyshContraction

@testset "ExplicitImports" begin
    allow_unanalyzable = (
        KeldyshContraction.Regularization,
        KeldyshContraction.KeldyshIndex,
        KeldyshContraction.BosonIndex,
        KeldyshContraction.Orientation,
        KeldyshContraction.IndexKind,
        KeldyshContraction.FieldStatistics,
        KeldyshContraction.BranchKind,
        KeldyshContraction.IndexVariance,
        KeldyshContraction.MetricKind,
        KeldyshContraction.FieldKindTag,
        KeldyshContraction.LineRole,
        KeldyshContraction.CausalDirection,
        KeldyshContraction.TensorSpecies,
        KeldyshContraction.ContourKind,
        KeldyshContraction.BasisKind,
        KeldyshContraction.KernelComponent,
        KeldyshContraction.PropagatorComponent,
        KeldyshContraction.PropagatorPairing,
        KeldyshContraction.ChannelKind,
        KeldyshContraction.VariationMode,
        KeldyshContraction.StochasticCalculus,
        KeldyshContraction.OperatorOrdering,
        KeldyshContraction.MetricSignature,
        KeldyshContraction.InvariantKind,
    )

    @test check_no_implicit_imports(KeldyshContraction; allow_unanalyzable) === nothing
    @test check_all_explicit_imports_via_owners(KeldyshContraction) === nothing
    @test check_all_explicit_imports_are_public(KeldyshContraction) === nothing
    @test check_no_stale_explicit_imports(KeldyshContraction; allow_unanalyzable) ===
        nothing
    @test check_all_qualified_accesses_via_owners(KeldyshContraction) === nothing
    @test check_no_self_qualified_accesses(KeldyshContraction) === nothing

    ext = Base.get_extension(KeldyshContraction, :KeldyshForwardDiffExt)
    @test ext !== nothing
    @test check_no_implicit_imports(ext) === nothing
    @test check_all_explicit_imports_via_owners(ext) === nothing
    @test check_all_explicit_imports_are_public(ext) === nothing
    @test check_no_stale_explicit_imports(ext) === nothing
    @test check_all_qualified_accesses_via_owners(ext) === nothing
    @test check_no_self_qualified_accesses(ext) === nothing
end
