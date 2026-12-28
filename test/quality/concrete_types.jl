using Test
using CheckConcreteStructs: all_concrete
using ForwardDiff
using KeldyshContraction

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
            0x04,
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

    ext = Base.get_extension(KeldyshContraction, :KeldyshForwardDiffExt)
    @test ext !== nothing
    @test all_concrete(ext)
end
