module KeldyshForwardDiffExt

using ForwardDiff: ForwardDiff
using KeldyshContraction: KeldyshContraction, ExactScalar
using ExactScalars: ExactScalars

function KeldyshContraction._eval_coeff(
    ::Type{D}, c::ExactScalar
)::D where {D<:ForwardDiff.Dual}
    return ExactScalars.evaluate(D, c)
end

function KeldyshContraction._eval_coeff(
    ::Type{Complex{D}}, c::ExactScalar
)::Complex{D} where {D<:ForwardDiff.Dual}
    return ExactScalars.evaluate(Complex{D}, c)
end

end
