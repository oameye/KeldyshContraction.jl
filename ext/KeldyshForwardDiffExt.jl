module KeldyshForwardDiffExt

using ForwardDiff: ForwardDiff
using KeldyshContraction: KeldyshContraction, Coeff
using ExactCoefficients: ExactCoefficients

function KeldyshContraction._eval_coeff(::Type{D}, c::Coeff)::D where {D<:ForwardDiff.Dual}
    return ExactCoefficients.scalar_value(D, c)
end

function KeldyshContraction._eval_coeff(
    ::Type{Complex{D}}, c::Coeff
)::Complex{D} where {D<:ForwardDiff.Dual}
    return ExactCoefficients.scalar_value(Complex{D}, c)
end

end
