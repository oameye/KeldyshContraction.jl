module KeldyshFastInterpolationsExt

using FastInterpolations: AbstractInterpolant1D, AbstractInterpolantND
using KeldyshContraction: KeldyshContraction

# A table over ω, or over (ω, k...), is known on the real axis only.
function real_frequency(ω::Number)::Float64
    iszero(imag(ω)) || throw(
        ArgumentError("an interpolated line has no value at the complex frequency $ω")
    )
    return real(ω)
end

KeldyshContraction.table_value(G::AbstractInterpolant1D, ω, _) = G(real_frequency(ω))
function KeldyshContraction.table_value(G::AbstractInterpolantND, ω, k)
    return G((real_frequency(ω), k...))
end

end
