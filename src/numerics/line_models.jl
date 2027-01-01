# From a line model to numbers. For one momentum k a line is a function of ω alone, its slice:
# a rational function, δ functions, a thermal combination of the two, or a user function.

#########################
#  Polynomials in ω, lowest power first
#########################

const FrequencyPolynomial = Vector{ComplexF64}

function multiply(a::FrequencyPolynomial, b::FrequencyPolynomial)::FrequencyPolynomial
    (isempty(a) || isempty(b)) && return ComplexF64[]
    out = zeros(ComplexF64, length(a) + length(b) - 1)
    for (i, x) in enumerate(a), (j, y) in enumerate(b)
        out[i + j - 1] += x * y
    end
    return out
end

function add_scaled!(a::FrequencyPolynomial, b::FrequencyPolynomial, factor::Number)
    while length(a) < length(b)
        push!(a, zero(ComplexF64))
    end
    for (i, y) in enumerate(b)
        a[i] += factor * y
    end
    return a
end

function trim_degree!(a::FrequencyPolynomial)
    while !isempty(a) && iszero(last(a))
        pop!(a)
    end
    return a
end

"""Determinant of a matrix of polynomials, by expansion in the first row."""
function determinant(M::Matrix{FrequencyPolynomial})::FrequencyPolynomial
    n = size(M, 1)
    n == 0 && return ComplexF64[1]
    n == 1 && return copy(M[1, 1])
    out = ComplexF64[]
    for j in 1:n
        isempty(M[1, j]) && continue
        minor = determinant(M[2:n, setdiff(1:n, j)])
        add_scaled!(out, multiply(M[1, j], minor), isodd(j) ? 1 : -1)
    end
    return trim_degree!(out)
end

"""Entry `(i, j)` of `inv(M) * det(M)`."""
function adjugate(M::Matrix{FrequencyPolynomial}, i::Int, j::Int)::FrequencyPolynomial
    n = size(M, 1)
    minor = determinant(M[setdiff(1:n, j), setdiff(1:n, i)])
    return iseven(i + j) ? minor : -minor
end

function roots(p::FrequencyPolynomial)::Vector{ComplexF64}
    n = length(p) - 1
    n <= 0 && return ComplexF64[]
    n == 1 && return ComplexF64[-p[1] / p[2]]
    if n == 2
        half = -p[2] / 2p[3]
        shift = sqrt(half^2 - p[1] / p[3])
        # The larger root first, the other from the product: no cancellation.
        larger = abs(half + shift) >= abs(half - shift) ? half + shift : half - shift
        iszero(larger) && return ComplexF64[0, 0]
        return ComplexF64[larger, p[1] / p[3] / larger]
    end
    companion = zeros(ComplexF64, n, n)
    for i in 1:n
        i < n && (companion[i + 1, i] = 1)
        companion[i, n] = -p[i] / p[n + 1]
    end
    return eigvals(companion)
end

#########################
#  Slices: a line at one momentum
#########################

abstract type AbstractLineSlice end

"""
`numerator(ω) / (leading ∏(ω - z))`. The poles in `below` lie under the frequency contour, those in
`above` over it, also when they are real.
"""
struct RationalSlice <: AbstractLineSlice
    numerator::FrequencyPolynomial
    leading::ComplexF64
    below::Vector{ComplexF64}
    above::Vector{ComplexF64}
end

"""`∑ weight δ(ω - position)`, the Gᴷ of an undamped line in equilibrium."""
struct DeltaSlice <: AbstractLineSlice
    positions::Vector{Float64}
    weights::Vector{ComplexF64}
end

"""`F(ω) (Gᴿ(ω + iΓ) - Gᴬ(ω - iΓ))`"""
struct ThermalSlice{D,W} <: AbstractLineSlice
    retarded::RationalSlice
    advanced::RationalSlice
    distribution::D
    width::W
end

"""A rational slice at the frequency `ω + iΓ(ω)`."""
struct BroadenedSlice{W} <: AbstractLineSlice
    slice::RationalSlice
    sign::Int
    width::W
end

"""A user model. `below` and `above` are its declared poles."""
struct ModelSlice{M,C<:AbstractComponent,K,P} <: AbstractLineSlice
    model::M
    line::Line
    component::C
    momentum::K
    params::P
    is_rational::Bool
    below::Vector{ComplexF64}
    above::Vector{ComplexF64}
end

width_at(width::Real, ω) = float(width)
width_at(width, ω) = width(real(ω))

function value(s::RationalSlice, ω::Number)::ComplexF64
    isempty(s.numerator) && return zero(ComplexF64)
    denominator = s.leading
    for z in s.below
        denominator *= ω - z
    end
    for z in s.above
        denominator *= ω - z
    end
    return evalpoly(ComplexF64(ω), s.numerator) / denominator
end
function value(s::ThermalSlice, ω::Number)::ComplexF64
    Γ = width_at(s.width, ω)
    return s.distribution(ω) *
           (value(s.retarded, ω + im * Γ) - value(s.advanced, ω - im * Γ))
end
value(s::BroadenedSlice, ω::Number)::ComplexF64 =
    value(s.slice, ω + s.sign * im * width_at(s.width, ω))
function value(s::ModelSlice, ω::Number)::ComplexF64
    return line_value(s.model, s.line, s.component, ω, s.momentum, s.params)
end
function value(::DeltaSlice, ::Number)
    return throw(
        ArgumentError(
            "the Keldysh line of an undamped mode is a δ function and has no value at one frequency; use Residues(), or give the line a width: thermal(β; μ, width)",
        ),
    )
end

"""Power of ω with which the slice falls off, if it is a rational function."""
decay_degree(s::RationalSlice)::Int =
    length(s.numerator) - 1 - length(s.below) - length(s.above)
decay_degree(::ModelSlice)::Int = -1

is_rational(::RationalSlice) = true
is_rational(s::ModelSlice) = s.is_rational
is_rational(::AbstractLineSlice) = false

poles_below(s::Union{RationalSlice,ModelSlice}) = s.below
poles_above(s::Union{RationalSlice,ModelSlice}) = s.above
poles_below(::AbstractLineSlice) = ComplexF64[]
poles_above(::AbstractLineSlice) = ComplexF64[]

"""Residue at `z`, a simple pole of the slice."""
function residue(s::RationalSlice, z::ComplexF64)::ComplexF64
    denominator = s.leading
    is_first = true
    for poles in (s.below, s.above), other in poles
        if is_first && other == z
            is_first = false
            continue
        end
        denominator *= z - other
    end
    return evalpoly(z, s.numerator) / denominator
end

#########################
#  Parameters
#########################

"""Values of all symbols of `params`. The background φ̄ is the conjugate of φ."""
struct ParameterValues
    values::Dict{Symbol,Number}
end
function ParameterValues(params::NamedTuple)
    values = Dict{Symbol,Number}()
    for (name, x) in pairs(params)
        x isa Number ||
            throw(ArgumentError("the parameter $name needs a number, got $(typeof(x))"))
        values[name] = x
        values[Symbol(name, '\u0304')] = conj(x)
    end
    return ParameterValues(values)
end

function evaluate(c::Coeff, params::ParameterValues)::ComplexF64
    try
        return ExactScalars.evaluate(ComplexF64, c, params.values)
    catch e
        e isa KeyError || rethrow()
        throw(ArgumentError("the parameter $(e.key) has no value; pass it in params"))
    end
end

#########################
#  The free propagator with numbers
#########################

"""`value * ω^ω_power * k^k_powers`, one term of an entry of the quadratic form of S₀."""
struct QuadraticFormTerm
    row::Int
    column::Int
    ω_power::Int
    k_powers::NTuple{3,Int}
    value::ComplexF64
end

struct NumericalDistribution
    β::Float64
    μ::Float64
    scale::Float64                 # basis scale of Gᴷ
    statistics::Int                # 1 boson, -1 fermion, 0 classical field
end
function (F::NumericalDistribution)(ω::Number)
    F.statistics == 0 && return -inv(F.β * ω)
    x = F.β * (ω - F.μ) / 2
    return F.scale * (F.statistics == 1 ? coth(x) : tanh(x))
end

"""
One entry of Gᴿ or Gᴬ: the block of the quadratic form of S₀ whose inverse contains it, and its
place in that inverse. `is_coupled` is false if the two fields are in different blocks.
"""
struct CausalEntry
    rows::Vector{Int}
    columns::Vector{Int}
    row::Int
    column::Int
    is_coupled::Bool
end

function CausalEntry(rows::Vector{Int}, columns::Vector{Int}, i::Int, j::Int)
    row, column = findfirst(==(i), columns), findfirst(==(j), rows)
    (row === nothing || column === nothing) &&
        return CausalEntry(rows, columns, 0, 0, false)
    return CausalEntry(rows, columns, row, column, true)
end

"""One component of a line of a [`PropagatorMatrix`](@ref), with values for the parameters."""
struct FreeLine{C<:AbstractComponent,W}
    line::Line
    component::C
    form::Vector{QuadraticFormTerm}
    retarded::CausalEntry
    advanced::CausalEntry
    keldysh_row::Int               # place of the two classical fields of Gᴷ in their blocks
    keldysh_column::Int
    has_noise::Bool
    is_damped::Bool
    is_dynamic::Bool
    distribution::NumericalDistribution
    has_distribution::Bool
    width::W
    on_shell::Bool
end

function quadratic_form_terms(
    P::PropagatorMatrix, params::ParameterValues
)::Vector{QuadraticFormTerm}
    variables = map(param_var, (FREQUENCY_NAME, MOMENTUM_NAMES...))
    out = QuadraticFormTerm[]
    for index in CartesianIndices(P.quadratic_form)
        c = P.quadratic_form[index]
        iszero(c) && continue
        orders = map(x -> 0:Int(last(ExactScalars.order_bounds(c, x))), variables)
        for powers in Iterators.product(orders...)
            monomial = prod(map(^, variables, powers))
            part = ExactScalars.coeff(c, monomial; vars=variables)
            iszero(part) && continue
            push!(
                out,
                QuadraticFormTerm(
                    index[1], index[2], powers[1], powers[2:4], evaluate(part, params)
                ),
            )
        end
    end
    return out
end

"""Largest number of momentum axes that S₀ depends on."""
function momentum_axes(P::PropagatorMatrix)::Int
    return maximum(
        axis for axis in 0:3 if axis == 0 || any(
            c -> ExactScalars.depends_on(c, param_var(MOMENTUM_NAMES[axis])),
            P.quadratic_form,
        )
    )
end

real_parameter(c::Coeff, params::ParameterValues)::Float64 = real(evaluate(c, params))

numerical_distribution(::NoDistribution, _, _, _) = NumericalDistribution(NaN, NaN, NaN, 1)
function numerical_distribution(
    d::ThermalDistribution, P::PropagatorMatrix, family::FieldFamily{Mixed}, params
)
    scale = real(
        ExactScalars.evaluate(ComplexF64, _family_basis_norm(P.contour, family).gk_scale)
    )
    statistics = if kms_statistics(family) isa ClassicalFDT
        0
    else
        is_fermionic(family) ? -1 : 1
    end
    return NumericalDistribution(
        real_parameter(d.β, params), real_parameter(d.μ, params), scale, statistics
    )
end

numerical_width(::NoDistribution, _) = 0.0
numerical_width(d::ThermalDistribution{Coeff}, params) = real_parameter(d.width, params)
numerical_width(d::ThermalDistribution, _) = d.width

is_on_shell(::NoDistribution) = false
is_on_shell(d::ThermalDistribution) = d.on_shell

function FreeLine(
    P::PropagatorMatrix,
    form::Vector{QuadraticFormTerm},
    line::Line,
    component::AbstractComponent,
    params::ParameterValues,
)
    i_R, j_R = line_slots(P, line, Retarded())
    i_A, j_A = line_slots(P, line, Advanced())
    left, right = causal_block(P, i_R), causal_block(P, j_A)
    has_noise = has_noise_term(P, left) || has_noise_term(P, right)
    has_distribution = !(P.distribution isa NoDistribution)
    has_noise && has_distribution && refuse_distribution(line)
    return FreeLine(
        line,
        component,
        form,
        CausalEntry(left.quantum, left.classical, i_R, j_R),
        CausalEntry(right.classical, right.quantum, i_A, j_A),
        something(findfirst(==(i_R), left.classical)),
        something(findfirst(==(j_A), right.classical)),
        has_noise,
        is_damped(P, left) && is_damped(P, right),
        any(c -> depends_on_frequency(P, c), left.classical),
        numerical_distribution(P.distribution, P, line.a, params),
        has_distribution,
        numerical_width(P.distribution, params),
        is_on_shell(P.distribution),
    )
end

function polynomial_block(
    form::Vector{QuadraticFormTerm}, rows::Vector{Int}, columns::Vector{Int}, k
)::Matrix{FrequencyPolynomial}
    M = [ComplexF64[] for _ in rows, _ in columns]
    for t in form
        i = findfirst(==(t.row), rows)
        j = findfirst(==(t.column), columns)
        (i === nothing || j === nothing) && continue
        p = M[i, j]
        while length(p) <= t.ω_power
            push!(p, zero(ComplexF64))
        end
        x = t.value
        for (axis, power) in enumerate(t.k_powers)
            power == 0 || (x *= k[axis]^power)
        end
        p[t.ω_power + 1] += x
    end
    foreach(trim_degree!, M)
    return M
end

const REAL_POLE_TOLERANCE = 1e-6
const NO_POLES = ComplexF64[]
const ZERO_SLICE = RationalSlice(ComplexF64[], 1, NO_POLES, NO_POLES)

# An undamped S₀ has real poles. An imaginary part is rounding, or an instability.
function line_poles(l::FreeLine, det::FrequencyPolynomial)::Vector{ComplexF64}
    zs = roots(det)
    l.is_damped && return zs
    return map(zs) do z
        abs(imag(z)) <= REAL_POLE_TOLERANCE * (1 + abs(z)) || unstable_line(l, z)
        return complex(real(z))
    end
end

function unstable_line(l::FreeLine, z)
    return throw(ArgumentError("$(l.line.a.name) is unstable: S₀ gives Gᴿ the pole ω = $z"))
end

"""Block of the quadratic form at momentum `k`, its determinant and the poles of its inverse."""
function inverse_block(l::FreeLine, entry::CausalEntry, k)
    M = polynomial_block(l.form, entry.rows, entry.columns, k)
    det = determinant(M)
    isempty(det) && throw(ArgumentError("the S₀ block of $(l.line.a.name) is singular"))
    return M, last(det), line_poles(l, det)
end

function retarded_slice(l::FreeLine, k)::RationalSlice
    l.retarded.is_coupled || return ZERO_SLICE
    M, leading, zs = inverse_block(l, l.retarded, k)
    foreach(z -> imag(z) <= 0 || unstable_line(l, z), zs)
    return RationalSlice(
        adjugate(M, l.retarded.row, l.retarded.column), leading, zs, NO_POLES
    )
end
function advanced_slice(l::FreeLine, k)::RationalSlice
    l.advanced.is_coupled || return ZERO_SLICE
    M, leading, zs = inverse_block(l, l.advanced, k)
    foreach(z -> imag(z) >= 0 || unstable_line(l, conj(z)), zs)
    return RationalSlice(
        adjugate(M, l.advanced.row, l.advanced.column), leading, NO_POLES, zs
    )
end

"""The line `l` as a function of ω at the momentum `k`, a tuple."""
slice(l::FreeLine{Retarded}, k) = broaden(retarded_slice(l, k), 1, l)
slice(l::FreeLine{Advanced}, k) = broaden(advanced_slice(l, k), -1, l)
function slice(l::FreeLine{Keldysh}, k)
    l.has_noise && return noise_slice(l, k)
    l.is_dynamic || return ZERO_SLICE
    l.has_distribution || missing_distribution(l.line.a)
    retarded, advanced = retarded_slice(l, k), advanced_slice(l, k)
    is_sharp = l.width isa Float64 && iszero(l.width)
    if !l.is_damped && (is_sharp || l.on_shell)
        l.width isa Float64 ||
            throw(ArgumentError("on_shell=true needs a constant width, got a function"))
        s = delta_slice(l, retarded)
        return is_sharp ? s : lorentzian_slice(s, l.width)
    end
    l.distribution.statistics == 1 &&
        l.width isa Float64 &&
        !is_sharp &&
        throw(
            ArgumentError(
                "a constant width for the thermal boson $(l.line.a.name) is not integrable, because F(ω) diverges at ω = μ. " *
                "Pass a width that vanishes there, width=ω -> Γ(ω), put the loss and pump in S₀ with jump_ops, or take F at the pole energy with on_shell=true",
            ),
        )
    return ThermalSlice(retarded, advanced, l.distribution, l.width)
end

function broaden(s::RationalSlice, sign::Int, l::FreeLine)
    return l.is_dynamic && !l.has_noise ? BroadenedSlice(s, sign, l.width) : s
end
function broaden(s::RationalSlice, sign::Int, l::FreeLine{<:AbstractComponent,Float64})
    (iszero(l.width) || l.has_noise || !l.is_dynamic) && return s
    z0 = sign * im * l.width
    return RationalSlice(
        shift_argument(s.numerator, z0), s.leading, s.below .- z0, s.above .- z0
    )
end

"""Coefficients of `p(ω + z)`."""
function shift_argument(p::FrequencyPolynomial, z::Number)::FrequencyPolynomial
    out = ComplexF64[]
    for c in Iterators.reverse(p)
        out = add_scaled!(multiply(out, ComplexF64[z, 1]), ComplexF64[c], 1)
    end
    return out
end

"""F(ω)(Gᴿ - Gᴬ) of an undamped line: `-2πi F(z) residue(z) δ(ω - z)` for every pole."""
function delta_slice(l::FreeLine, retarded::RationalSlice)::DeltaSlice
    positions = real.(retarded.below)
    weights = ComplexF64[
        -2π * im * l.distribution(z) * residue(retarded, complex(z)) for z in positions
    ]
    all(isfinite, weights) || throw(
        ArgumentError(
            "the Keldysh line of $(l.line.a.name) diverges: it has a double pole, or a pole at the chemical potential",
        ),
    )
    return DeltaSlice(positions, weights)
end

"""δ functions as Lorentzians of half width Γ."""
function lorentzian_slice(s::DeltaSlice, Γ::Float64)::RationalSlice
    below = ComplexF64[z - im * Γ for z in s.positions]
    above = conj.(below)
    numerator = ComplexF64[]
    for (j, weight) in enumerate(s.weights)
        others = ComplexF64[weight * Γ / π]
        for i in eachindex(below)
            i == j && continue
            others = multiply(multiply(others, [-below[i], 1]), [-above[i], 1])
        end
        add_scaled!(numerator, others, 1)
    end
    return RationalSlice(trim_degree!(numerator), 1, below, above)
end

"""Gᴷ = -Gᴿ Pᴷ Gᴬ with the noise Pᴷ of S₀."""
function noise_slice(l::FreeLine, k)::RationalSlice
    M_R, leading_R, below = inverse_block(l, l.retarded, k)
    M_A, leading_A, above = inverse_block(l, l.advanced, k)
    for z in Iterators.flatten((below, conj.(above)))
        imag(z) > 0 && unstable_line(l, z)
        -imag(z) > 1e-13 * (1 + abs(z)) || throw(
            ArgumentError(
                "S₀ has noise for $(l.line.a.name) but its pole ω = $z is undamped, so Gᴷ has no steady state",
            ),
        )
    end
    noise = polynomial_block(l.form, l.retarded.rows, l.advanced.columns, k)
    numerator = ComplexF64[]
    for a in axes(noise, 1), b in axes(noise, 2)
        isempty(noise[a, b]) && continue
        left = adjugate(M_R, l.keldysh_row, a)
        right = adjugate(M_A, b, l.keldysh_column)
        add_scaled!(numerator, multiply(multiply(left, noise[a, b]), right), -1)
    end
    return RationalSlice(trim_degree!(numerator), leading_R * leading_A, below, above)
end

#########################
#  Lines of any model
#########################

"""A line of a user model, or a table `(R=f, A=g, K=h)` of functions of (ω, k)."""
struct ModelLine{M,C<:AbstractComponent,P}
    model::M
    line::Line
    component::C
    params::P
end

"""A line without frequency dependence: disorder or an instantaneous interaction."""
struct StaticLine{F}
    correlator::F
end

"""
    poles(model, line::Line, k)

Poles of the retarded part of a line model at momentum `k`. Optional: with it, `Residues()`
accepts the model.
"""
function poles end

"""A momentum as the user writes it: a number in one dimension, a tuple otherwise."""
user_momentum(k::NTuple{1}) = only(k)
user_momentum(k::Tuple) = k

function slice(l::ModelLine, k)
    p = user_momentum(k)
    is_rational = applicable(poles, l.model, l.line, p)
    below, above = NO_POLES, NO_POLES
    if is_rational
        zs = convert(Vector{ComplexF64}, collect(poles(l.model, l.line, p)))
        all(z -> imag(z) < 0, zs) || throw(
            ArgumentError(
                "poles($(typeof(l.model)), line, k) must lie below the real axis"
            ),
        )
        l.component isa Advanced || (below = zs)
        l.component isa Retarded || (above = conj.(zs))
    end
    return ModelSlice(l.model, l.line, l.component, p, l.params, is_rational, below, above)
end
slice(l::StaticLine{<:Number}, k) = constant_slice(l.correlator)
slice(l::StaticLine, k) = constant_slice(l.correlator(user_momentum(k)))
constant_slice(x::Number) = RationalSlice(ComplexF64[x], 1, NO_POLES, NO_POLES)

"""Value of a table entry, a function of (ω, k). An extension adds interpolants."""
table_value(f, ω, k) = f(ω, k)

struct TabulatedLine{T<:NamedTuple{(:R, :A, :K)}} <: AbstractLineModel
    components::T
end
function line_value(m::TabulatedLine, ::Line, ::Retarded, ω, k, _)
    return table_value(m.components.R, ω, k)
end
function line_value(m::TabulatedLine, ::Line, ::Advanced, ω, k, _)
    return table_value(m.components.A, ω, k)
end
line_value(m::TabulatedLine, ::Line, ::Keldysh, ω, k, _) = table_value(m.components.K, ω, k)

function line_value(
    P::PropagatorMatrix, l::Line, c::AbstractComponent, ω::Number, k, params::NamedTuple
)
    values = ParameterValues(params)
    free_line = FreeLine(P, quadratic_form_terms(P, values), l, c, values)
    return value(slice(free_line, momentum_tuple(k)), ω)
end

momentum_tuple(k::Number) = (Float64(k),)
momentum_tuple(k::Tuple) = map(Float64, k)

"""
    poles(P::PropagatorMatrix; k, params)

Poles of Gᴿ in the complex ω plane, with multiplicity, for all fields of `P` or for the block
`P[field]`. Unstable poles have a positive imaginary part. `k` is needed if S₀ has spatial
derivatives.

# Examples

```jldoctest
julia> @qfields a::Boson; @params ε κ;

julia> S = keldysh_action(im * bar(a) * partial(a, :t) - ε * bar(a) * a; jump_ops=[a => κ]);

julia> poles(free_propagator(S); params=(ε=1.0, κ=0.4))
1-element Vector{ComplexF64}:
 1.0 - 0.2im
```
"""
function poles(P::PropagatorMatrix; k=(), params::NamedTuple=NamedTuple())
    momentum = momentum_tuple(k)
    axes_needed = momentum_axes(P)
    length(momentum) >= axes_needed || throw(
        ArgumentError(
            "S₀ has derivatives along $axes_needed spatial axes; pass the momentum k with as many components",
        ),
    )
    form = quadratic_form_terms(P, ParameterValues(params))
    zs = ComplexF64[]
    for block in selected_blocks(P)
        append!(
            zs,
            roots(
                determinant(
                    polynomial_block(form, block.quantum, block.classical, momentum)
                ),
            ),
        )
    end
    return sort!(zs; by=z -> (real(z), imag(z)))
end
