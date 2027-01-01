# Numbers from diagrams: every diagram is a product of lines, each a function of one frequency
# at fixed momenta. The momenta run over a grid, the frequency integral follows a rule.

abstract type AbstractFrequencyRule end

"""
    Residues()

Exact frequency integral over the poles of the lines, for one loop frequency. A line that is not
a rational function of ω needs [`Quadrature`](@ref). At an external frequency with the other sign
of the imaginary part the result is the analytic continuation: Σᴿ below the real axis.
"""
struct Residues <: AbstractFrequencyRule end

"""
    Quadrature(ωs; weights)

Frequency integral as a sum over the nodes `ωs`, with trapezoid weights by default. It takes any
line with a width and any number of loops.
"""
struct Quadrature <: AbstractFrequencyRule
    nodes::Vector{Float64}
    weights::Vector{Float64}
end
function Quadrature(ωs::AbstractVector{<:Real}; weights=trapezoid_weights(ωs))
    length(weights) == length(ωs) ||
        throw(DimensionMismatch("Quadrature needs one weight per frequency"))
    return Quadrature(collect(Float64, ωs), collect(Float64, weights))
end

function trapezoid_weights(xs::AbstractVector{<:Real})::Vector{Float64}
    n = length(xs)
    n >= 2 || throw(ArgumentError("trapezoid weights need at least two points"))
    return [(xs[min(i + 1, n)] - xs[max(i - 1, 1)]) / 2 for i in eachindex(xs)]
end

"""No rule: the domain integrates over momenta only."""
struct NoFrequencyRule <: AbstractFrequencyRule end

"""
    Domain(grid::MomentumGrid, rule)
    Domain(rule)

Where [`integrate`](@ref) sums: the momentum grid of every loop and the rule for the loop
frequency, [`Residues`](@ref) or [`Quadrature`](@ref). `Domain(rule)` is for modes without a
momentum.
"""
struct Domain{G<:MomentumGrid,R<:AbstractFrequencyRule} <: AbstractLoopDomain
    grid::G
    rule::R
    has_momentum::Bool
end
Domain(grid::MomentumGrid, rule::AbstractFrequencyRule) = Domain(grid, rule, true)
Domain(grid::MomentumGrid) = Domain(grid, NoFrequencyRule(), true)
function Domain(rule::AbstractFrequencyRule)
    return Domain(MomentumGrid([0.0]; weights=[1.0], measure=1.0), rule, false)
end

function Base.isequal(a::Domain, b::Domain)::Bool
    return isequal(a.grid.points, b.grid.points) &&
           isequal(a.grid.weights, b.grid.weights) &&
           isequal(a.grid.measure_factor, b.grid.measure_factor) &&
           isequal(a.rule, b.rule) &&
           a.has_momentum == b.has_momentum
end
Base.isequal(a::Quadrature, b::Quadrature)::Bool =
    isequal(a.nodes, b.nodes) && isequal(a.weights, b.weights)

momentum_dimension(D::Domain) = D.has_momentum ? length(first(D.grid.points)) : 0

function check_dimension(P::PropagatorMatrix, D::Domain)::Nothing
    n = momentum_axes(P)
    n <= momentum_dimension(D) && return nothing
    D.has_momentum || throw(
        ArgumentError("S₀ has spatial derivatives, so the domain needs a MomentumGrid")
    )
    return throw(
        ArgumentError(
            "S₀ has derivatives along $n axes and the grid has $(momentum_dimension(D)); use tuples as grid points",
        ),
    )
end

#########################
#  Compiled diagrams
#########################

"""One line of a diagram: which line, and its momentum and frequency in the loop basis."""
struct IntegrandEdge
    line::Int
    momentum::Vector{Float64}
    frequency::Vector{Float64}
end

"""A factor `∑ coefficients[i] pᵢ[axis]` of a vertex with derivatives; axis 0 is ω."""
struct KinematicFactor
    axis::Int
    coefficients::Vector{Float64}
end

struct IntegrandWeight
    value::ComplexF64
    factors::Vector{KinematicFactor}
end

struct IntegrandDiagram
    weights::Vector{IntegrandWeight}
    edges::Vector{IntegrandEdge}
    n_loops::Int
    frequency_loops::Vector{Int}     # basis positions of the loops with a frequency integral
    time_shift::Int                  # sign of the time shift that a single loop carries
end

"""
    compile(x::DiagramExpr, D::Domain; lines, params)

The integrand of `x` as a callable `f(loops, at)`, without the measure. `loops` holds one
`(ω, k...)` per loop. [`integrate`](@ref) takes it in place of `x`.
"""
struct Integrand{L}
    lines::Vector{L}
    diagrams::Vector{IntegrandDiagram}
    external_names::Vector{Symbol}
end

function compile(
    x::DiagramExpr{MomentumRep}, D::Domain; lines=(), params::NamedTuple=NamedTuple()
)
    entries = line_entries(lines)
    for (key, _) in entries
        matches_expression(key, x) || throw(
            ArgumentError(
                "lines: $(describe_key(key)) matches no line; the expression has the fields $(join((f.name for f in x.families), ", "))",
            ),
        )
    end
    return compile(x, D, entries, params)
end

function compile(
    x::DiagramExpr{MomentumRep}, D::Domain, entries::Vector{Pair{Any,Any}}, params
)
    _check_single_component_for_symbolic_sub(x)
    values = ParameterValues(params)
    models = LineModels(
        entries,
        x.free_action,
        x.resummed,
        IdDict{Any,Any}(),
        IdDict{Any,Vector{QuadraticFormTerm}}(),
        values,
        params,
        D,
    )
    line_index = Dict{Tuple{Line,PropagatorComponent.T},Int}()
    bound = Any[]
    diagrams = IntegrandDiagram[]
    external_names = Symbol[]
    for (key, w) in weighted_pairs(x)
        flow = key.momentum
        n_external = Int(flow.n_external)
        external_names = flow.basis_labels[1:n_external]
        edges = IntegrandEdge[]
        for (e, p) in zip(key.graph.edges, flow.edge_flows)
            is_equal_time_line(e.spec) && continue
            line = Line(e)
            index = get!(line_index, (line, e.spec.component)) do
                push!(bound, bind_line(models, line, e.spec.component))
                return length(bound)
            end
            push!(
                edges, IntegrandEdge(index, coefficients(p.spatial), coefficients(p.freq))
            )
        end
        frequency_loops = [
            l for l in (n_external + 1):length(flow.basis_labels) if
            any(e -> !iszero(e.frequency[l]), edges)
        ]
        push!(
            diagrams,
            IntegrandDiagram(
                integrand_weights(w, x.contour, values),
                edges,
                Int(flow.n_loops),
                frequency_loops,
                loop_time_shift(key, frequency_loops),
            ),
        )
    end
    return Integrand([l for l in bound], diagrams, external_names)
end

coefficients(p::LinearMomentum)::Vector{Float64} = Float64[p[i] for i in 1:length(p)]

function integrand_weights(
    w::WeightExpr, contour::ContourMeta, params::ParameterValues
)::Vector{IntegrandWeight}
    return map(w.terms) do (factor, c)
        is_scalar_factor(factor) || throw(
            ArgumentError(
                "the weight $w has a kernel or tensor factor and is not a scalar"
            ),
        )
        value = evaluate(c * background_amplitude(factor.cfields, contour), params)
        factors = [
            KinematicFactor(derivative_axis_slot(f.axis) - 1, coefficients(f.momentum)) for
            f in factor.mom_monomial.factors
        ]
        return IntegrandWeight(value, factors)
    end
end

# A line from t to t + δ carries e^{-iωδ}. The total sign in a loop decides where the contour closes.
function loop_time_shift(key::DiagramKey, frequency_loops::Vector{Int})::Int
    edges, flows = key.graph.edges, key.momentum.edge_flows
    shifts = [
        is_equal_time_line(e.spec) ? 0 : Int(e.src_field.reg) - Int(e.dst_field.reg) for
        e in edges
    ]
    if length(frequency_loops) == 1
        l = only(frequency_loops)
        return Int(sign(sum(flows[i].freq[l] * shifts[i] for i in eachindex(edges))))
    end
    for l in frequency_loops
        carriers = findall(p -> !iszero(p.freq[l]), flows)
        length(carriers) == 1 &&
            shifts[only(carriers)] != 0 &&
            throw(
                ArgumentError(
                    "a time-shifted equal-time loop inside a multi-loop diagram has no rule yet",
                ),
            )
    end
    return 0
end

#########################
#  Which model a line has
#########################

"""The entries of `lines=`, the resummed lines, and G₀ from S₀ for every other field."""
struct LineModels{D<:Domain,P<:NamedTuple}
    entries::Vector{Pair{Any,Any}}
    free_action::Action
    resummed::Vector{ResummedLineDef}
    dressed_cache::IdDict{Any,Any}
    form_cache::IdDict{Any,Vector{QuadraticFormTerm}}
    values::ParameterValues
    params::P
    domain::D
end

function line_entries(lines)::Vector{Pair{Any,Any}}
    listed = lines isa Union{Pair,PropagatorMatrix} ? (lines,) : lines
    return Pair{Any,Any}[
        entry isa PropagatorMatrix ? (entry => entry) : entry for entry in listed
    ]
end

describe_key(key) = string(key)
describe_key(key::Union{FieldFamily,Field}) = string(name(key))

function matches_expression(key, x::DiagramExpr)::Bool
    any(d -> matches_expression(key, d.propagator.insertion), x.resummed) && return true
    key isa Kernel && return any(
        e -> matches(key, Line(e)),
        Iterators.flatten(k.graph.edges for k in keys(x.terms)),
    )
    key isa PropagatorMatrix && return any(s -> s.family in x.families, key.slots)
    key isa Line && return key.a in x.families && key.b in x.families
    return _to_mixed_fam(key) in x.families
end

matches(key::Kernel, l::Line)::Bool = l.role === LineRole.Kernel && l.name === key.name
function matches(key::Line, l::Line)::Bool
    return isequal(key.a, l.a) && isequal(key.b, l.b) && key.pairing === l.pairing
end
function matches(P::PropagatorMatrix, l::Line)::Bool
    return is_field_line(l.role) &&
           any(s -> isequal(s.family, l.a), P.slots) &&
           any(s -> isequal(s.family, l.b), P.slots)
end
function matches(key, l::Line)::Bool
    family = _to_mixed_fam(key)
    l.role === LineRole.Kernel && return false
    return isequal(family, l.a) && isequal(family, l.b)
end

function bind_line(models::LineModels, l::Line, component::PropagatorComponent.T)
    specific = findfirst(e -> e.first isa Line && matches(e.first, l), models.entries)
    index = something(specific, findfirst(e -> matches(e.first, l), models.entries), 0)
    if index != 0 && l.role !== LineRole.Resummed
        return bind_model(models.entries[index].second, models, l, component)
    end
    l.role === LineRole.Disorder && throw(
        ArgumentError(
            "the disorder line $(l.a.name) needs its correlator: lines=($(l.a.name) => n * u^2,) or ($(l.a.name) => k -> D(k),)",
        ),
    )
    l.role === LineRole.Resummed && return bind_dressed_line(models, l, component)
    is_field_line(l.role) ||
        throw(ArgumentError("the line $(l.name) needs a value; pass it in lines"))
    isempty(models.free_action.S0.terms) && throw(
        ArgumentError(
            "the line $(l.a.name) has no value: the action has no quadratic part S₀; pass it in lines",
        ),
    )
    return bind_model(NoDistribution(), models, l, component)
end

function bind_model(
    d::AbstractDistribution, models::LineModels, l::Line, component::PropagatorComponent.T
)
    P = free_propagator(models.free_action.S0, d)
    return bind_model(P, models, l, component)
end
function bind_model(
    P::PropagatorMatrix, models::LineModels, l::Line, component::PropagatorComponent.T
)
    check_dimension(P, models.domain)
    form = get!(() -> quadratic_form_terms(P, models.values), models.form_cache, P)
    return FreeLine(P, form, l, line_component(component), models.values)
end
function bind_model(m::AbstractLineModel, models::LineModels, l::Line, component)
    return ModelLine(m, l, line_component(component), models.params)
end
function bind_model(m::NamedTuple{(:R, :A, :K)}, models::LineModels, l::Line, component)
    return bind_model(TabulatedLine(m), models, l, component)
end
bind_model(x::Number, ::LineModels, ::Line, _) = StaticLine(ComplexF64(x))
function bind_model(f::Function, ::LineModels, l::Line, _)
    is_field_line(l.role) && throw(
        ArgumentError(
            "the line of $(l.a.name) needs its components: (R=f, A=g, K=h) with functions of (ω, k)",
        ),
    )
    return StaticLine(f)
end
function bind_model(m, ::LineModels, l::Line, _)
    return throw(ArgumentError("lines: $(typeof(m)) is no model for the line $(l.a.name)"))
end

#########################
#  Values of the integrand
#########################

"""Frequencies and momenta of the basis: first the external ones, then the loops."""
struct BasisPoint{N}
    frequencies::Vector{ComplexF64}
    momenta::Vector{NTuple{N,Float64}}
end

function combine(c::Vector{Float64}, momenta::Vector{NTuple{N,Float64}}) where {N}
    return ntuple(
        axis -> sum(c[i] * momenta[i][axis] for i in eachindex(c); init=0.0), Val(N)
    )
end
combine(c::Vector{Float64}, frequencies::Vector{ComplexF64})::ComplexF64 =
    sum(c[i] * frequencies[i] for i in eachindex(c); init=zero(ComplexF64))

function vertex_factor(d::IntegrandDiagram, p::BasisPoint)::ComplexF64
    total = zero(ComplexF64)
    for w in d.weights
        x = w.value
        for f in w.factors
            x *= if f.axis == 0
                combine(f.coefficients, p.frequencies)
            else
                sum(f.coefficients[i] * p.momenta[i][f.axis] for i in eachindex(p.momenta))
            end
        end
        total += x
    end
    return total
end

"""The slices of all lines of a diagram; `slice_at(line, k)` gives one of them."""
function line_slices(slice_at, d::IntegrandDiagram, p::BasisPoint)
    return AbstractLineSlice[
        slice_at(e.line, combine(e.momentum, p.momenta)) for e in d.edges
    ]
end

# The common slice is called without dynamic dispatch.
@inline function slice_value(s::AbstractLineSlice, ω::ComplexF64)::ComplexF64
    return s isa RationalSlice ? value(s, ω) : value(s, ω)::ComplexF64
end

function diagram_value(d::IntegrandDiagram, slices, p::BasisPoint)::ComplexF64
    x = vertex_factor(d, p)
    for (e, s) in zip(d.edges, slices)
        iszero(x) && return x
        x *= slice_value(s, combine(e.frequency, p.frequencies))
    end
    return x
end

function (f::Integrand)(loops, at::NamedTuple)::ComplexF64
    external = external_point(f, at)
    total = zero(ComplexF64)
    for d in f.diagrams
        length(loops) == d.n_loops ||
            throw(ArgumentError("the diagram has $(d.n_loops) loops, got $(length(loops))"))
        p = BasisPoint(
            vcat(external.frequencies, ComplexF64[first(l) for l in loops]),
            vcat(external.momenta, [Float64.(Base.tail(l)) for l in loops]),
        )
        total += diagram_value(d, line_slices((i, k) -> slice(f.lines[i], k), d, p), p)
    end
    return total
end

function external_point(f::Integrand, at::NamedTuple)
    Set(keys(at)) == Set(f.external_names) || throw(
        ArgumentError(
            "at names $(collect(keys(at))), the expression has the external momenta $(f.external_names)",
        ),
    )
    points = [at[name] for name in f.external_names]
    return BasisPoint(
        ComplexF64[first(p) for p in points], [Float64.(Base.tail(p)) for p in points]
    )
end

#########################
#  Integration
#########################

"""
    integrate(x, D::Domain; at, lines, params)

The value of a diagram expression with one component, `Σ[Retarded]`, summed over its loops with
the measure ``\\int dω/2π \\, (2π)^{-d} \\sum_k w_k``. `at` gives the external momenta as
`(q=(ω, k),)`, or `(q=ω,)` for modes without momentum.

A line takes its value from S₀, or from `lines`: pairs of a field or [`Propagator`](@ref) and

- [`thermal`](@ref)`(β; μ)`: S₀ with a distribution,
- another [`PropagatorMatrix`](@ref),
- `(R=f, A=g, K=h)` with functions of `(ω, k)`, or interpolants of FastInterpolations.jl,
- a number or a function of `k` for a disorder field,
- your own [`AbstractLineModel`](@ref).

With vectors in `at`, `at=(q=(ωs, ks),)`, the result is the matrix over all external points. A
one-loop diagram with [`Quadrature`](@ref) is then a convolution if the external points and the
nodes of `D` have the same spacing; load FFTW to do it by FFT.

`integrate(P[Propagator(a, bar(a))][Keldysh()], D; params)` is an equal-time value of the free
propagator, and `integrate(values, D)` sums values on the momentum grid.

# Examples

```jldoctest
julia> @qfields a::Boson; @params U κ P;

julia> S = keldysh_action(im * bar(a) * partial(a, :t) - (U // 2) * bar(a)^2 * a^2;
                          jump_ops=[a => κ, bar(a) => P]);

julia> Σ = self_energy(S, 1)[Retarded];

julia> integrate(Σ, Domain(Residues()); at=(q=0.0,), params=(U=0.3, κ=0.6, P=0.2))
0.6 + 0.0im
```
"""
function integrate(
    x::DiagramExpr{MomentumRep},
    D::Domain;
    at::NamedTuple=NamedTuple(),
    lines=(),
    params::NamedTuple=NamedTuple(),
)
    isempty(x) && !is_grid(at) && return zero(ComplexF64)
    return integrate(compile(x, D; lines, params), D; at)
end

is_grid(at::NamedTuple)::Bool =
    any(p -> p isa AbstractVector || first(p) isa AbstractVector, at)

function integrate_at_grid(f::Integrand, D::Domain, at::NamedTuple)
    length(at) == 1 ||
        throw(ArgumentError("a grid of external points needs exactly one momentum in at"))
    name, p = only(keys(at)), only(at)
    if !D.has_momentum
        p isa AbstractVector ||
            throw(ArgumentError("the domain has no momentum; pass at=(q=ωs,)"))
        return vec(integrate_grid(f, D, name, p, [0.0]))
    end
    (p isa Tuple && length(p) == 2 && all(x -> x isa AbstractVector, p)) || throw(
        ArgumentError("a grid of external points is a pair of vectors, at=(q=(ωs, ks),)"),
    )
    return integrate_grid(f, D, name, p...)
end

function integrate(f::Integrand, D::Domain; at::NamedTuple=NamedTuple())
    is_grid(at) && return integrate_at_grid(f, D, at)
    return integrate_loops(f, D, external_point(f, domain_momenta(at, D)))
end

function integrate_loops(
    f::Integrand, D::Domain, external::BasisPoint, slice_at=(i, k) -> slice(f.lines[i], k)
)::ComplexF64
    total = zero(ComplexF64)
    for d in f.diagrams
        total += integrate_momenta(slice_at, d, D, external)
    end
    return total
end

function domain_momenta(at::NamedTuple, D::Domain)
    n = momentum_dimension(D)
    return map(at) do p
        D.has_momentum ||
            p isa Number ||
            throw(
                ArgumentError(
                    "the domain has no momentum; pass the frequency alone, at=(q=ω,)"
                ),
            )
        point = D.has_momentum ? Tuple(p) : (p, 0.0)
        length(point) == max(n, 1) + 1 || throw(
            ArgumentError("a momentum in at needs (ω, k) with $n components of k, got $p"),
        )
        return point
    end
end

function integrate_momenta(
    slice_at, d::IntegrandDiagram, D::Domain, external::BasisPoint{N}
)::ComplexF64 where {N}
    return sum_over_momenta(slice_at, d, D, external, Val(d.n_loops))
end

# The number of loops is a type parameter, as in `sum_over_nodes`.
function sum_over_momenta(
    slice_at, d::IntegrandDiagram, D::Domain, external::BasisPoint{N}, ::Val{L}
)::ComplexF64 where {N,L}
    grid = D.grid
    n_external = length(external.momenta)
    p = BasisPoint(
        vcat(external.frequencies, zeros(ComplexF64, d.n_loops)),
        vcat(external.momenta, fill(ntuple(_ -> 0.0, Val(N)), d.n_loops)),
    )
    total = zero(ComplexF64)
    for index in CartesianIndices(ntuple(_ -> length(grid.points), Val(L)))
        weight = 1.0
        for l in 1:d.n_loops
            p.momenta[n_external + l] = grid.points[index[l]]
            weight *= grid.weights[index[l]] * grid.measure_factor
        end
        iszero(weight) && continue
        total += weight * integrate_frequencies(D.rule, d, line_slices(slice_at, d, p), p)
    end
    return total
end

function integrate_frequencies(
    rule::AbstractFrequencyRule, d::IntegrandDiagram, slices, p::BasisPoint
)::ComplexF64
    isempty(d.frequency_loops) && return diagram_value(d, slices, p)
    return frequency_integral(rule, d, slices, p)
end

function frequency_integral(::NoFrequencyRule, _, _, _)
    return throw(
        ArgumentError(
            "the diagram has a loop frequency; use Domain(grid, Residues()) or Domain(grid, Quadrature(ωs))",
        ),
    )
end

"""Power of the loop frequency with which the integrand falls off."""
function decay_degree(d::IntegrandDiagram, slices, loop::Int)::Int
    degree = maximum(d.weights) do w
        return count(f -> f.axis == 0 && !iszero(f.coefficients[loop]), w.factors)
    end
    for (e, s) in zip(d.edges, slices)
        iszero(e.frequency[loop]) || s isa DeltaSlice || (degree += decay_degree(s))
    end
    return degree
end
decay_degree(::Union{ThermalSlice,BroadenedSlice})::Int = -1

function require_width(s)::Nothing
    any(z -> iszero(imag(z)), Iterators.flatten((poles_below(s), poles_above(s)))) && throw(
        ArgumentError(
            "Quadrature: an undamped line has a real pole; use Residues(), or give the line a width",
        ),
    )
    return nothing
end

function frequency_integral(
    rule::Quadrature, d::IntegrandDiagram, slices, p::BasisPoint
)::ComplexF64
    loops = d.frequency_loops
    for (e, s) in zip(d.edges, slices)
        any(l -> !iszero(e.frequency[l]), loops) || continue
        for l in loops
            p.frequencies[l] = 0
        end
        offset = combine(e.frequency, p.frequencies)
        iszero(imag(offset)) && require_width(s)
    end
    d.time_shift != 0 &&
        decay_degree(d, slices, only(loops)) >= -1 &&
        throw(
            ArgumentError(
                "Quadrature: a time-shifted loop that decays as 1/ω depends on the side the contour closes on; use Residues()",
            ),
        )
    return sum_over_nodes(rule, d, slices, p, Val(length(loops)))
end

# The number of loops is a type parameter, so that the sum does not allocate.
function sum_over_nodes(
    rule::Quadrature, d::IntegrandDiagram, slices, p::BasisPoint, ::Val{L}
)::ComplexF64 where {L}
    loops = d.frequency_loops
    total = zero(ComplexF64)
    for index in CartesianIndices(ntuple(_ -> length(rule.nodes), Val(L)))
        weight = 1.0
        for (i, l) in enumerate(loops)
            p.frequencies[l] = rule.nodes[index[i]]
            weight *= rule.weights[index[i]] / 2π
        end
        total += weight * diagram_value(d, slices, p)
    end
    return total
end

"""A pole of the integrand in the loop frequency, and the edge it comes from."""
struct IntegrandPole
    position::ComplexF64
    is_below::Bool
    edge::Int
    line_position::ComplexF64        # the pole in the frequency of its line
end

function frequency_integral(
    ::Residues, d::IntegrandDiagram, slices, p::BasisPoint
)::ComplexF64
    length(d.frequency_loops) == 1 || throw(
        ArgumentError(
            "Residues() takes one loop frequency, the diagram has $(length(d.frequency_loops)); use Quadrature(ωs)",
        ),
    )
    loop = only(d.frequency_loops)
    p.frequencies[loop] = 0
    offsets = ComplexF64[combine(e.frequency, p.frequencies) for e in d.edges]
    slopes = Float64[e.frequency[loop] for e in d.edges]
    n_poles = sum(s -> length(poles_below(s)) + length(poles_above(s)), slices; init=0)
    poles = sizehint!(IntegrandPole[], n_poles)
    sharp_edges = Int[]
    for (i, s) in enumerate(slices)
        iszero(slopes[i]) && continue
        if s isa DeltaSlice
            push!(sharp_edges, i)
            continue
        end
        is_rational(s) || throw(
            ArgumentError(
                "Residues(): a line is not a rational function of ω; use Quadrature(ωs), or define poles(model, line, k)",
            ),
        )
        for (zs, is_below) in ((poles_below(s), true), (poles_above(s), false)), z in zs
            position = (z - offsets[i]) / slopes[i]
            push!(poles, IntegrandPole(position, is_below == (slopes[i] > 0), i, z))
        end
    end
    if !isempty(sharp_edges)
        length(sharp_edges) == 1 || throw(
            ArgumentError(
                "Residues(): two undamped Keldysh lines share a loop; give the lines a width",
            ),
        )
        return delta_integral(d, slices, p, loop, only(sharp_edges), offsets, slopes, poles)
    end
    degree = decay_degree(d, slices, loop)
    degree <= -1 || throw(ArgumentError("Residues(): the integrand does not decay in ω"))
    below, above = zero(ComplexF64), zero(ComplexF64)
    if all(q -> slices[q.edge] isa RationalSlice, poles) && are_separated(poles)
        for q in poles
            r = simple_residue(q, d, slices, p, loop, slopes)
            q.is_below ? (below += r) : (above += r)
        end
    else
        for cluster in pole_clusters(poles)
            r = cluster_residue(cluster, poles, d, slices, p, loop, slopes)
            first(cluster).is_below ? (below += r) : (above += r)
        end
    end
    # ∫dω/2π f = i ∑_above = -i ∑_below. For a 1/ω tail the two differ, and θ(0) = 1/2 is their mean.
    d.time_shift > 0 && return -im * below
    d.time_shift < 0 && return im * above
    return im * (above - below) / 2
end

function delta_integral(
    d::IntegrandDiagram,
    slices,
    p::BasisPoint,
    loop::Int,
    sharp::Int,
    offsets::Vector{ComplexF64},
    slopes::Vector{Float64},
    poles::Vector{IntegrandPole},
)::ComplexF64
    all(iszero ∘ imag, p.frequencies) &&
        any(q -> iszero(imag(q.position)), poles) &&
        throw(
            ArgumentError(
                "Residues(): two undamped lines share a loop at a real external frequency, so the result is a principal value that a momentum grid cannot resolve. " *
                "Use a complex frequency, at=(q=(ω + im * η, k),), or give the lines a width, thermal(β; μ, width)",
            ),
        )
    s = slices[sharp]::DeltaSlice
    total = zero(ComplexF64)
    for (z, weight) in zip(s.positions, s.weights)
        p.frequencies[loop] = (z - offsets[sharp]) / slopes[sharp]
        x = weight / abs(slopes[sharp]) * vertex_factor(d, p)
        for (i, e) in enumerate(d.edges)
            i == sharp || (x *= slice_value(slices[i], combine(e.frequency, p.frequencies)))
        end
        total += x
    end
    return total / 2π
end

"""
Groups of poles on one side of the contour that are too close to take one by one. A group stays
well separated from the poles on the other side.
"""
function pole_clusters(poles::Vector{IntegrandPole})::Vector{Vector{IntegrandPole}}
    clusters = Vector{IntegrandPole}[]
    for q in poles
        opposite = minimum(
            (abs(q.position - r.position) for r in poles if r.is_below != q.is_below);
            init=Inf,
        )
        iszero(opposite) && throw(
            ArgumentError(
                "Residues(): two undamped lines pinch the contour at ω = $(q.position); give the lines a width",
            ),
        )
        tolerance = min(CLUSTER_TOLERANCE * (1 + abs(q.position)), opposite / 16)
        near = findall(clusters) do c
            return first(c).is_below == q.is_below &&
                   any(r -> abs(r.position - q.position) <= tolerance, c)
        end
        merged = IntegrandPole[q]
        for i in near
            append!(merged, clusters[i])
        end
        deleteat!(clusters, near)
        push!(clusters, merged)
    end
    return clusters
end

const CLUSTER_TOLERANCE = 1e-4

"""Whether no two poles are close, so that all residues are simple."""
function are_separated(poles::Vector{IntegrandPole})::Bool
    for i in eachindex(poles), j in 1:(i - 1)
        distance = abs(poles[i].position - poles[j].position)
        distance > CLUSTER_TOLERANCE * (1 + abs(poles[i].position)) || return false
    end
    return true
end

"""Residue of the integrand at an isolated pole of one rational line."""
function simple_residue(
    q::IntegrandPole,
    d::IntegrandDiagram,
    slices,
    p::BasisPoint,
    loop::Int,
    slopes::Vector{Float64},
)::ComplexF64
    p.frequencies[loop] = q.position
    x = residue(slices[q.edge]::RationalSlice, q.line_position) / slopes[q.edge]
    x *= vertex_factor(d, p)
    for (i, e) in enumerate(d.edges)
        i == q.edge || (x *= slice_value(slices[i], combine(e.frequency, p.frequencies)))
    end
    return x
end

const RESIDUE_NODES = 32

function cluster_residue(
    cluster::Vector{IntegrandPole},
    poles::Vector{IntegrandPole},
    d::IntegrandDiagram,
    slices,
    p::BasisPoint,
    loop::Int,
    slopes::Vector{Float64},
)::ComplexF64
    if length(cluster) == 1 && slices[only(cluster).edge] isa RationalSlice
        return simple_residue(only(cluster), d, slices, p, loop, slopes)
    end
    center = sum(r.position for r in cluster) / length(cluster)
    outside = minimum(
        (abs(r.position - center) for r in poles if !(r in cluster)); init=1.0 + abs(center)
    )
    radius = outside / 3
    total = zero(ComplexF64)
    for j in 1:RESIDUE_NODES
        step = radius * cispi(2j / RESIDUE_NODES)
        p.frequencies[loop] = center + step
        total += step * diagram_value(d, slices, p)
    end
    return total / RESIDUE_NODES
end

function integrate(
    e::PropagatorEntry, D::Domain; params::NamedTuple=NamedTuple()
)::ComplexF64
    e.component isa AllComponents &&
        throw(ArgumentError("pick a component first: P[$(e.line)][Keldysh()]"))
    check_dimension(e.propagator, D)
    values = ParameterValues(params)
    form = quadratic_form_terms(e.propagator, values)
    f = Integrand(
        [FreeLine(e.propagator, form, e.line, e.component, values)],
        [
            IntegrandDiagram(
                [IntegrandWeight(1, KinematicFactor[])],
                [IntegrandEdge(1, [1.0], [1.0])],
                1,
                [1],
                0,
            ),
        ],
        Symbol[],
    )
    N = length(first(D.grid.points))
    external = BasisPoint(ComplexF64[], NTuple{N,Float64}[])
    return integrate_loops(f, D, external)
end

function integrate(values::AbstractVector{<:Number}, D::Domain)
    length(values) == length(D.grid) || throw(
        DimensionMismatch(
            "$(length(values)) values on a grid with $(length(D.grid)) points"
        ),
    )
    return D.grid.measure_factor * sum(w * x for (w, x) in zip(D.grid.weights, values))
end
