# Lines with a self-energy: G = (G₀⁻¹ - Σ)⁻¹, where Σ is integrated on its own domain.

"""Values of an insertion by (ω, k). A grid asks for the same point many times."""
const InsertionValues{N} = Dict{Tuple{ComplexF64,NTuple{N,Float64}},ComplexF64}

"""One component of the insertion of a dressed line, with the values and slices found so far."""
struct EvaluatedInsertion{F<:CompiledIntegrand,D<:Domain,N}
    integrand::F
    domain::D
    values::InsertionValues{N}
    slices::Dict{Tuple{Int,NTuple{N,Float64}},AbstractLineSlice}
end

function EvaluatedInsertion(f::CompiledIntegrand, D::Domain)
    N = length(first(D.grid.points))
    slices = Dict{Tuple{Int,NTuple{N,Float64}},AbstractLineSlice}()
    return EvaluatedInsertion(f, D, InsertionValues{N}(), slices)
end

function (Σ::EvaluatedInsertion{F,D,N})(ω::ComplexF64, k::NTuple{N,Float64}) where {F,D,N}
    return get!(Σ.values, (ω, k)) do
        n_external = length(Σ.integrand.external_names)
        n_external == 0 && return zero(ComplexF64)
        external = BasisPoint(ComplexF64[ω], [k])
        return integrate_loops(
            Σ.integrand,
            Σ.domain,
            external,
            function (i, p)
                return get!(() -> slice(Σ.integrand.lines[i], p), Σ.slices, (i, p))
            end,
        )
    end
end

"""A resummed line with its bare line and insertion bound to numbers."""
struct DressedLine{BR,BA,BK,FR,FA,FK}
    name::Symbol
    bare_retarded::BR
    bare_advanced::BA
    bare_keldysh::BK
    retarded::FR
    advanced::FA
    keldysh::FK
    subtract_bare::Bool
end

struct DressedLineComponent{L<:DressedLine,C<:AbstractComponent}
    line::L
    component::C
end

struct DressedSlice{L<:DressedLine,C<:AbstractComponent,N,R,A,K} <: AbstractLineSlice
    line::L
    component::C
    momentum::NTuple{N,Float64}
    bare_retarded::R
    bare_advanced::A
    bare_keldysh::K
end

decay_degree(::DressedSlice)::Int = -1

function DressedLine(W::ResummedPropagator, entries::Vector{Pair{Any,Any}}, params)
    D = W.domain
    D isa NoDomain && throw(
        ArgumentError(
            "the loops of the resummed line $(W.bare_family.name) have no domain; use dyson_resum($(W.bare_family.name), Σ, Domain(grid, Residues()))",
        ),
    )
    Σ = W.insertion
    values = ParameterValues(params)
    models = LineModels(
        entries,
        Σ.free_action,
        Σ.resummed,
        IdDict{Any,Any}(),
        IdDict{Any,Vector{QuadraticFormTerm}}(),
        values,
        params,
        D,
    )
    bare = Line(W.bare_family, W.bare_family, W.bare.pairing, W.bare.role, W.bare.name)
    insertion(c) = EvaluatedInsertion(compile(Σ[c], D, entries, params), D)
    return DressedLine(
        W.bare_family.name,
        bind_line(models, bare, PropagatorComponent.Retarded),
        bind_line(models, bare, PropagatorComponent.Advanced),
        bind_line(models, bare, PropagatorComponent.Keldysh),
        insertion(Retarded()),
        insertion(Advanced()),
        insertion(Keldysh()),
        W.subtract_bare,
    )
end

function bind_dressed_line(models::LineModels, l::Line, component::PropagatorComponent.T)
    definitions = filter(models.resummed) do d
        return d.propagator.name === l.name && isequal(d.propagator.bare_family, l.a)
    end
    length(definitions) == 1 || throw(
        ArgumentError(
            "$(length(definitions)) resummed lines are called $(l.name)[$(l.a.name)]; give each its own name in dyson_resum",
        ),
    )
    W = only(definitions).propagator
    line = get!(
        () -> DressedLine(W, models.entries, models.params), models.dressed_cache, W
    )
    return DressedLineComponent(line, line_component(component))
end

function slice(l::DressedLineComponent, k)
    line = l.line
    return DressedSlice(
        line,
        l.component,
        k,
        slice(line.bare_retarded, k),
        slice(line.bare_advanced, k),
        bare_keldysh_slice(line.bare_keldysh, k),
    )
end

# G₀ᴷ enters as G₀ᴿ⁻¹ G₀ᴷ G₀ᴬ⁻¹, which vanishes for the δ function of an undamped line.
bare_keldysh_slice(l, k) = slice(l, k)
function bare_keldysh_slice(l::FreeLine, k)
    is_sharp = l.width isa Float64 && iszero(l.width)
    return !l.has_noise && !l.is_damped && is_sharp ? ZERO_SLICE : slice(l, k)
end

function value(s::DressedSlice{<:DressedLine,Retarded}, ω::Number)::ComplexF64
    G = value(s.bare_retarded, ω)
    dressed = G / (1 - G * s.line.retarded(ComplexF64(ω), s.momentum))
    return s.line.subtract_bare ? dressed - G : dressed
end
function value(s::DressedSlice{<:DressedLine,Advanced}, ω::Number)::ComplexF64
    G = value(s.bare_advanced, ω)
    dressed = G / (1 - G * s.line.advanced(ComplexF64(ω), s.momentum))
    return s.line.subtract_bare ? dressed - G : dressed
end
function value(s::DressedSlice{<:DressedLine,Keldysh}, ω::Number)::ComplexF64
    z = ComplexF64(ω)
    G_R, G_A, G_K = value(s.bare_retarded, z),
    value(s.bare_advanced, z),
    value(s.bare_keldysh, z)
    numerator = G_K + G_R * s.line.keldysh(z, s.momentum) * G_A
    denominator =
        (1 - G_R * s.line.retarded(z, s.momentum)) *
        (1 - G_A * s.line.advanced(z, s.momentum))
    dressed = numerator / denominator
    return s.line.subtract_bare ? dressed - G_K : dressed
end

"""
    poles(W::ResummedPropagator; near, k, lines, params)

The pole of a dressed line found from the start value `near`: a zero of `1/G₀ᴿ - Σᴿ`, with Σ
integrated on the domain of `W`. Below the real axis Σᴿ is its analytic continuation.
"""
function poles(
    W::ResummedPropagator; near::Number, k=0.0, lines=(), params::NamedTuple=NamedTuple()
)::ComplexF64
    line = DressedLine(W, line_entries(lines), params)
    momentum = momentum_tuple(k)
    bare = slice(line.bare_retarded, momentum)
    inverse(ω) = 1 / value(bare, ω) - line.retarded(ω, momentum)
    # Start off the real axis, where undamped lines have a value.
    scale = 1e-4 * (1 + abs(near))
    z0, z1 = near - im * scale, near + 10scale - 2im * scale
    h0, h1 = inverse(z0), inverse(z1)
    for _ in 1:100
        iszero(h1) && return z1
        step = -h1 * (z1 - z0) / (h1 - h0)
        # A step that does not reduce the residual leaves the neighbourhood of the pole: halve it.
        z2, h2 = z1 + step, inverse(z1 + step)
        while abs(h2) > abs(h1) && abs(step) > 1e-12 * (1 + abs(z1))
            step /= 2
            z2, h2 = z1 + step, inverse(z1 + step)
        end
        z0, h0, z1, h1 = z1, h1, z2, h2
        abs(z1 - z0) < 1e-12 * (1 + abs(z1)) && return z1
    end
    return throw(ArgumentError("no pole found near $near"))
end

function line_value(
    W::ResummedPropagator, l::Line, c::AbstractComponent, ω::Number, k, params::NamedTuple
)
    line = DressedLine(W, Pair{Any,Any}[], params)
    return value(slice(DressedLineComponent(line, c), momentum_tuple(k)), ω)
end
