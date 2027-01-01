# A line of S₀ on a two-time grid, as input of langreth_convolution.

"""
    compile(line::PropagatorEntry, grid::ContourGrid; k=(), params)::ContourBlock

The line `P[Propagator(a, b)]` of a [`free_propagator`](@ref) as its two-time block: Gᴿ, Gᴬ, G^<,
G^>, and with a thermal initial state on [`KonstantinovPerelContour`](@ref) also the components
with an imaginary time. The β of the contour must be the one of `thermal(β; μ)`.
"""
function compile(
    entry::PropagatorEntry{<:AbstractDistribution,AllComponents},
    grid::ContourGrid;
    k=(),
    params::NamedTuple=NamedTuple(),
)
    P = entry.propagator
    values = ParameterValues(params)
    form = quadratic_form_terms(P, values)
    momentum = momentum_tuple(k)
    length(momentum) >= momentum_axes(P) || throw(
        ArgumentError("S₀ has derivatives along $(momentum_axes(P)) axes; pass k=...")
    )
    component(c) = FreeLine(P, form, entry.line, c, values)
    line = component(Keldysh())
    line.width isa Float64 && iszero(line.width) ||
        throw(ArgumentError("a line of S₀ on a ContourGrid takes no width"))
    retarded, advanced = retarded_slice(line, momentum), advanced_slice(line, momentum)
    line.is_dynamic && decay_degree(retarded) <= -1 || throw(
        ArgumentError("the line $(entry.line) has no two-time block: it is instantaneous"),
    )
    f = TwoTimeLine(
        exponentials_below(retarded),
        exponentials_above(advanced),
        keldysh_exponentials(slice(line, momentum))...,
        inv(real(ExactScalars.evaluate(ComplexF64, keldysh_scale(P, entry.line.a)))),
    )
    return two_time_block(grid, grid.contour, f, line, retarded)
end

function keldysh_scale(P::PropagatorMatrix, f::FieldFamily)
    return _family_basis_norm(P.contour, f).gk_scale
end

"""`∑ amplitude e^{-i z t}`"""
struct Exponentials
    frequencies::Vector{ComplexF64}
    amplitudes::Vector{ComplexF64}
end
function (f::Exponentials)(t::Real)::ComplexF64
    total = zero(ComplexF64)
    for (z, a) in zip(f.frequencies, f.amplitudes)
        total += a * cis(-z * t)
    end
    return total
end

# ∫dω/2π e^{-iωt}, closed below for t > 0 and above for t < 0.
function exponentials_below(s::RationalSlice)
    return Exponentials(s.below, [-im * residue(s, z) for z in s.below])
end
function exponentials_above(s::RationalSlice)
    return Exponentials(s.above, [im * residue(s, z) for z in s.above])
end
keldysh_exponentials(s::RationalSlice) = exponentials_below(s), exponentials_above(s)
function keldysh_exponentials(s::DeltaSlice)
    f = Exponentials(s.positions, s.weights ./ 2π)
    return f, f
end
function keldysh_exponentials(::AbstractLineSlice)
    return throw(
        ArgumentError(
            "a damped line on a ContourGrid needs its noise in S₀, not a distribution"
        ),
    )
end

"""Gᴿ and Gᴬ without their θ, and Gᴷ at positive and negative times, as functions of t - t'."""
struct TwoTimeLine
    retarded::Exponentials
    advanced::Exponentials
    keldysh_after::Exponentials
    keldysh_before::Exponentials
    keldysh_factor::Float64        # turns Gᴷ of the basis into G^> + G^<
end
function lesser_and_greater(f::TwoTimeLine, t::Real)
    K = f.keldysh_factor * (t >= 0 ? f.keldysh_after(t) : f.keldysh_before(t))
    spectral = t >= 0 ? f.retarded(t) : -f.advanced(t)
    return (K - spectral) / 2, (K + spectral) / 2
end

field_statistics_type(l::FreeLine) = is_fermionic(l.line.a) ? Fermion : Boson

function real_time_components(grid::ContourGrid, f::TwoTimeLine)
    times = [t1 - t2 for t1 in grid.times, t2 in grid.times]
    θ(t) =
        if t > 0
            1.0
        elseif t == 0
            0.5
        else
            0.0
        end
    pairs = lesser_and_greater.(Ref(f), times)
    return (
        retarded=[iszero(θ(t)) ? zero(ComplexF64) : θ(t) * f.retarded(t) for t in times],
        advanced=[iszero(θ(-t)) ? zero(ComplexF64) : θ(-t) * f.advanced(t) for t in times],
        lesser=first.(pairs),
        greater=last.(pairs),
    )
end

function two_time_block(grid::ContourGrid, c::KeldyshContour, f::TwoTimeLine, line, _)
    return ContourBlock(c, field_statistics_type(line); real_time_components(grid, f)...)
end

# The initial state is thermal under S₀, so the line continues to t = -iτ with the energy ω - μ.
function two_time_block(
    grid::ContourGrid, c::KonstantinovPerelContour, f::TwoTimeLine, line, retarded
)
    F = line.distribution
    (line.has_distribution && !line.is_damped) || throw(
        ArgumentError(
            "the imaginary-time branch starts from thermal equilibrium of an undamped S₀; use free_propagator(S; distribution=thermal(β; μ))",
        ),
    )
    F.β ≈ c.β ||
        throw(ArgumentError("thermal(β) has β = $(F.β) and the contour has β = $(c.β)"))
    poles = real.(retarded.below)
    residues = [residue(retarded, z) for z in retarded.below]
    filled = [r * (F(z) / F.scale - 1) / 2 for (z, r) in zip(poles, residues)]
    empty = filled .+ residues
    matsubara = map(Iterators.product(grid.taus, grid.taus)) do (τ1, τ2)
        weights = τ1 >= τ2 ? empty : filled
        return -sum(weights .* exp.(-(poles .- F.μ) .* (τ1 - τ2)))
    end
    t0 = first(grid.times)
    return ContourBlock(
        c,
        field_statistics_type(line);
        real_time_components(grid, f)...,
        matsubara,
        right_mixing=[
            -im * sum(@. filled * cis(-poles * (t - t0)) * exp((poles - F.μ) * τ)) for
            t in grid.times, τ in grid.taus
        ],
        left_mixing=[
            -im * sum(@. empty * cis(poles * (t - t0)) * exp(-(poles - F.μ) * τ)) for
            τ in grid.taus, t in grid.times
        ],
    )
end
