# One-loop diagrams for a whole grid of external points. On equally spaced nodes the loop sum
# ∑ₗ g(l) f(q ± l) is a convolution, and every line is evaluated only once per lattice point.

"""Equally spaced nodes `first + i * step` for i in 0:(count - 1)."""
struct UniformNodes
    first::Float64
    step::Float64
    count::Int
end

Base.getindex(x::UniformNodes, i::Int)::Float64 = x.first + (i - 1) * x.step

function is_uniform(xs::AbstractVector{<:Real})::Bool
    length(xs) == 1 && return true
    step = xs[2] - xs[1]
    iszero(step) && return false
    return all(
        i -> isapprox(xs[i], xs[1] + (i - 1) * step; atol=1e-9 * abs(step)), eachindex(xs)
    )
end
function UniformNodes(xs::AbstractVector{<:Real})
    step = length(xs) == 1 ? 0.0 : (xs[end] - xs[1]) / (length(xs) - 1)
    return UniformNodes(xs[1], step, length(xs))
end

# One node fits any step.
function has_common_step(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})::Bool
    (is_uniform(a) && is_uniform(b)) || return false
    (length(a) == 1 || length(b) == 1) && return true
    return isapprox(UniformNodes(a).step, UniformNodes(b).step; rtol=1e-9)
end

"""The nodes `external ± loop`, in the order in which `valid_convolution` reads them."""
function lattice(external::UniformNodes, loop::UniformNodes, sign::Int)::UniformNodes
    step = external.count == 1 ? loop.step : external.step
    start = external.first + (sign == 1 ? loop.first : -loop[loop.count])
    # A step of the loop variable moves the lattice point by the same amount in both cases.
    return UniformNodes(start, step, external.count + loop.count - 1)
end

"""
    valid_convolution(g, f)

`R[i] = ∑ⱼ g[j] f[i + n - j]` with `n = size(g)`, over the `i` for which every index exists. With
FFTW loaded the sum is done by FFT.
"""
function valid_convolution(
    g::AbstractMatrix{ComplexF64}, f::AbstractMatrix{ComplexF64}
)::Matrix{ComplexF64}
    n1, n2 = size(g)
    result = zeros(ComplexF64, size(f, 1) - n1 + 1, size(f, 2) - n2 + 1)
    for i2 in axes(result, 2), j2 in 1:n2, i1 in axes(result, 1)
        total = zero(ComplexF64)
        @inbounds @simd for j1 in 1:n1
            total += g[j1, j2] * f[i1 + n1 - j1, i2 + n2 - j2]
        end
        result[i1, i2] += total
    end
    return result
end

"""Whether the frequency and the momentum of a line are the same combination `±q ± l`."""
function is_lattice_edge(e::IntegrandEdge)::Bool
    return e.momentum == e.frequency &&
           length(e.frequency) == 2 &&
           all(c -> c in (-1, 0, 1), e.frequency)
end

"""Sign of the loop relative to the external momentum, 0 for a line without one of the two."""
relative_sign(e::IntegrandEdge)::Int = Int(e.frequency[1] * e.frequency[2])

function is_convolution(d::IntegrandDiagram)::Bool
    d.n_loops == 1 && length(d.frequency_loops) == 1 && d.time_shift == 0 || return false
    all(w -> isempty(w.factors), d.weights) || return false
    all(is_lattice_edge, d.edges) || return false
    signs = unique(filter(!iszero, map(relative_sign, d.edges)))
    return length(signs) == 1
end

"""Product of the given lines on a lattice of (ω, k), where a line sits at `sign * (ω, k)`."""
function lattice_values(
    f::CompiledIntegrand, edges, slot::Int, ωs::UniformNodes, ks::UniformNodes
)::Matrix{ComplexF64}
    values = ones(ComplexF64, ωs.count, ks.count)
    for e in edges
        orientation = e.frequency[slot]
        for j in 1:(ks.count)
            s = slice(f.lines[e.line], (orientation * ks[j],))
            require_width(s)
            multiply_slice!(view(values, :, j), s, orientation, ωs)
        end
    end
    return values
end

function multiply_slice!(column, s, orientation::Float64, ωs::UniformNodes)::Nothing
    for i in eachindex(column)
        column[i] *= slice_value(s, ComplexF64(orientation * ωs[i]))
    end
    return nothing
end

function convolve(
    f::CompiledIntegrand,
    d::IntegrandDiagram,
    D::Domain{<:MomentumGrid,Quadrature},
    ωs::UniformNodes,
    ks::UniformNodes,
)::Matrix{ComplexF64}
    grid = D.grid
    loop_ωs, loop_ks = UniformNodes(D.rule.nodes), UniformNodes(first.(grid.points))
    sign = only(unique(filter(!iszero, map(relative_sign, d.edges))))
    loop_edges = filter(e -> iszero(e.frequency[1]), d.edges)
    external_edges = filter(e -> iszero(e.frequency[2]), d.edges)
    joint_edges = filter(e -> !iszero(relative_sign(e)), d.edges)

    g = lattice_values(f, loop_edges, 2, loop_ωs, loop_ks)
    g .*= (D.rule.weights ./ 2π) .* transpose(grid.weights .* grid.measure_factor)
    sign == 1 && reverse!(g)
    joint = lattice_values(
        f, joint_edges, 1, lattice(ωs, loop_ωs, sign), lattice(ks, loop_ks, sign)
    )
    outer = lattice_values(f, external_edges, 1, ωs, ks)
    return sum(w -> w.value, d.weights) .* outer .* valid_convolution(g, joint)
end

can_convolve(::Domain, ωs, ks)::Bool = false
function can_convolve(
    D::Domain{<:MomentumGrid{1},Quadrature}, ωs::AbstractVector, ks::AbstractVector
)::Bool
    return has_common_step(ωs, D.rule.nodes) && has_common_step(ks, first.(D.grid.points))
end

function integrate_grid(
    f::CompiledIntegrand, D::Domain, name::Symbol, ωs::AbstractVector, ks::AbstractVector
)::Matrix{ComplexF64}
    total = zeros(ComplexF64, length(ωs), length(ks))
    use_lattice = can_convolve(D, ωs, ks)
    for d in f.diagrams
        if use_lattice && is_convolution(d)
            total .+= convolve(f, d, D, UniformNodes(ωs), UniformNodes(ks))
            continue
        end
        for (j, k) in enumerate(ks), (i, ω) in enumerate(ωs)
            at = NamedTuple{(name,)}((D.has_momentum ? (ω, k...) : ω,))
            external = external_point(f, domain_momenta(at, D))
            total[i, j] += integrate_momenta((l, p) -> slice(f.lines[l], p), d, D, external)
        end
    end
    return total
end
