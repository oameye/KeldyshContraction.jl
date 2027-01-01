# Numbers from a Collision: rates on a momentum grid and their linear response.

"""
    OnShell(η)

Frequency rule of a [`Collision`](@ref): `2πδ(ΔE)` becomes a Lorentzian of half width `η`.
"""
struct OnShell <: AbstractFrequencyRule
    width::Float64
    function OnShell(width::Real)
        width > 0 || throw(ArgumentError("OnShell needs a positive half width, got $width"))
        return new(width)
    end
end
function frequency_integral(::OnShell, _, _, _)
    return throw(
        ArgumentError(
            "OnShell is a rule for collision integrals; use Residues() or Quadrature(ωs)"
        ),
    )
end

"""
    CollisionRHS

Rate of change of the occupation, returned by `compile(C, D; lines, params)`. Call it as
`rhs(n)`, with `n` a vector on the grid or one per field, `(c=n_c, φ=n_φ)`, or as an ODE function
`rhs(dn, n, p, t)`.
"""
struct CollisionRHS{R}
    rate::R
end
(f::CollisionRHS)(n) = f.rate(n)
(f::CollisionRHS)(dn, n, p, t) = f.rate(dn, n, p, t)

"""The line of a field in S₀ at the energy of its pole, with the residue as weight."""
struct FreeQuasiparticle{L<:FreeLine,N} <: AbstractLineModel
    line::L
    energies::Dict{NTuple{N,Float64},LineEnergy{Float64}}
end
function line_energy(m::FreeQuasiparticle, k)::LineEnergy{Float64}
    momentum = momentum_tuple(k)
    return get!(m.energies, momentum) do
        s = retarded_slice(m.line, momentum)
        branches = [z => residue(s, z) for z in poles_below(s)]
        filter!(b -> real(b.second) > 1e-12, branches)
        length(branches) == 1 || throw(
            ArgumentError(
                "S₀ gives $(m.line.line.a.name) $(length(branches)) branches of positive weight; pass its line",
            ),
        )
        z, weight = only(branches)
        return LineEnergy{Float64}(real(z), 0.0, real(weight))
    end
end

"""
    compile(C::Collision, D::Domain; lines, params)::CollisionRHS

The collision integral on the grid of `D`. `lines` gives the dispersion of each field,
`c => Quasiparticle(ε)`; the other fields take it from S₀. A process that conserves energy needs
`Domain(grid, OnShell(η))` or lines with a width. A static interaction is a line too,
`lines=(V => q -> ...,)`.
"""
function compile(C::Collision, D::Domain; lines=(), params::NamedTuple=NamedTuple())
    is_pinched(C) && throw(
        ArgumentError(
            "the collision integral has a pinched sector; take regular_branch(C)"
        ),
    )
    entries = line_entries(lines)
    families = kernel_families(C.kernel)
    names = Symbol[f.name for f in families]
    interactions = interaction_names(C.kernel)
    for (key, _) in entries
        entry_name(key) in names ||
            entry_name(key) in interactions ||
            throw(
                ArgumentError(
                    "lines: $(describe_key(key)) matches no line; the kernel has $(join([names; interactions], ", "))",
                ),
            )
    end
    all(
        sec -> all(f -> f.axis !== :t, kinematic_components(sec)), kernel_sectors(C.kernel)
    ) || throw(
        ArgumentError("a time derivative in a collision vertex has no on-shell value yet"),
    )

    has_support = any(kernel_sectors(C.kernel)) do sec
        s = frequency_support(sec)
        return !isempty(s.shells) || !isempty(s.principal_values)
    end
    dispersions = map(f -> kinetic_line(C, f, entries, D, params, has_support), families)
    values = [[d(user_momentum(k)) for k in D.grid.points] for d in dispersions]
    η = D.rule isa OnShell ? D.rule.width : 0.0
    has_support &&
        iszero(η) &&
        !has_broad_shells(C.kernel, families, values) &&
        throw(
            ArgumentError(
                "the process conserves energy: use Domain(grid, OnShell(η)), or give the lines a width",
            ),
        )
    all(line -> all(e -> iszero(e.width) && e.weight == 1, line), values) ||
        check_line_weights(C.kernel, values)
    dispersion = NamedTuple{Tuple(names)}(Tuple(dispersions))
    params = with_conjugates(C.kernel, params)
    return CollisionRHS(
        compile_kernel(C.kernel, D.grid, dispersion, params, η, interactions, entries)
    )
end

"""`params` with the conjugate `Φ_bar` of every background `Φ` of the kernel."""
function with_conjugates(K, params::NamedTuple)::NamedTuple
    for sec in kernel_sectors(K), power in parameters(sec).powers, base in keys(params)
        power.name === Symbol(base, :_bar) || continue
        haskey(params, power.name) && continue
        params = merge(params, NamedTuple{(power.name,)}((conj(params[base]),)))
    end
    return params
end

entry_name(key::Symbol)::Symbol = key
entry_name(key::Line)::Symbol = key.a.name
entry_name(key)::Symbol = _to_mixed_fam(key).name
entry_name(key::Kernel)::Symbol = key.name

kernel_sectors(K::CollisionKernel) = collect(keys(K.terms))
kernel_sectors(K::NonlocalCollisionKernel) = [term.sector for term in K.terms]
kernel_polynomials(K::CollisionKernel) = collect(values(K.terms))
kernel_polynomials(K::NonlocalCollisionKernel) = [term.polynomial for term in K.terms]
interaction_names(::CollisionKernel)::Vector{Symbol} = Symbol[]
function interaction_names(K::NonlocalCollisionKernel)::Vector{Symbol}
    return unique(Symbol[factor.name for term in K.terms for factor in term.kernels])
end
kinematic_components(sec) = [f for (monomial, _) in kinematic_factor(sec) for f in monomial]

"""The fields of a kernel, the target first."""
function kernel_families(K)::Vector{FieldFamily{Mixed}}
    families = FieldFamily{Mixed}[_to_mixed_family(target_family(K))]
    add(atom) = (f=_to_mixed_family(atom.family); f in families || push!(families, f))
    for sec in kernel_sectors(K)
        s = frequency_support(sec)
        for form in Iterators.flatten((s.shells, s.principal_values)),
            (atom, _) in form.energy

            add(atom)
        end
    end
    for polynomial in kernel_polynomials(K), (monomial, _) in polynomial, atom in monomial
        add(atom)
    end
    return families
end

function kinetic_line(
    C::Collision, f::FieldFamily, entries, D::Domain, params::NamedTuple, has_support::Bool
)
    index = findfirst(e -> entry_name(e.first) === f.name, entries)
    if index !== nothing
        model = entries[index].second
        model isa AbstractLineModel || throw(
            ArgumentError(
                "a kinetic line is a Quasiparticle(ε), got $(typeof(model)) for $(f.name)",
            ),
        )
        return ModelDispersion(model)
    end
    has_support || return ModelDispersion(Quasiparticle(0.0))
    isempty(C.free_action.S0.terms) && throw(
        ArgumentError(
            "the line of $(f.name) needs its dispersion: lines=($(f.name) => Quasiparticle(ε),)",
        ),
    )
    return ModelDispersion(free_quasiparticle(C.free_action, f, D, params))
end

function free_quasiparticle(S::Action, f::FieldFamily, D::Domain, params::NamedTuple)
    P = free_propagator(S.S0, NoDistribution())
    check_dimension(P, D)
    index = findfirst(slot -> slot.family.name === f.name, P.slots)
    index === nothing &&
        throw(ArgumentError("S₀ has no line for $(f.name); pass it in lines"))
    family = _to_mixed_fam(P.slots[index].family)
    values = ParameterValues(params)
    line = FreeLine(P, quadratic_form_terms(P, values), G(family), Retarded(), values)
    N = length(first(D.grid.points))
    return FreeQuasiparticle(line, Dict{NTuple{N,Float64},LineEnergy{Float64}}())
end

"""Whether every energy shell holds a line with a width at all momenta."""
function has_broad_shells(K, families, values)::Bool
    broad = [f for (f, line) in zip(families, values) if all(e -> e.width > 0, line)]
    return all(kernel_sectors(K)) do sector
        s = frequency_support(sector)
        return all(Iterators.flatten((s.shells, s.principal_values))) do form
            return any(((atom, _),) -> _to_mixed_family(atom.family) in broad, form.energy)
        end
    end
end

# A weight or a width belongs to a line. In the golden rule all lines of a process are in its one
# energy shell. Beyond it a line can appear twice, and the reduced kernel no longer shows that.
function check_line_weights(K, values)::Nothing
    has_weight = any(line -> any(e -> e.weight != 1, line), values)
    for (sec, polynomial) in zip(kernel_sectors(K), kernel_polynomials(K))
        s = frequency_support(sec)
        mode(atom) = (_to_mixed_family(atom.family), atom.momentum)
        occupied = Set(mode(atom) for (monomial, _) in polynomial for atom in monomial)
        if isempty(s.shells) && isempty(s.principal_values)
            has_weight || continue
        elseif length(s.shells) == 1 && isempty(s.principal_values) && order(K) <= 2
            on_shell = Set(mode(atom) for (atom, _) in only(s.shells).energy)
            issubset(occupied, on_shell) && continue
        end
        throw(
            ArgumentError(
                "line weights and widths are defined for golden-rule processes, with one energy shell that contains every line; this kernel has other terms",
            ),
        )
    end
    return nothing
end

function compile_kernel(K::CollisionKernel, grid, dispersion, params, η, _, _)
    return compile_kernel(K; grid, dispersion, params, width=η)
end
function compile_kernel(
    K::NonlocalCollisionKernel, grid, dispersion, params, η, interactions, entries
)
    functions = map(interactions) do name
        index = findfirst(e -> entry_name(e.first) === name, entries)
        index === nothing && throw(
            ArgumentError(
                "the interaction $name needs its value: lines=($name => q -> ...,)"
            ),
        )
        return entries[index].second
    end
    V = NamedTuple{Tuple(interactions)}(Tuple(functions))
    return compile_kernel(K; grid, dispersion=only(dispersion), V, params, width=η)
end

#########################
#  Linear response
#########################

background_vector(n::Number, grid::MomentumGrid) = fill(ComplexF64(n), length(grid))
function background_vector(f, grid::MomentumGrid)
    return ComplexF64[f(user_momentum(k)) for k in grid.points]
end
function background_vector(n::AbstractVector, grid::MomentumGrid)
    length(n) == length(grid) ||
        throw(DimensionMismatch("the background needs one value per grid point"))
    return ComplexF64.(n)
end

"""`δC/δn[φ]` on the grid. The rate is a polynomial in n, so a complex step is exact."""
struct CollisionResponse{F<:CollisionRHS,B<:NamedTuple}
    rate::F
    background::B
    target::Symbol
end
const COMPLEX_STEP = 1e-30

function CollisionResponse(L::LinearizedCollision, D::Domain; lines, params)
    names = Symbol[f.name for f in kernel_families(L.collision.kernel)]
    n = L.background
    n isa NamedTuple ||
        length(names) == 1 ||
        throw(
            ArgumentError(
                "the kernel has the fields $(join(names, ", ")); key the background by field",
            ),
        )
    occupations = map(names) do name
        return background_vector(n isa NamedTuple ? n[name] : n, D.grid)
    end
    any(x -> x isa Complex, values(params)) &&
        throw(ArgumentError("the linear response needs real params"))
    return CollisionResponse(
        compile(L.collision, D; lines, params),
        NamedTuple{Tuple(names)}(Tuple(occupations)),
        first(names),
    )
end
function (r::CollisionResponse)(φ::AbstractVector)::Vector{Float64}
    n = r.background[r.target] .+ (im * COMPLEX_STEP) .* φ
    shifted = merge(r.background, NamedTuple{(r.target,)}((n,)))
    return imag.(r.rate(shifted)) ./ COMPLEX_STEP
end

"""
    matrix(L::LinearizedCollision, D::Domain; lines, params)

The Jacobian `∂C(k)/∂n(k')` on the grid of `D`, with the other fields held at their background.
"""
function matrix(
    L::LinearizedCollision, D::Domain; lines=(), params::NamedTuple=NamedTuple()
)::Matrix{Float64}
    response = CollisionResponse(L, D; lines, params)
    N = length(D.grid)
    return reduce(hcat, [response([Float64(i == j) for i in 1:N]) for j in 1:N])
end

mode_values(::NumberMoment, _, D::Domain) = ones(length(D.grid))
function mode_values(::EnergyMoment, dispersion, D::Domain)
    return [dispersion(user_momentum(k)).energy for k in D.grid.points]
end
mode_values(f, _, D::Domain) = [Float64(f(user_momentum(k))) for k in D.grid.points]
mode_values(p::Pair, dispersion, D::Domain) = mode_values(p.second, dispersion, D)

"""
    matrix(P::ProjectedCollision, D::Domain; lines, params)

The projected response as numbers, with every shell, coupling and measure included.
"""
function matrix(
    P::ProjectedCollision, D::Domain; lines=(), params::NamedTuple=NamedTuple()
)::Matrix{Float64}
    C = P.linearized.collision
    response = CollisionResponse(P.linearized, D; lines, params)
    needs_energy = any(m -> m isa EnergyMoment, P.modes)
    target = _to_mixed_family(target_family(C))
    dispersion = kinetic_line(C, target, line_entries(lines), D, params, needs_energy)
    modes = [mode_values(m, dispersion, D) for m in P.modes]
    measure = D.grid.weights .* D.grid.measure_factor
    responses = map(response, modes)
    return [sum(measure .* a .* b) for a in modes, b in responses]
end

"""
    matrix(P::ProjectedCollision)

The exact response of a uniform occupation to [`NumberMoment`](@ref), per unit `∫ₖ`. Processes
that conserve the number drop out. Other modes need `matrix(P, D; lines, params)`.
"""
function matrix(P::ProjectedCollision)::Matrix{Coeff}
    K = P.linearized.collision.kernel
    is_pinched(P.linearized.collision) && throw(
        ArgumentError(
            "the collision integral has a pinched sector; take regular_branch(C)"
        ),
    )
    all(m -> m isa NumberMoment, P.modes) && K isa CollisionKernel || throw(
        ArgumentError(
            "the symbolic matrix takes NumberMoment(); use matrix(P, D; lines, params)"
        ),
    )
    total = zero(Coeff)
    remaining = empty(K.terms)
    target = _to_mixed_family(target_family(K))
    for (sec, polynomial) in K.terms
        s = frequency_support(sec)
        if isempty(s.shells) &&
            isempty(s.principal_values) &&
            _is_trivial_kinematic(kinematic_factor(sec))
            total +=
                parameter_product(parameters(sec)) *
                uniform_derivative(polynomial, P.linearized.background, target)
        else
            remaining[sec] = polynomial
        end
    end
    rest = typeof(K)(remaining, K.order, K.target, K.parameter, K.context)
    isempty(rest) ||
        iszero(project(rest, NumberMoment())) ||
        throw(
            ArgumentError(
                "a process depends on momentum or energy and changes the number; use matrix(P, D; lines, params)",
            ),
        )
    return fill(total, length(P.modes), length(P.modes))
end

function parameter_product(m::ParameterMonomial)::Coeff
    return prod(
        p -> Coeff(Symbolics.variable(p.name))^Int(p.exponent), m.powers; init=one(Coeff)
    )
end

exact_occupation(n::Coeff)::Coeff = n
exact_occupation(n::Union{Integer,Rational})::Coeff = Coeff(n)
exact_occupation(n::AbstractFloat)::Coeff = Coeff(rationalize(n))
function exact_occupation(n)
    return throw(
        ArgumentError("the symbolic matrix needs a uniform background, got $(typeof(n))")
    )
end

"""∂/∂n of an occupation polynomial at equal occupation of all momenta."""
function uniform_derivative(
    polynomial::OccupationPolynomial, background, target::FieldFamily{Mixed}
)::Coeff
    occupation(f) =
        exact_occupation(background isa NamedTuple ? background[f.name] : background)
    total = zero(Coeff)
    for (monomial, c) in polynomial
        families = [_to_mixed_family(atom.family) for atom in monomial]
        for i in eachindex(families)
            families[i] == target || continue
            others = (occupation(families[j]) for j in eachindex(families) if j != i)
            total += Coeff(c) * prod(others; init=one(Coeff))
        end
    end
    return total
end

#########################
#  Quasiparticle lines in diagrams
#########################

function line_value(m::Quasiparticle, ::Line, ::Retarded, ω, k, _)
    return value_at(m.weight, k) / (ω - value_at(m.energy, k) + im * value_at(m.width, k))
end
function line_value(m::Quasiparticle, ::Line, ::Advanced, ω, k, _)
    return value_at(m.weight, k) / (ω - value_at(m.energy, k) - im * value_at(m.width, k))
end
function line_value(::Quasiparticle, l::Line, ::Keldysh, _, _, _)
    return throw(
        ArgumentError(
            "a Quasiparticle has no occupation, so Gᴷ of $(l.a.name) is not defined; use thermal(β; μ) or (R=f, A=g, K=h)",
        ),
    )
end
poles(m::Quasiparticle, ::Line, k) = [value_at(m.energy, k) - im * value_at(m.width, k)]

"""
    retarded_from_spectral(A, ω)

`Gᴿ(ω) = ∫dω'/2π A(ω') / (ω - ω' + i0)` for a real spectral function `A`, by Gauss-Legendre
nodes. Use it in [`line_value`](@ref) of a bath.
"""
function retarded_from_spectral(A, ω::Real)::ComplexF64
    principal = 0.0
    for (s, w) in zip(HALF_LINE_NODES...)
        principal -= w * (A(ω + s) - A(ω - s)) / s
    end
    return (principal - im * π * A(ω)) / 2π
end

"""Gauss-Legendre nodes and weights on (0, 1), mapped to (0, ∞) by s = t / (1 - t)."""
function half_line_nodes(n::Int)
    β = [i / sqrt(4i^2 - 1) for i in 1:(n - 1)]
    E = LinearAlgebra.eigen(LinearAlgebra.SymTridiagonal(zeros(n), β))
    t = (E.values .+ 1) ./ 2
    return t ./ (1 .- t), E.vectors[1, :] .^ 2 ./ (1 .- t) .^ 2
end
const HALF_LINE_NODES = half_line_nodes(400)
