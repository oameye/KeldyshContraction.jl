# The collision integral of one field, and the line energies that turn its δ functions into numbers.

"""
    Quasiparticle(ε; weight=1, width=0)

Line of a quasiparticle, `Gᴿ = weight / (ω - ε(k) + i width)`. `ε`, `weight` and the half width
`width` are numbers or functions of `k`. In a [`Collision`](@ref) the half widths of all lines of
a process add to the width of its energy conservation.
"""
struct Quasiparticle{E,Z,W} <: AbstractLineModel
    energy::E
    weight::Z
    width::W
end
Quasiparticle(energy; weight=1, width=0) = Quasiparticle(energy, weight, width)

value_at(x::Number, _) = x
value_at(f, k) = f(k)

"""
    spectral_branches(model, k)

The quasiparticle branches of a line model at momentum `k`, as tuples `(energy, sign, weight)`.
Define it to use your own model as a line of a [`Collision`](@ref).
"""
function spectral_branches(m::Quasiparticle, k)
    return ((value_at(m.energy, k), 1, value_at(m.weight, k)),)
end
function spectral_branches(m::AbstractLineModel, _)
    return throw(ArgumentError("$(typeof(m)) has no method of spectral_branches"))
end

"""Energy, half width and weight of a line, or their total over the lines of a process."""
struct LineEnergy{T<:Real}
    energy::T
    width::T
    weight::T
end
Base.zero(::Type{LineEnergy{T}}) where {T} = LineEnergy{T}(zero(T), zero(T), one(T))
function Base.:+(a::LineEnergy{T}, b::LineEnergy{T}) where {T}
    return LineEnergy{T}(a.energy + b.energy, a.width + b.width, a.weight * b.weight)
end
function Base.:*(n::Int, a::LineEnergy{T}) where {T}
    return LineEnergy{T}(n * a.energy, abs(n) * a.width, a.weight^abs(n))
end

function line_energy(m::Quasiparticle, k)::LineEnergy{Float64}
    return LineEnergy{Float64}(
        value_at(m.energy, k), value_at(m.width, k), value_at(m.weight, k)
    )
end
function line_energy(m::AbstractLineModel, k)::LineEnergy{Float64}
    branches = filter(b -> b[2] > 0, collect(spectral_branches(m, k)))
    length(branches) == 1 || throw(
        ArgumentError(
            "a kinetic line needs one branch of positive energy, got $(length(branches))",
        ),
    )
    ε, _, weight = only(branches)
    return LineEnergy{Float64}(ε, 0.0, weight)
end

"""The dispersion `k -> line_energy(model, k)` of a line model."""
struct ModelDispersion{M<:AbstractLineModel}
    model::M
end
(d::ModelDispersion)(k) = line_energy(d.model, k)

@inline convert_energy(::Type{T}, ε::Real) where {T<:Real} = convert(T, ε)
@inline function convert_energy(::Type{T}, e::LineEnergy) where {T<:Real}
    return LineEnergy{T}(e.energy, e.width, e.weight)
end

"""`2πδ(ΔE)` as a Lorentzian of half width `η`, plus the widths of the lines."""
@inline shell_factor(ΔE::Real, η::Real) = 2η / (ΔE * ΔE + η * η)
@inline function shell_factor(ΔE::LineEnergy, η::Real)
    Γ = η + ΔE.width
    return ΔE.weight * 2Γ / (ΔE.energy * ΔE.energy + Γ * Γ)
end
@inline principal_value_factor(ΔE::Real, η::Real) = ΔE / (ΔE * ΔE + η * η)
@inline principal_value_factor(ΔE::LineEnergy, η::Real) =
    principal_value_factor(ΔE.energy, η)

#########################
#  Collision
#########################

"""
    Collision

The collision integral of one field, returned by [`collision_kernel`](@ref). [`compile`](@ref)
turns it into a rate on a momentum grid. `==`, `+`, `-`, [`coeff`](@ref), [`substitute`](@ref),
[`classical_limit`](@ref) and [`dilute_limit`](@ref) act on it exactly. A kernel with a pinched
part says so when printed; [`regular_branch`](@ref) drops that part and
[`KeldyshContraction.pinch_branch`](@ref) selects it. The two limits act on the regular part.
"""
struct Collision{K<:Union{CollisionKernel,NonlocalCollisionKernel}}
    kernel::K
    pinched::PinchedPart
    free_action::Action
end

is_pinched(C::Collision)::Bool = !isempty(C.pinched)
target_family(C::Collision) = target_family(C.kernel)
order(C::Collision) = order(C.kernel)
Base.length(C::Collision) = length(C.kernel)
Base.iszero(C::Collision)::Bool = isempty(C.kernel) && !is_pinched(C)
function Base.isequal(a::Collision, b::Collision)::Bool
    return isequal(a.pinched, b.pinched) && isequal(a.kernel, b.kernel)
end
Base.:(==)(a::Collision, b::Collision) = isequal(a, b)
Base.hash(C::Collision, h::UInt) = hash(Collision, hash(C.kernel, hash(C.pinched, h)))

"""Apply `f` to the regular part and `f_pinched` to the pinched part."""
function map_kernel(f, C::Collision{<:CollisionKernel}, f_pinched=identity)
    return Collision(f(C.kernel), f_pinched(C.pinched), C.free_action)
end
map_kernel(_, C::Collision{<:NonlocalCollisionKernel}, _=identity) = refuse_nonlocal(C)
function refuse_nonlocal(C::Collision)
    return throw(
        ArgumentError(
            "the kernel of $(target_family(C).name) has an interaction V(x - y); only ==, compile and linearize take it",
        ),
    )
end
function combine_kernels(
    f, a::Collision{<:CollisionKernel}, b::Collision{<:CollisionKernel}
)
    return Collision(
        f(a.kernel, b.kernel),
        f(a.pinched, b.pinched),
        merge_free_actions(a.free_action, b.free_action),
    )
end
combine_kernels(_, a::Collision, _) = refuse_nonlocal(a)
Base.:+(a::Collision, b::Collision) = combine_kernels(+, a, b)
Base.:-(a::Collision, b::Collision) = combine_kernels(-, a, b)
sector(C::Collision, m) = map_kernel(k -> sector(k, m), C, P -> sector(P, m))
Base.getindex(C::Collision, m) = sector(C, m)
coeff(C::Collision, m) = map_kernel(k -> coeff(k, m), C, P -> coeff(P, m))
function substitute(C::Collision, rules::Pair...)
    return map_kernel(k -> substitute(k, rules...), C, P -> substitute(P, rules...))
end
substitute(C::Collision, rules::AbstractDict) = substitute(C, collect(rules)...)
classical_limit(C::Collision) = map_kernel(classical_limit, C)
dilute_limit(C::Collision) = map_kernel(dilute_limit, C)
regular_branch(C::Collision) = Collision(C.kernel, PinchedPart(), C.free_action)

"""
    pinch_branch(C::Collision)

The pinched part of a collision integral, without the regular one:
`regular_branch(C) + pinch_branch(C) == C`. It has no finite rate, so [`compile`](@ref) refuses it.

# Examples

```jldoctest
julia> @qfields ϕ::Boson; @params γ;

julia> C = collision_kernel(lindblad_action(ϕ^2 => γ), 2);

julia> regular_branch(C) + KeldyshContraction.pinch_branch(C) == C
true
```
"""
pinch_branch(C::Collision) = Collision(empty_kernel(C.kernel), C.pinched, C.free_action)

function empty_kernel(K::CollisionKernel)
    return typeof(K)(empty(K.terms), K.order, K.target, K.parameter, K.context)
end
empty_kernel(K::NonlocalCollisionKernel) = typeof(K)(empty(K.terms), K.order, K.target)
"""Exact moment of the collision integral; zero for a conserved quantity."""
function project(C::Collision{<:CollisionKernel}, moment::Union{NumberMoment,EnergyMoment})
    return project(C.kernel, moment)
end
function project(
    C::Collision{<:NonlocalCollisionKernel}, ::Union{NumberMoment,EnergyMoment}
)
    return refuse_nonlocal(C)
end

"""
    collision_kernel(S::Action, order; target)
    collision_kernel(Σ::DiagramExpr)

The collision integral of the field `target` as a [`Collision`](@ref), up to the given order in
the couplings. One-body loss and pump in S₀ enter once, as `γp (1 ± n) - γl n`. A real field `φ`
is read as `φ = b + b̄`, so its line has a branch at `ε` and one at `-ε`. After [`shift`](@ref) the
kernel describes the particles outside the condensate, and their anomalous averages `⟨ψψ⟩` are
neglected.

# Examples

```jldoctest
julia> @qfields ϕ::Boson; @params γ;

julia> C = collision_kernel(lindblad_action(ϕ^2 => γ), 1);

julia> length(C)
1
```

See also [Quantum kinetic theory](@ref kinetics-theory).
"""
function collision_kernel(
    S::Action,
    order::Union{Int,AbstractUnitRange{Int}};
    target=nothing,
    rule::AbstractPropagatorRule=PropagatorRule(),
)
    field = target === nothing ? target_family(S, nothing) : _to_mixed_fam(target)
    expanded, field = expand_real_fields(without_anomalous_averages(S), field)
    Σ = kinetic_self_energy(expanded, order; target=field, rule)
    kernel, pinched = regular_kernel(Σ, field, maximum(order))
    return Collision(drop_closed_processes(kernel, S), pinched, free_part(S))
end

"""A shifted action without the terms `φφ ψ̄ψ̄` of S₀, which would give lines `⟨ψψ⟩`."""
function without_anomalous_averages(S::Action)::Action
    (S.is_shifted && isempty(S.pairing)) || return S
    function is_anomalous((monomial, _))
        a, b = monomial.fields[1], monomial.fields[end]
        return !a.real && !b.real && a.orientation === b.orientation
    end
    S0 = QExpr(
        Pair{FieldMonomial,WeightExpr}[term for term in S.S0.terms if !is_anomalous(term)],
        S.contour,
    )
    return Action(S.contour, S.S_bg, S.S_lin, S0, S.S_int, S.pairing, S.is_shifted)
end

"""Without the processes that create all their lines from the vacuum: real fields have ε > 0."""
function drop_closed_processes(K::CollisionKernel, S::Action)
    reals = real_families(S)
    isempty(reals) && return K
    is_real(atom) = any(f -> f.name === atom.family.name, reals)
    function is_open(sector)
        return all(frequency_support(sector).shells) do shell
            return !all(((a, c),) -> is_real(a) && c > 0, shell.energy) &&
                   !all(((a, c),) -> is_real(a) && c < 0, shell.energy)
        end
    end
    terms = filter(term -> is_open(term.first), K.terms)
    return typeof(K)(terms, K.order, K.target, K.parameter, K.context)
end
drop_closed_processes(K::NonlocalCollisionKernel, ::Action) = K

function collision_kernel(Σ::DiagramExpr{<:AbstractDiagramRep,SelfEnergyRole})
    isempty(Σ) && throw(ArgumentError("cannot build a Collision from an empty self-energy"))
    field = first(keys(Σ.terms)).graph.legs[1].field.family
    kernel, pinched = regular_kernel(Σ, _to_mixed_fam(field), 0)
    return Collision(kernel, pinched, Σ.free_action)
end

"""The quadratic terms of `S₀` as vertices. Hermitian terms cancel in the collision integral."""
function one_body_vertices(S::Action)::Action
    empty = QExpr(S.contour)
    return Action(S.contour, empty, empty, empty, S.S0, S.pairing, S.is_shifted)
end

function real_families(S::Action)::Vector{FieldFamily{Mixed}}
    reals = FieldFamily{Mixed}[]
    for part in (S.S0, S.S_int), (monomial, _) in part.terms, atom in monomial.fields
        atom.kind === FieldKindTag.RealBoson || continue
        family = _to_mixed_fam(atom)
        family in reals || push!(reals, family)
    end
    return reals
end

"""The action with every propagating real field `φ` replaced by `b + b̄`, where `b` is neutral."""
function expand_real_fields(
    S::Action, target::FieldFamily{Mixed}
)::Tuple{Action,FieldFamily{Mixed}}
    reals = real_families(S)
    isempty(reals) && return S, target
    quasiparticle(f) = FieldFamily{Mixed}(
        f.name, f.indices, FieldStatistics.Bosonic, false, 0, FieldKindTag.Boson
    )
    rules = map(reals) do f
        b = qexpr(quasiparticle(f))
        return f => b + bar(b)
    end
    is_real(monomial) = any(atom -> atom.kind === FieldKindTag.RealBoson, monomial.fields)
    target in reals && check_undamped(S, target)
    # S₀ of a real field gives its dispersion. Written in b it would hold b b terms.
    S0 = QExpr(
        Pair{FieldMonomial,WeightExpr}[term for term in S.S0.terms if !is_real(term.first)],
        S.contour,
    )
    S_int = substitute(S.S_int, rules...)
    expanded = Action(S.contour, S.S_bg, S.S_lin, S0, S_int, S.pairing, S.is_shifted)
    return expanded, target in reals ? quasiparticle(target) : target
end

function check_undamped(S::Action, target::FieldFamily{Mixed})::Nothing
    is_noise(a) =
        _to_mixed_fam(a) == target &&
        !is_classical(FieldSlot(target, false, Int(a.branch.slot)))
    for (monomial, _) in S.S0.terms
        all(is_noise, monomial.fields) && throw(
            ArgumentError(
                "loss or noise of the real field $(target.name) in S₀ has no one-body rate yet",
            ),
        )
    end
    return nothing
end

"""The regular and the pinched part of the collision integral of `Σ`."""
function regular_kernel(
    Σ::DiagramExpr{WignerRep{0},SelfEnergyRole}, target::FieldFamily{Mixed}, order::Int
)
    isempty(Σ) && return zero_kernel(target, order), PinchedPart()
    _has_static_nonlocal_kernel_edges(Σ) && return lower_nonlocal_kernel(Σ)
    _has_elastic_disorder_only(Σ) &&
        return _lower_elastic_disorder_collision_kernel(Σ), PinchedPart()
    kernel, pinched = zero_kernel(target, order), PinchedPart()
    for self_energy_sector in _diagram_expr_to_kinetic_sectors(Σ)
        reduced = reduce_frequencies(
            spectral_dispersive(off_shell_collision(self_energy_sector))
        )
        add_pinched!(pinched, reduced)
        occupations = reduce_occupations(resolved_only(reduced))
        kernel += kinetic_kernel(quotient_momenta(occupations))
    end
    return kernel, pinched
end
function regular_kernel(Σ::DiagramExpr, target::FieldFamily{Mixed}, order::Int)
    return regular_kernel(homogeneous_limit(Σ), target, order)
end
homogeneous_limit(Σ::DiagramExpr{MomentumRep}) = wigner_transform(Σ; gradient_order=Val(0))
homogeneous_limit(Σ::DiagramExpr{CoordinateRep}) = homogeneous_limit(fourier_transform(Σ))
function homogeneous_limit(::DiagramExpr{WignerRep{O}}) where {O}
    return throw(
        ArgumentError(
            "collision_kernel is the homogeneous collision integral, WignerRep{0}; got WignerRep{$O}. For gradient terms see kadanoff_baym_lhs",
        ),
    )
end

function zero_kernel(target::FieldFamily{Mixed}, order::Int)
    return CollisionKernel{ComplexRationals,Mixed,0,HomogeneousWignerContext}(
        Dict{CollisionKernelSector{Mixed},OccupationPolynomial{ComplexRationals,Mixed}}(),
        order,
        target,
        one(ParameterMonomial),
        HomogeneousWignerContext(),
    )
end

#########################
#  Linear response
#########################

"""
    LinearizedCollision

A [`Collision`](@ref) and the occupation around which it is linear, returned by
[`linearize`](@ref). `matrix(L, D; lines, params)` is the Jacobian on the grid.
"""
struct LinearizedCollision{C<:Collision,B}
    collision::C
    background::B
end

"""
    ProjectedCollision

A [`LinearizedCollision`](@ref) and the modes it acts on, returned by [`project`](@ref).
`matrix(P)` is exact and symbolic, `matrix(P, D; lines, params)` is numerical.
"""
struct ProjectedCollision{L<:LinearizedCollision,M<:Tuple}
    linearized::L
    modes::M
end

"""
    linearize(C::Collision, background)

The linear response of a collision integral around `background`: a number or symbol, a vector on
the grid, or one of these per field, `(c=n_c, φ=n_φ)`. Only the occupation of the target varies.
"""
linearize(C::Collision, background) = LinearizedCollision(C, background)

"""
    project(L::LinearizedCollision, modes::Tuple)

Restrict the response to `modes`: [`NumberMoment`](@ref), [`EnergyMoment`](@ref) or functions of
`k`. Entry `(i, j)` of `matrix` is `∫ₖ φᵢ(k) δC/δn[φⱼ](k)`.
"""
project(L::LinearizedCollision, modes::Tuple) = ProjectedCollision(L, modes)
