# The free propagator as a formula: G₀⁻¹(ω, k) is the second functional derivative of S₀.
#
# With Φ the vector of all rotated field components, S₀ = ½ ∫ Φ(-p)ᵀ M(p) Φ(p) and
# ⟨Φ(p) Φ(-p)ᵀ⟩ = i M(p)⁻¹. For ψ(t) = ∫dω/2π e^{-iωt} ψ(ω): ∂ₜ → -iω and ∂ₓ → ik.

const FREQUENCY_NAME = :ω
const MOMENTUM_NAMES = (:k, :k_y, :k_z)
const INFINITESIMAL_NAME = :η

"""One rotated component of a field: a row of the quadratic form of S₀."""
struct FieldSlot
    family::FieldFamily{Mixed}
    is_barred::Bool
    branch::Int
end

# Gᴿ = ⟨classical quantum⟩. In the Larkin-Ovchinnikov basis ψ₁ and ψ̄₂ play the classical part.
function is_classical(s::FieldSlot)::Bool
    is_fermionic(s.family) || return s.branch == 2
    s.family.self_conjugate && return s.branch == 1
    return s.branch == (s.is_barred ? 2 : 1)
end

abstract type AbstractDistribution end

"""No distribution: Gᴷ of a field without noise in S₀ is then not defined."""
struct NoDistribution <: AbstractDistribution end

"""Equilibrium distribution with inverse temperature `β` and chemical potential `μ`; see [`thermal`](@ref)."""
struct ThermalDistribution{W} <: AbstractDistribution
    β::Coeff
    μ::Coeff
    width::W
    on_shell::Bool
end

"""
    thermal(β; μ, width=0, on_shell=false)

Equilibrium: ``G^K = F(ω)(G^R - G^A)`` with ``F = \\coth(β(ω-μ)/2)`` for bosons,
``\\tanh(β(ω-μ)/2)`` for fermions and ``-1/(βω)`` for classical (MSRJ) fields. `β` and `μ` are
numbers or symbols. Use `μ=0` if S₀ already holds the chemical potential.

For a field without damping in S₀, ``G^R - G^A`` is a δ function. Its formula keeps the
infinitesimal `η`, ``G^R(ω + iη) - G^A(ω - iη)``. `width` broadens the line instead: a half width
Γ, or a function `ω -> Γ(ω)`. A constant width needs `on_shell=true` for a boson, which takes F
at the energy of the pole, because F diverges at ω = μ.

See also [`free_propagator`](@ref).
"""
function thermal(β; μ, width=0, on_shell::Bool=false)
    line_width = width isa Union{Number,Coeff} ? Coeff(width) : width
    return ThermalDistribution(Coeff(β), Coeff(μ), line_width, on_shell)
end

"""
    PropagatorMatrix

The free propagator of an action, as formulas in the frequency `ω` and the momentum `k`
(`k_y`, `k_z` for further axes). Returned by [`free_propagator`](@ref).

- `P[Propagator(a, bar(b))][Retarded()]` is one entry of G₀.
- `P[a]` selects the block of fields coupled to `a`.
- `matrix(P, Retarded())` is G₀⁻¹ in the retarded sector.
"""
struct PropagatorMatrix{D<:AbstractDistribution}
    slots::Vector{FieldSlot}
    quadratic_form::Matrix{Coeff}
    contour::ContourMeta
    distribution::D
    selected::Vector{FieldFamily{Mixed}}
end

"""
    free_propagator(S::Action; distribution)::PropagatorMatrix

The free propagator G₀ read from the quadratic part S₀ of the action, in the basis of the
action. A background field from [`shift`](@ref) enters with its physical amplitude.

``G^K`` follows from the noise terms of S₀, ``G^K = -G^R P^K G^A``. A field without noise needs
`distribution=thermal(β; μ)`.

# Examples

```jldoctest
julia> @qfields a::Boson; @params ε κ;

julia> S = keldysh_action(im * bar(a) * partial(a, :t) - ε * bar(a) * a; jump_ops=[a => κ]);

julia> G₀ = free_propagator(S);

julia> G₀[Propagator(a, bar(a))][Retarded()]
1 / ((-ε + ω) + (1//2)*κim)
```

See also [`PropagatorMatrix`](@ref), [`thermal`](@ref), [`substitute`](@ref).
"""
function free_propagator(
    S::Action; distribution::AbstractDistribution=NoDistribution()
)::PropagatorMatrix
    return free_propagator(S.S0, distribution)
end

function free_propagator(S0::QExpr, distribution::AbstractDistribution)::PropagatorMatrix
    slots = FieldSlot[]
    quadratic_terms = Tuple{Int,Int,Coeff,FieldAtom,FieldAtom}[]
    for (mono, w) in S0.terms
        length(mono.fields) == 2 || continue
        a, b = mono.fields
        (a.branch.kind === BranchKind.Rotated && b.branch.kind === BranchKind.Rotated) ||
            throw(
                ArgumentError(
                    "free_propagator needs an action in a rotated Keldysh basis; use change_basis",
                ),
            )
        isequal(a.indices, b.indices) &&
        isempty(a.indexed_derivs) &&
        isempty(b.indexed_derivs) || throw(
            ArgumentError(
                "free_propagator: the S₀ term $mono is not diagonal in its indices"
            ),
        )
        c = scalar_weight(w, S0.contour)
        iszero(c) && continue
        push!(quadratic_terms, (slot_index!(slots, a), slot_index!(slots, b), c, a, b))
    end
    isempty(quadratic_terms) && throw(ArgumentError("the action has no quadratic part S₀"))
    form = zeros(Coeff, length(slots), length(slots))
    for (i, j, c, a, b) in quadratic_terms
        for name in (FREQUENCY_NAME, MOMENTUM_NAMES..., INFINITESIMAL_NAME)
            ExactScalars.depends_on(c, param_var(name)) && throw(
                ArgumentError(
                    "the parameter $name of S₀ has the name of a propagator variable; rename it",
                ),
            )
        end
        exchange = is_fermionic(a) && is_fermionic(b) ? -1 : 1
        form[i, j] += c * derivative_factor(a.deriv, -1) * derivative_factor(b.deriv, 1)
        form[j, i] +=
            exchange * c * derivative_factor(b.deriv, -1) * derivative_factor(a.deriv, 1)
    end
    return PropagatorMatrix(slots, form, S0.contour, distribution, FieldFamily{Mixed}[])
end

function slot_index!(slots::Vector{FieldSlot}, a::FieldAtom)::Int
    is_barred = a.orientation === Orientation.Barred && !a.real
    slot = FieldSlot(_to_mixed_fam(a), is_barred, Int(a.branch.slot))
    i = findfirst(==(slot), slots)
    i === nothing || return i
    push!(slots, slot)
    return length(slots)
end

# ∂ₜ → -iω and ∂ⱼ → ikⱼ acting on Φ(direction * p)
function derivative_factor(d::DerivativeMultiIndex, direction::Int)::Coeff
    factor = (-im * direction * param_var(FREQUENCY_NAME))^Int(derivative_order(d, 1))
    for (axis, name) in enumerate(MOMENTUM_NAMES)
        factor *= (im * direction * param_var(name))^Int(derivative_order(d, axis + 1))
    end
    return factor
end

"""
The weight of a term as a scalar. A static, uniform background φ has φ_q = 0 and
φ_c = √2 φ (φ in `AsymmetricRAK`), with φ the physical amplitude.
"""
function scalar_weight(w::WeightExpr, contour::ContourMeta)::Coeff
    total = zero(Coeff)
    for (factor, c) in w.terms
        isempty(factor.kernels) &&
        isempty(factor.tensors) &&
        isempty(factor.mom_monomial) || throw(
            ArgumentError(
                "the weight $w has a kernel, tensor or momentum factor and is not a scalar",
            ),
        )
        total += c * background_amplitude(factor.cfields, contour)
    end
    return total
end

# φ and its conjugate φ̄ are two symbols; numbers for φ̄ follow from φ.
function background_name(family, orientation::Orientation.T)::Symbol
    is_bar = orientation === Orientation.Barred && !family.real
    return is_bar ? Symbol(family.name, '\u0304') : family.name
end

function background_amplitude(cfields::Vector{CFieldAtom}, contour::ContourMeta)::Coeff
    amplitude = one(Coeff)
    for φ in cfields
        isempty(φ.deriv) && isempty(φ.indices) ||
            throw(ArgumentError("the background $φ is not static and uniform"))
        φ.branch.kind === BranchKind.Rotated || throw(
            ArgumentError("the background $φ has no classical component; rotate the basis"),
        )
        φ.branch.slot == 2 || return zero(Coeff)
        amplitude *= param_var(background_name(φ.family, φ.orientation))
        contour.basis_kind === BasisKind.AsymmetricRAK || (amplitude *= SQRT2)
    end
    return amplitude
end

#########################
#  Entries
#########################

# The fields of one Gᴿ block: its classical slots, and for each of them the quantum slot of the
# conjugate field. Gᴿ = M[quantum, classical]⁻¹ and Gᴬ = M[classical, quantum]⁻¹.
struct CausalBlock
    classical::Vector{Int}
    quantum::Vector{Int}
end

function find_slot(P::PropagatorMatrix, family, is_barred::Bool, branch::Int)::Int
    i = findfirst(
        s -> isequal(s.family, family) && s.is_barred == is_barred && s.branch == branch,
        P.slots,
    )
    i === nothing && throw(
        ArgumentError(
            "S₀ has no kinetic term for $(family.name) in this Keldysh component"
        ),
    )
    return i
end

function conjugate_partner(P::PropagatorMatrix, i::Int)::Int
    s = P.slots[i]
    is_barred = s.family.self_conjugate ? false : !s.is_barred
    j = findfirst(P.slots) do x
        return isequal(x.family, s.family) &&
               x.is_barred == is_barred &&
               is_classical(x) != is_classical(s)
    end
    j === nothing && throw(ArgumentError("S₀ has no kinetic term for $(s.family.name)"))
    return j
end

function causal_block(P::PropagatorMatrix, start::Int)::CausalBlock
    classical = [is_classical(P.slots[start]) ? start : conjugate_partner(P, start)]
    quantum = Int[]
    is_growing = true
    while is_growing
        is_growing = false
        for i in eachindex(P.slots)
            if is_classical(P.slots[i])
                i in classical && continue
                any(q -> !iszero(P.quadratic_form[q, i]), quantum) || continue
                push!(classical, i)
            else
                i in quantum && continue
                any(c -> !iszero(P.quadratic_form[i, c]), classical) || continue
                push!(quantum, i)
            end
            is_growing = true
        end
    end
    sort!(classical; by=i -> (P.slots[i].is_barred, i))
    rows = [conjugate_partner(P, i) for i in classical]
    issetequal(rows, quantum) ||
        throw(ArgumentError("the S₀ block of $(P.slots[start].family.name) is singular"))
    return CausalBlock(classical, rows)
end

function inverse_retarded(P::PropagatorMatrix, b::CausalBlock)
    return P.quadratic_form[b.quantum, b.classical]
end
function inverse_advanced(P::PropagatorMatrix, b::CausalBlock)
    return P.quadratic_form[b.classical, b.quantum]
end
function noise_matrix(P::PropagatorMatrix, b1::CausalBlock, b2::CausalBlock)
    return P.quadratic_form[b1.quantum, b2.quantum]
end

# Branches of the two ends of the R, A and K line, as in `contraction_rule`.
function line_branches(l::Line, component::AbstractComponent)::Tuple{Int,Int}
    index = if component isa Retarded
        1
    elseif component isa Advanced
        2
    else
        3
    end
    is_fermionic(l.a) || return ((2, 1), (1, 2), (2, 2))[index]
    l.a.self_conjugate && return ((1, 2), (2, 1), (1, 1))[index]
    l.pairing === PropagatorPairing.Normal && return ((1, 1), (2, 2), (1, 2))[index]
    l.pairing === PropagatorPairing.Anomalous && return ((1, 2), (2, 1), (1, 1))[index]
    return ((2, 1), (1, 2), (2, 2))[index]
end

function line_slots(
    P::PropagatorMatrix, l::Line, component::AbstractComponent
)::Tuple{Int,Int}
    branch_a, branch_b = line_branches(l, component)
    is_barred_a = l.pairing === PropagatorPairing.AnomalousBar && !l.a.self_conjugate
    is_barred_b = l.pairing !== PropagatorPairing.Anomalous && !l.b.self_conjugate
    return (
        find_slot(P, l.a, is_barred_a, branch_a), find_slot(P, l.b, is_barred_b, branch_b)
    )
end

function propagator_formula(P::PropagatorMatrix, l::Line, ::Retarded)::Coeff
    return shift_frequency(sharp_formula(P, l, Retarded()), im * formula_width(P, l))
end
function propagator_formula(P::PropagatorMatrix, l::Line, ::Advanced)::Coeff
    return shift_frequency(sharp_formula(P, l, Advanced()), -im * formula_width(P, l))
end

function shift_frequency(c::Coeff, shift::Coeff)::Coeff
    iszero(shift) && return c
    ω = param_var(FREQUENCY_NAME)
    return SymbolicUtils.substitute(c, Dict(ω => ω + shift))
end

formula_width(P::PropagatorMatrix{NoDistribution}, ::Line)::Coeff = zero(Coeff)
formula_width(P::PropagatorMatrix{ThermalDistribution{Coeff}}, ::Line)::Coeff =
    P.distribution.width
function formula_width(::PropagatorMatrix, l::Line)::Coeff
    return throw(
        ArgumentError("the width of $(l.a.name) is a function; its line has no formula")
    )
end

function sharp_formula(P::PropagatorMatrix, l::Line, ::Retarded)::Coeff
    i, j = line_slots(P, l, Retarded())
    block = causal_block(P, i)
    j in block.quantum || return zero(Coeff)
    G = inv(inverse_retarded(P, block))
    return G[findfirst(==(i), block.classical), findfirst(==(j), block.quantum)]
end

function sharp_formula(P::PropagatorMatrix, l::Line, ::Advanced)::Coeff
    i, j = line_slots(P, l, Advanced())
    block = causal_block(P, j)
    i in block.quantum || return zero(Coeff)
    G = inv(inverse_advanced(P, block))
    return G[findfirst(==(i), block.quantum), findfirst(==(j), block.classical)]
end

function propagator_formula(P::PropagatorMatrix, l::Line, ::Keldysh)::Coeff
    i, j = line_slots(P, l, Keldysh())
    left, right = causal_block(P, i), causal_block(P, j)
    has_noise = any(b -> has_noise_term(P, b), (left, right))
    if has_noise
        P.distribution isa NoDistribution || refuse_distribution(l)
        all(b -> is_damped(P, b), (left, right)) || throw(
            ArgumentError(
                "S₀ has noise for $(l.a.name) but no damping, so Gᴷ has no steady state"
            ),
        )
        noise = noise_matrix(P, left, right)
        G = -(inv(inverse_retarded(P, left)) * noise * inv(inverse_advanced(P, right)))
        return G[findfirst(==(i), left.classical), findfirst(==(j), right.classical)]
    end
    any(c -> depends_on_frequency(P, c), left.classical) || return zero(Coeff)
    F = distribution_function(P.distribution, P, l.a)
    G_R, G_A = sharp_formula(P, l, Retarded()), sharp_formula(P, l, Advanced())
    is_damped(P, left) && return F * (G_R - G_A)
    P.distribution.on_shell && throw(
        ArgumentError(
            "the line of $(l.a.name) takes F at the pole and has no formula in ω"
        ),
    )
    # Gᴿ - Gᴬ of an undamped line is a δ function. It needs a width, or the i0⁺ of the two lines.
    width = formula_width(P, l)
    iszero(width) && (width = param_var(INFINITESIMAL_NAME))
    return F * (shift_frequency(G_R, im * width) - shift_frequency(G_A, -im * width))
end

function refuse_distribution(l::Line)
    return throw(
        ArgumentError(
            "S₀ holds the noise of $(l.a.name), which fixes Gᴷ; drop the distribution"
        ),
    )
end

function missing_distribution(family::FieldFamily)
    return throw(
        ArgumentError(
            "S₀ has no noise for $(family.name), so Gᴷ needs a distribution: free_propagator(S; distribution=thermal(β; μ)), or lines=($(family.name) => thermal(β; μ),)",
        ),
    )
end

function has_noise_term(P::PropagatorMatrix, b::CausalBlock)::Bool
    return any(!iszero, @view P.quadratic_form[b.quantum, .!is_classical.(P.slots)])
end

# A Hermitian S₀ is symmetric under the exchange of classical and quantum components.
function is_damped(P::PropagatorMatrix, b::CausalBlock)::Bool
    exchanged = P.quadratic_form[
        other_branch.(Ref(P), b.quantum), other_branch.(Ref(P), b.classical)
    ]
    return !isequal(inverse_retarded(P, b), exchanged)
end

function other_branch(P::PropagatorMatrix, i::Int)::Int
    s = P.slots[i]
    return find_slot(P, s.family, s.is_barred, 3 - s.branch)
end

depends_on_frequency(P::PropagatorMatrix, i::Int)::Bool = any(
    c -> ExactScalars.depends_on(c, param_var(FREQUENCY_NAME)),
    @view P.quadratic_form[:, i]
)

function distribution_function(
    ::NoDistribution, P::PropagatorMatrix, family::FieldFamily{Mixed}
)
    return missing_distribution(family)
end
function distribution_function(
    d::ThermalDistribution, P::PropagatorMatrix, family::FieldFamily{Mixed}
)::Coeff
    ω = param_var(FREQUENCY_NAME)
    kms_statistics(family) isa ClassicalFDT && return -inv(d.β * ω)
    x = real(to_num(d.β * (ω - d.μ) / 2))
    F = Coeff(is_fermionic(family) ? tanh(x) : coth(x))
    return _family_basis_norm(P.contour, family).gk_scale * F
end

"""
    PropagatorEntry

One line of a [`PropagatorMatrix`](@ref), `P[Propagator(a, b)][Retarded()]`. It prints as a
formula in `ω` and `k`; `ExactScalar(entry)` returns that formula.
"""
struct PropagatorEntry{D<:AbstractDistribution,C<:AbstractComponent}
    propagator::PropagatorMatrix{D}
    line::Line
    component::C
end

function ExactScalars.ExactScalar(e::PropagatorEntry)
    return propagator_formula(e.propagator, e.line, e.component)
end
function ExactScalars.ExactScalar(e::PropagatorEntry{<:AbstractDistribution,AllComponents})
    return throw(ArgumentError("pick a component first: P[$(e.line)][Retarded()]"))
end

Base.getindex(P::PropagatorMatrix, l::Line) = PropagatorEntry(P, l, AllComponents())
function Base.getindex(e::PropagatorEntry, c::ComponentArg)
    return PropagatorEntry(e.propagator, e.line, as_component(c))
end
function Base.getindex(P::PropagatorMatrix, f::FieldFamily)
    return PropagatorMatrix(
        P.slots, P.quadratic_form, P.contour, P.distribution, [_to_mixed_fam(f)]
    )
end

Base.:(==)(a::PropagatorEntry, b::PropagatorEntry) = isequal(Coeff(a), Coeff(b))
Base.hash(e::PropagatorEntry, h::UInt) = hash(Coeff(e), hash(PropagatorEntry, h))
Base.iszero(e::PropagatorEntry) = iszero(Coeff(e))

function selected_blocks(P::PropagatorMatrix)::Vector{CausalBlock}
    blocks = CausalBlock[]
    for (i, s) in pairs(P.slots)
        is_classical(s) && !s.is_barred || continue
        any(b -> i in b.classical, blocks) && continue
        push!(blocks, causal_block(P, i))
    end
    isempty(P.selected) && return blocks
    return filter(blocks) do b
        return any(i -> P.slots[i].family in P.selected, b.classical)
    end
end

"""
    matrix(P::PropagatorMatrix, Retarded())

The inverse free propagator G₀⁻¹ of the retarded (or advanced) sector. Rows and columns run
over the coupled fields; with anomalous terms in S₀ they are (ψ, ψ̄).
"""
function matrix(P::PropagatorMatrix, component::ComponentArg)::Matrix{Coeff}
    c = as_component(component)
    c isa Retarded ||
        c isa Advanced ||
        throw(ArgumentError("matrix(P, c) is G₀⁻¹ for Retarded() or Advanced(), got $c"))
    blocks = selected_blocks(P)
    n = sum(b -> length(b.classical), blocks; init=0)
    out = zeros(Coeff, n, n)
    offset = 0
    for b in blocks
        range = offset .+ eachindex(b.classical)
        out[range, range] = if c isa Retarded
            inverse_retarded(P, b)
        else
            permutedims(inverse_advanced(P, b))
        end
        offset += length(b.classical)
    end
    return out
end

function Base.show(io::IO, e::PropagatorEntry)
    print_formula(io, Coeff(e))
    return nothing
end
# As numerator over denominator, with the highest power of ω in the denominator normalised to 1.
function print_formula(io::IO, c::Coeff)
    ω = param_var(FREQUENCY_NAME)
    below = denominator(c)
    ExactScalars.depends_on(below, ω) || return (print(io, c); nothing)
    order = last(ExactScalars.order_bounds(below, ω))
    leading = ExactScalars.coeff(below, ω^order; vars=(ω,))
    above = string(numerator(c) / leading)
    needs_parentheses = occursin(' ', above)
    print(io, needs_parentheses ? "($above)" : above, " / (", below / leading, ")")
    return nothing
end

function Base.show(io::IO, e::PropagatorEntry{<:AbstractDistribution,AllComponents})
    print(io, e.line, " with components Retarded, Advanced, Keldysh")
    return nothing
end

function Base.show(io::IO, P::PropagatorMatrix)
    fields = unique(s.family.name for b in selected_blocks(P) for s in P.slots[b.classical])
    print(io, "PropagatorMatrix(", join(fields, ", "), ")")
    return nothing
end
function Base.show(io::IO, ::MIME"text/plain", P::PropagatorMatrix)
    print(io, P, " with G₀⁻¹ in the retarded sector:")
    for row in eachrow(matrix(P, Retarded()))
        print(io, "\n  ", join(row, "   "))
    end
    return nothing
end

#########################
#  Writing out the lines of a diagram
#########################

"""
    substitute(Σ::DiagramExpr, G₀::PropagatorMatrix)

Write out every line of `Σ` with the free propagator: the integrand, an exact rational
function of the external `ω`, `k` and, for loop diagrams, of `ω_l1`, `k_l1`, .... The measure
is not included. `Σ` needs a single component, as in `Σ[Retarded]`.
"""
function substitute(d::DiagramExpr{MomentumRep}, P::PropagatorMatrix)::Coeff
    _check_single_component_for_symbolic_sub(d)
    formulas = Dict{Tuple{Line,PropagatorComponent.T},Coeff}()
    total = zero(Coeff)
    frequency_loops = Set{Int}()
    for (key, w) in d.terms
        flow = key.momentum
        n_external = Int(flow.n_external)
        value = routed_weight(w, d.contour, flow)
        free_loops = Set{Int}()
        for (e, edge_flow) in zip(key.graph.edges, flow.edge_flows)
            for l in (n_external + 1):length(edge_flow.freq)
                iszero(edge_flow.freq[l]) || push!(free_loops, l)
            end
            is_equal_time_line(e.spec) && continue
            e.spec.role === LineRole.Bare || throw(
                ArgumentError(
                    "the line $(e.spec.name) is not a bare propagator; G₀ has no value for it",
                ),
            )
            line = Line(e)
            entry = get!(formulas, (line, e.spec.component)) do
                return propagator_formula(P, line, line_component(e.spec.component))
            end
            value *= SymbolicUtils.substitute(entry, routing_rules(flow, edge_flow))
        end
        push!(frequency_loops, length(free_loops))
        total += value
    end
    length(frequency_loops) <= 1 || throw(
        ArgumentError(
            "the diagrams have different numbers of frequency loops, so they are not one integrand; substitute into Σ[i] or a sector",
        ),
    )
    return total
end

function line_component(c::PropagatorComponent.T)::AbstractComponent
    c === PropagatorComponent.Retarded && return Retarded()
    c === PropagatorComponent.Advanced && return Advanced()
    c === PropagatorComponent.Keldysh && return Keldysh()
    return throw(ArgumentError("G₀ has no component $(propagator_component_tag(c))"))
end

# The single external momentum is (ω, k); every other one carries its label.
function routed_variable(name::Symbol, flow::MomentumFlowData, i::Int)::Coeff
    i == 1 && flow.n_external == 1 && return param_var(name)
    return param_var(Symbol(name, :_, flow.basis_labels[i]))
end

function routed_sum(name::Symbol, flow::MomentumFlowData, p::LinearMomentum)::Coeff
    return sum(
        (Coeff(Rational{Int}(p[i])) * routed_variable(name, flow, i) for i in 1:length(p));
        init=zero(Coeff),
    )
end

function routing_rules(flow::MomentumFlowData, edge::MomentumEdgeFlow)
    rules = Dict{Coeff,Coeff}(
        param_var(FREQUENCY_NAME) => routed_sum(FREQUENCY_NAME, flow, edge.freq)
    )
    for name in MOMENTUM_NAMES
        rules[param_var(name)] = routed_sum(name, flow, edge.spatial)
    end
    return rules
end

"""
Whether a weight factor is a number. A two-point function of a field with an internal index is
diagonal, `δ(e1, e2)`; its value is that of one diagonal element.
"""
function is_scalar_factor(factor::FactorKey)::Bool
    isempty(factor.kernels) || return false
    isempty(factor.tensors) && return true
    t = first(factor.tensors)
    return length(factor.tensors) == 1 &&
           t.species === TensorSpecies.Delta &&
           all(index -> index.copy_id == EXTERNAL_COPY_ID, t.indices)
end

function routed_weight(w::WeightExpr, contour::ContourMeta, flow::MomentumFlowData)::Coeff
    total = zero(Coeff)
    for (factor, c) in w.terms
        is_scalar_factor(factor) || throw(
            ArgumentError(
                "the weight $w has a kernel or tensor factor and is not a scalar"
            ),
        )
        value = c * background_amplitude(factor.cfields, contour)
        for f in factor.mom_monomial.factors
            slot = derivative_axis_slot(f.axis)
            name = slot == 1 ? FREQUENCY_NAME : MOMENTUM_NAMES[slot - 1]
            value *= routed_sum(name, flow, f.momentum)
        end
        total += value
    end
    return total
end
