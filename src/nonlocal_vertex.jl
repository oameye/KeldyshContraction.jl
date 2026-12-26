############################################################
#  Non-local / Momentum-Dependent Vertices & Fourier Routing
############################################################

"""
    VertexKernel(name::Symbol, evaluator; symmetric=false)
    VertexKernel(name::Symbol, evaluator, ::Val{N}; symmetric=false)

Momentum-dependent vertex kernel `V` attached to a [`NonLocalVertex`](@ref).

- Constructed with `Val(N)`, `evaluator` is called as `evaluator(p_1, ..., p_N)` with the
  `N` evaluated leg momenta in vertex slot order.
- Constructed without `Val(N)`, `evaluator` is called as `evaluator(ps)` with the vector
  of evaluated leg momenta `[p_1, ..., p_N]`.
- Constructed via [`transfer_kernel`](@ref), `evaluator` is called as `evaluator(q)` with
  the single momentum transfer `q` leaving the designated transfer slots.
"""
struct VertexKernel{F,A}
    name::Symbol
    evaluator::F
    transfer_slots::Vector{Int}
    symmetric::Bool
end

function VertexKernel(name::Symbol, evaluator::F=nothing; symmetric::Bool=false) where {F}
    return VertexKernel{F,Val{:vector}}(name, evaluator, Int[], symmetric)
end

function VertexKernel(
    name::Symbol, evaluator::F, ::Val{N}; symmetric::Bool=false
) where {F,N}
    N isa Int && N > 0 || throw(ArgumentError("vertex kernel arity must be a positive Int"))
    return VertexKernel{F,Val{N}}(name, evaluator, Int[], symmetric)
end

"""
    transfer_kernel(name::Symbol, evaluator=nothing; transfer_slots=[1, 2], symmetric=true)

Construct a momentum-transfer [`VertexKernel`](@ref) representing a two-body potential `V(q)`.

Here `q` is the net momentum transferred out of `transfer_slots` under the package Fourier
convention `G(x_out - x_in) = ∫ e^{+i p (x_out - x_in)} G(p)` and
`V(x - y) = ∫ e^{+i q (x - y)} V(q)` (giving `+p_j` for barred legs and `-p_j` for unbarred
legs). When `symmetric=true`, `q` and `-q` are canonicalized to the same sign representative
so exchange contractions with `V(k - q)` and `V(q - k)` combine automatically.
"""
function transfer_kernel(
    name::Symbol,
    evaluator::F=nothing;
    transfer_slots::AbstractVector{<:Integer}=Int[1, 2],
    symmetric::Bool=true,
) where {F}
    slots = Int[Int(s) for s in transfer_slots]
    isempty(slots) &&
        throw(ArgumentError("transfer_slots must contain at least one vertex slot index"))
    all(>(0), slots) || throw(ArgumentError("transfer_slots indices must be positive"))
    length(unique(slots)) == length(slots) ||
        throw(ArgumentError("transfer_slots must not contain duplicate indices"))
    sort!(slots)
    return VertexKernel{F,Val{:transfer}}(name, evaluator, slots, symmetric)
end

function Base.isequal(a::VertexKernel{F1,A1}, b::VertexKernel{F2,A2}) where {F1,A1,F2,A2}
    return A1 === A2 &&
           a.name === b.name &&
           isequal(a.evaluator, b.evaluator) &&
           a.transfer_slots == b.transfer_slots &&
           a.symmetric == b.symmetric
end
Base.:(==)(a::VertexKernel, b::VertexKernel) = isequal(a, b)
function Base.hash(k::VertexKernel{F,A}, h::UInt) where {F,A}
    h = hash(VertexKernel, h)
    h = hash(A, h)
    h = hash(k.name, h)
    h = hash(k.evaluator, h)
    h = hash(k.transfer_slots, h)
    return hash(k.symmetric, h)
end

"""One ordered field monomial in a non-local interaction vertex."""
struct NonLocalTerm{C<:Number,S<:Statistics}
    coefficient::C
    legs::Vector{Field{S}}
end

function Base.isequal(
    a::NonLocalTerm{C1,S1}, b::NonLocalTerm{C2,S2}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics}
    return S1 === S2 && isequal(a.coefficient, b.coefficient) && isequal(a.legs, b.legs)
end
Base.:(==)(a::NonLocalTerm, b::NonLocalTerm) = isequal(a, b)
function Base.hash(t::NonLocalTerm, h::UInt)
    return hash(NonLocalTerm, hash(t.legs, hash(t.coefficient, h)))
end

"""
    NonLocalVertex{C<:Number,S<:Statistics,F,A}

Non-local or momentum-dependent interaction vertex carrying ordered field-leg terms and a
[`VertexKernel`](@ref). Because leg slots remain ordered rather than collapsed to a single
local spacetime point, bilocal interactions such as `V(x - y) ψ̄(x) ψ(x) ψ̄(y) ψ(y)` keep
Hartree (`V(0)`) and Fock (`V(k - q)`) contractions distinct for both bosons and fermions.
"""
struct NonLocalVertex{C<:Number,S<:Statistics,F,A} <: AbstractInteraction{S}
    terms::Vector{NonLocalTerm{C,S}}
    kernel::VertexKernel{F,A}
    families::Vector{FieldFamily{S}}
    parameter::ParameterMonomial
end

function _validate_nonlocal_terms(
    terms::Vector{NonLocalTerm{C,S}}, kernel::VertexKernel{F,A}
) where {C<:Number,S<:Statistics,F,A}
    isempty(terms) && throw(ArgumentError("a NonLocalVertex requires at least one term"))
    nlegs = length(first(terms).legs)
    (nlegs > 0 && iseven(nlegs)) || throw(
        ArgumentError("each NonLocalVertex term must have a positive even number of legs"),
    )
    for term in terms
        length(term.legs) == nlegs || throw(
            ArgumentError("all NonLocalVertex terms must have the same number of legs")
        )
        all(is_bulk, term.legs) ||
            throw(ArgumentError("NonLocalVertex only accepts bulk fields"))
        balanced_orientation(term.legs) ||
            throw(ArgumentError("NonLocalVertex only accepts conserved terms"))
        is_physical(term.legs) ||
            throw(ArgumentError("NonLocalVertex only accepts physical terms"))
    end
    for slot in kernel.transfer_slots
        slot <= nlegs ||
            throw(ArgumentError("transfer slot $slot exceeds vertex leg count $nlegs"))
    end
    if A <: Val && A !== Val{:transfer} && A !== Val{:vector}
        arity = _kernel_arity(A)
        arity == nlegs || throw(
            ArgumentError(
                "VertexKernel arity $arity does not match vertex leg count $nlegs"
            ),
        )
    end
    return nothing
end

@inline _kernel_arity(::Type{Val{N}}) where {N} = N

function _nonlocal_families(
    terms::Vector{NonLocalTerm{C,S}}
) where {C<:Number,S<:Statistics}
    fams = FieldFamily{S}[]
    for term in terms
        for f in term.legs
            push!(fams, field_family(f))
        end
    end
    unique!(fams)
    sort!(fams)
    return fams
end

function NonLocalVertex(
    kernel::VertexKernel{F,A},
    legs::AbstractVector{Field{S}};
    coefficient::C=1,
    parameter=DEFAULT_PARAMETER,
) where {C<:Number,S<:Statistics,F,A}
    term = NonLocalTerm{C,S}(coefficient, Field{S}[f(Bulk(1)) for f in legs])
    terms = NonLocalTerm{C,S}[term]
    _validate_nonlocal_terms(terms, kernel)
    return NonLocalVertex{C,S,F,A}(
        terms, kernel, _nonlocal_families(terms), parameter_monomial(parameter)
    )
end

function _extract_qmul_terms(expr::Field{S}) where {S<:Statistics}
    return QMul{Int,S}[canonical_qmul(1, Field{S}[expr])]
end
_extract_qmul_terms(expr::QMul{C,S}) where {C<:Number,S<:Statistics} = QMul{C,S}[expr]
_extract_qmul_terms(expr::QAdd{C,S}) where {C<:Number,S<:Statistics} = expr.arguments

@inline _qfield_statistics(::Field{S}) where {S<:Statistics} = S
@inline _qfield_statistics(::QMul{C,S}) where {C<:Number,S<:Statistics} = S
@inline _qfield_statistics(::QAdd{C,S}) where {C<:Number,S<:Statistics} = S

@inline _qfield_coeff_type(::Field) = Int
@inline _qfield_coeff_type(::QMul{C}) where {C<:Number} = C
@inline _qfield_coeff_type(::QAdd{C}) where {C<:Number} = C

"""
    nonlocal_vertex(kernel::VertexKernel, left_op, right_op; coefficient=1, parameter=:g)

Construct a bilocal [`NonLocalVertex`](@ref) from two local field expressions `left_op`
(at coordinate `x`) and `right_op` (at coordinate `y`) coupled by `kernel`.

Because `left_op` and `right_op` live at distinct spacetime points `x` and `y`, Grassmann
nilpotency is enforced within each local factor separately without falsely annihilating
identical fermionic components across `x` and `y`.
"""
function nonlocal_vertex(
    kernel::VertexKernel{F,A},
    left_op::QField,
    right_op::QField;
    coefficient::CC=1,
    parameter=DEFAULT_PARAMETER,
) where {F,A,CC<:Number}
    left_terms = _extract_qmul_terms(left_op)
    right_terms = _extract_qmul_terms(right_op)
    S = promote_statistics(_qfield_statistics(left_op), _qfield_statistics(right_op))
    C = promote_type(CC, _qfield_coeff_type(left_op), _qfield_coeff_type(right_op))

    out_terms = NonLocalTerm{C,S}[]
    for lt in left_terms, rt in right_terms
        c = convert(C, coefficient * lt.arg_c * rt.arg_c)
        iszero(c) && continue
        legs = Field{S}[]
        sizehint!(legs, length(lt.args_nc) + length(rt.args_nc))
        for f in lt.args_nc
            push!(legs, promote_field(S, f)(Bulk(1)))
        end
        for f in rt.args_nc
            push!(legs, promote_field(S, f)(Bulk(1)))
        end
        push!(out_terms, NonLocalTerm{C,S}(c, legs))
    end
    _validate_nonlocal_terms(out_terms, kernel)
    return NonLocalVertex{C,S,F,A}(
        out_terms, kernel, _nonlocal_families(out_terms), parameter_monomial(parameter)
    )
end

function NonLocalVertex(
    kernel::VertexKernel{F,A},
    left_op::QField,
    right_op::QField;
    coefficient::CC=1,
    parameter=DEFAULT_PARAMETER,
) where {F,A,CC<:Number}
    return nonlocal_vertex(kernel, left_op, right_op; coefficient, parameter)
end

function convert_coefficients(
    ::Type{C}, L::NonLocalVertex{D,S,F,A}
) where {C<:Number,D<:Number,S<:Statistics,F,A}
    terms = NonLocalTerm{C,S}[
        NonLocalTerm{C,S}(convert(C, t.coefficient), copy(t.legs)) for t in L.terms
    ]
    return NonLocalVertex{C,S,F,A}(terms, L.kernel, copy(L.families), L.parameter)
end

function Base.rationalize(L::NonLocalVertex{D,S,F,A}) where {D<:Number,S<:Statistics,F,A}
    R = typeof(_rationalize_scalar(zero(D)))
    terms = NonLocalTerm{R,S}[
        NonLocalTerm{R,S}(_rationalize_scalar(t.coefficient), copy(t.legs)) for t in L.terms
    ]
    return NonLocalVertex{R,S,F,A}(terms, L.kernel, copy(L.families), L.parameter)
end

function Base.:*(c::D, L::NonLocalVertex{C,S,F,A}) where {D<:Number,C<:Number,S,F,A}
    P = promote_type(C, D)
    scaled = NonLocalTerm{P,S}[
        NonLocalTerm{P,S}(convert(P, c * t.coefficient), copy(t.legs)) for t in L.terms
    ]
    return NonLocalVertex{P,S,F,A}(scaled, L.kernel, copy(L.families), L.parameter)
end
Base.:*(L::NonLocalVertex, c::Number) = c * L
Base.:-(L::NonLocalVertex) = -1 * L
Base.:-(a::NonLocalVertex, b::NonLocalVertex) = a + (-b)

function Base.isequal(
    a::NonLocalVertex{C1,S1,F1,A1}, b::NonLocalVertex{C2,S2,F2,A2}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics,F1,F2,A1,A2}
    return S1 === S2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.kernel, b.kernel) &&
           isequal(a.families, b.families) &&
           isequal(a.parameter, b.parameter)
end
Base.:(==)(a::NonLocalVertex, b::NonLocalVertex) = isequal(a, b)
function Base.hash(L::NonLocalVertex, h::UInt)
    return hash(NonLocalVertex, hash((L.terms, L.kernel, L.families, L.parameter), h))
end

function Base.:+(
    a::NonLocalVertex{C1,S1,F,A}, b::NonLocalVertex{C2,S2,F,A}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics,F,A}
    isequal(a.kernel, b.kernel) || throw(
        ArgumentError("cannot add NonLocalVertex values with different VertexKernels")
    )
    isequal(a.parameter, b.parameter) ||
        throw(ArgumentError("cannot add NonLocalVertex values with different parameters"))
    S = promote_statistics(S1, S2)
    C = promote_type(C1, C2)
    combined = NonLocalTerm{C,S}[]
    sizehint!(combined, length(a.terms) + length(b.terms))
    for t in a.terms
        push!(
            combined,
            NonLocalTerm{C,S}(
                convert(C, t.coefficient), Field{S}[promote_field(S, f) for f in t.legs]
            ),
        )
    end
    for t in b.terms
        push!(
            combined,
            NonLocalTerm{C,S}(
                convert(C, t.coefficient), Field{S}[promote_field(S, f) for f in t.legs]
            ),
        )
    end
    _validate_nonlocal_terms(combined, a.kernel)
    return NonLocalVertex{C,S,F,A}(
        combined, a.kernel, _nonlocal_families(combined), a.parameter
    )
end

"""Return the `VertexKernel` carried by a non-local vertex or Fourier result."""
vertex_kernel(L::NonLocalVertex) = L.kernel
field_families(L::NonLocalVertex) = copy(L.families)
parameters(L::NonLocalVertex) = L.parameter
statistics(::NonLocalVertex{C,S}) where {C,S} = S
number_of_propagators(L::NonLocalVertex) = length(first(L.terms).legs) ÷ 2

function target_family(L::NonLocalVertex)
    length(L.families) == 1 || throw(
        ArgumentError(
            "a NonLocalVertex with multiple field families requires an explicit target"
        ),
    )
    return only(L.families)
end

function target_family(L::NonLocalVertex{C,S}, target::FieldFamily{S}) where {C,S}
    target in L.families ||
        throw(ArgumentError("target field family is not in the NonLocalVertex"))
    return target
end

function target_family(
    L::NonLocalVertex{C,Mixed}, target::FieldFamily{S}
) where {C,S<:Union{Boson,Fermion}}
    return target_family(L, promote_family(Mixed, target))
end

function _nonlocal_propagator_fields(L::NonLocalVertex{C,Boson}, target) where {C}
    family = target === nothing ? target_family(L) : target_family(L, target)
    return family[Quantum], family[Classical]
end

function _nonlocal_propagator_fields(L::NonLocalVertex{C,Fermion}, target) where {C}
    family = target === nothing ? target_family(L) : target_family(L, target)
    return family[One], family[Two]
end

function _nonlocal_propagator_fields(L::NonLocalVertex{C,Mixed}, target) where {C}
    family = target === nothing ? target_family(L) : target_family(L, target)
    if is_bosonic(family)
        return family[Quantum], family[Classical]
    else
        return family[One], family[Two]
    end
end

############################################################
#  Non-local Fourier Representation
############################################################

"""Alias for scalar-weighted [`FourierContribution`](@ref) with non-local vertex factors."""
const NonLocalFourierContribution{C<:Number} = FourierContribution{C}

"""Collection of exact momentum-space diagrams with non-local vertex factors."""
struct NonLocalFourierDiagrams{C<:Number,S<:Statistics}
    diagrams::Dict{FourierDiagram{S,Nothing},Vector{NonLocalFourierContribution{C}}}
end

function NonLocalFourierDiagrams{C,S}() where {C<:Number,S<:Statistics}
    K = FourierDiagram{S,Nothing}
    return NonLocalFourierDiagrams{C,S}(Dict{K,Vector{NonLocalFourierContribution{C}}}())
end

function SmallCollections.default(::Type{NonLocalFourierDiagrams{C,S}}) where {C,S}
    return NonLocalFourierDiagrams{C,S}()
end

Base.length(c::NonLocalFourierDiagrams) = length(c.diagrams)
Base.isempty(c::NonLocalFourierDiagrams) = isempty(c.diagrams)
Base.iszero(c::NonLocalFourierDiagrams) = isempty(c.diagrams)
Base.iterate(c::NonLocalFourierDiagrams) = iterate(c.diagrams)
Base.iterate(c::NonLocalFourierDiagrams, state) = iterate(c.diagrams, state)
function Base.eltype(::Type{NonLocalFourierDiagrams{C,S}}) where {C,S}
    return Pair{FourierDiagram{S,Nothing},Vector{NonLocalFourierContribution{C}}}
end
function Base.isequal(
    a::NonLocalFourierDiagrams{C1,S1}, b::NonLocalFourierDiagrams{C2,S2}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics}
    return S1 === S2 && isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::NonLocalFourierDiagrams, b::NonLocalFourierDiagrams) = isequal(a, b)
Base.hash(c::NonLocalFourierDiagrams, h::UInt) = hash(c.diagrams, h)

function _push_nonlocal_fourier!(
    collection::NonLocalFourierDiagrams{C,S},
    graph::FourierDiagram{S,Nothing},
    coefficient::D,
    kinematic::MomentumPolynomial{ComplexRationals},
    vfs::Vector{VertexFactor},
) where {C<:Number,D<:Number,S<:Statistics}
    value = _simplify(convert(C, coefficient))
    iszero(value) && return collection

    contributions = get!(collection.diagrams, graph) do
        return NonLocalFourierContribution{C}[]
    end
    for i in eachindex(contributions)
        existing = contributions[i]
        isequal(existing.kinematic, kinematic) || continue
        isequal(existing.vertex_factors, vfs) || continue
        combined = _simplify(existing.coefficient + value)
        if iszero(combined)
            deleteat!(contributions, i)
            isempty(contributions) && delete!(collection.diagrams, graph)
        else
            contributions[i] = NonLocalFourierContribution{C}(combined, kinematic, vfs)
        end
        return collection
    end
    push!(contributions, NonLocalFourierContribution{C}(value, kinematic, vfs))
    return collection
end

"""Exact Fourier-space dressed propagator with a non-local vertex kernel."""
const NonLocalFourierDressedPropagator{C,S,F,A} = DressedPropagator{
    NonLocalFourierDiagrams{C,S},S,VertexKernel{F,A}
}

"""Exact Fourier-space self-energy with a non-local vertex kernel."""
const NonLocalFourierSelfEnergy{C,S,F,A} = SelfEnergy{
    NonLocalFourierDiagrams{C,S},S,VertexKernel{F,A}
}

function vertex_kernel(
    x::Union{DressedPropagator{R,S,<:VertexKernel},SelfEnergy{R,S,<:VertexKernel}}
) where {R,S}
    return x.meta
end

############################################################
#  Slot-Tracked Wick Contraction & Fourier Routing
############################################################

function _sequence_pairing_sign(
    ::Type{S}, seq::Vector{Field{S}}, paired_indices::Vector{Int}
)::Int8 where {S<:Statistics}
    is_exchange_sign_free(S) && return Int8(1)
    sign = Int8(1)
    n = length(paired_indices)
    @inbounds for i in 1:(n - 1)
        idx_i = paired_indices[i]
        fi = seq[idx_i]
        for j in (i + 1):n
            idx_j = paired_indices[j]
            if idx_i > idx_j
                sign *= exchange_sign(S, fi, seq[idx_j])
            end
        end
    end
    return sign
end

function _sort_fourier_source_with_slots!(
    stripped::Vector{Edge{S}}, decorated::Vector{Edge{S}}, slots::Vector{NTuple{4,Int}}
)::Nothing where {S<:Statistics}
    @inbounds for i in 2:length(stripped)
        j = i
        while j > 1 && _fourier_source_isless(
            stripped[j], decorated[j], stripped[j - 1], decorated[j - 1]
        )
            stripped[j - 1], stripped[j] = stripped[j], stripped[j - 1]
            decorated[j - 1], decorated[j] = decorated[j], decorated[j - 1]
            slots[j - 1], slots[j] = slots[j], slots[j - 1]
            j -= 1
        end
    end
    return nothing
end

function _canonicalize_momentum_sign(p::LinearMomentum)::LinearMomentum
    for c in p.coefficients
        iszero(c) && continue
        return c < 0 ? -p : p
    end
    return p
end

function _build_vertex_factor(
    kernel::VertexKernel{F,A}, legs::Vector{Field{S}}, leg_momenta::Vector{LinearMomentum}
)::VertexFactor where {F,A,S<:Statistics}
    if A === Val{:transfer}
        slots = kernel.transfer_slots
        first_slot = slots[1]
        q = is_barred(legs[first_slot]) ? leg_momenta[first_slot] : -leg_momenta[first_slot]
        for k in 2:length(slots)
            s = slots[k]
            q = is_barred(legs[s]) ? (q + leg_momenta[s]) : (q - leg_momenta[s])
        end
        if kernel.symmetric
            q = _canonicalize_momentum_sign(q)
        end
        return VertexFactor(kernel.name, LinearMomentum[q])
    else
        return VertexFactor(kernel.name, leg_momenta)
    end
end

function _vertex_factor_isless(a::VertexFactor, b::VertexFactor)::Bool
    a.kernel_name === b.kernel_name || return isless(a.kernel_name, b.kernel_name)
    na, nb = length(a.arguments), length(b.arguments)
    na == nb || return na < nb
    @inbounds for i in 1:na
        aa, ab = a.arguments[i], b.arguments[i]
        isequal(aa, ab) || return _linear_momentum_isless(aa, ab)
    end
    return false
end

function _evaluate_routed_nonlocal_factors(
    routed::FourierDiagram{S,Nothing},
    stripped_diagram::Diagram{S},
    decorated::Vector{Edge{S}},
    slots::Vector{NTuple{4,Int}},
    vertex_legs::Vector{Vector{Field{S}}},
    kernel::VertexKernel{F,A},
    O::Int,
    E::Int,
) where {S<:Statistics,F,A}
    decorated_diagram = Diagram(copy(decorated), topology(stripped_diagram))
    decorated_routed = FourierDiagram{S,Nothing}(
        decorated_diagram,
        routed.basis,
        routed.edge_momenta,
        routed.external_count,
        routed.loop_count,
        nothing,
    )
    lowered = lower_fourier_derivatives(decorated_routed)

    leg_momenta = [Vector{LinearMomentum}(undef, length(vertex_legs[v])) for v in 1:O]
    @inbounds for i in 1:E
        v_out, s_out, v_in, s_in = slots[i]
        p = routed.edge_momenta[i]
        if v_out > 0
            leg_momenta[v_out][s_out] = p
        end
        if v_in > 0
            leg_momenta[v_in][s_in] = p
        end
    end

    vfs = Vector{VertexFactor}(undef, O)
    @inbounds for v in 1:O
        vfs[v] = _build_vertex_factor(kernel, vertex_legs[v], leg_momenta[v])
    end
    if O > 1
        sort!(vfs; lt=_vertex_factor_isless)
    end
    return kinematic_factor(lowered), vfs
end

function _push_parallel_edge_permutations!(
    out::NonLocalFourierDiagrams{CD,S},
    routed::FourierDiagram{S,Nothing},
    stripped_diagram::Diagram{S},
    base_decorated::Vector{Edge{S}},
    base_slots::Vector{NTuple{4,Int}},
    perm_decorated::Vector{Edge{S}},
    perm_slots::Vector{NTuple{4,Int}},
    groups::Vector{UnitRange{Int}},
    group_idx::Int,
    vertex_legs::Vector{Vector{Field{S}}},
    kernel::VertexKernel{F,A},
    O::Int,
    E::Int,
    weighted_coeff::CD,
)::Nothing where {CD<:Number,S<:Statistics,F,A}
    if group_idx > length(groups)
        kinematic, vfs = _evaluate_routed_nonlocal_factors(
            routed, stripped_diagram, perm_decorated, perm_slots, vertex_legs, kernel, O, E
        )
        _push_nonlocal_fourier!(out, routed, weighted_coeff, kinematic, vfs)
        return nothing
    end
    g = groups[group_idx]
    offset = first(g) - 1
    for p in Combinatorics.permutations(1:length(g))
        @inbounds for k in eachindex(p)
            src = offset + p[k]
            dst = offset + k
            perm_decorated[dst] = base_decorated[src]
            perm_slots[dst] = base_slots[src]
        end
        _push_parallel_edge_permutations!(
            out,
            routed,
            stripped_diagram,
            base_decorated,
            base_slots,
            perm_decorated,
            perm_slots,
            groups,
            group_idx + 1,
            vertex_legs,
            kernel,
            O,
            E,
            weighted_coeff,
        )
    end
    return nothing
end

function _route_and_push_nonlocal_pairing!(
    out::NonLocalFourierDiagrams{CD,S},
    contractions_vec::Vector{Contraction{S}},
    edge_local_slots::Vector{Tuple{UInt8,UInt8}},
    vertex_legs::Vector{Vector{Field{S}}},
    kernel::VertexKernel{F,A},
    O::Int,
    E::Int,
    coeff::CD,
)::Nothing where {CD<:Number,S<:Statistics,F,A}
    decorated = Vector{Edge{S}}(undef, E)
    stripped = Vector{Edge{S}}(undef, E)
    slots = Vector{NTuple{4,Int}}(undef, E)
    @inbounds for i in 1:E
        c = contractions_vec[i]
        edge = Edge(c)
        decorated[i] = edge
        stripped[i] = _without_derivatives(edge)
        p_out, p_in = positions(c)
        v_out = is_bulk(p_out) ? Int(index(p_out)) : 0
        v_in = is_bulk(p_in) ? Int(index(p_in)) : 0
        su, sb = edge_local_slots[i]
        slots[i] = (v_out, Int(su), v_in, Int(sb))
    end

    graph_positions = canonicalization_positions(stripped)
    physical_permutation, _, _, _ = canonicalization_permutations(stripped, graph_positions)
    mapping = make_permutation_dict(physical_permutation, graph_positions, stripped)

    @inbounds for i in 1:E
        decorated[i] = _relabel_fourier_edge(decorated[i], mapping)
        stripped[i] = _relabel_fourier_edge(stripped[i], mapping)
    end
    _sort_fourier_source_with_slots!(stripped, decorated, slots)

    stripped_diagram = Diagram(stripped, canonical_topology(stripped))
    routed = _routing_only_fourier_diagram(stripped_diagram)

    # Identical parallel stripped edges share the exact same propagator integrand; averaging
    # over their permutations keeps momentum-space contributions canonical and independent of
    # arbitrary internal port numbering.
    groups = UnitRange{Int}[]
    n_perms = 1
    i = 1
    while i <= E
        j = i
        while j < E && isequal(stripped[j + 1], stripped[i])
            j += 1
        end
        if j > i
            push!(groups, i:j)
            n_perms *= factorial(j - i + 1)
        end
        i = j + 1
    end

    if isempty(groups)
        kinematic, vfs = _evaluate_routed_nonlocal_factors(
            routed, stripped_diagram, decorated, slots, vertex_legs, kernel, O, E
        )
        _push_nonlocal_fourier!(out, routed, coeff, kinematic, vfs)
    else
        weighted_coeff = _simplify(coeff / convert(CD, n_perms))
        _push_parallel_edge_permutations!(
            out,
            routed,
            stripped_diagram,
            decorated,
            slots,
            copy(decorated),
            copy(slots),
            groups,
            1,
            vertex_legs,
            kernel,
            O,
            E,
            weighted_coeff,
        )
    end
    return nothing
end

function _nonlocal_should_regularise(L::NonLocalVertex)
    for term in L.terms, f in term.legs
        regularisation(f) === Regularisation.Zero || return true
    end
    return false
end

function _contract_nonlocal_component!(
    out::NonLocalFourierDiagrams{CD,S},
    ext_out::Field{S},
    ext_in::Field{S},
    ext_coeff::Number,
    L::NonLocalVertex{C,S,F,A},
    O::Int,
    E::Int;
    regularise::Bool,
    _set_reg_to_zero::Bool,
) where {CD<:Number,C<:Number,S<:Statistics,F,A}
    base_prefactor = wick_prefactor(CD, O) * convert(CD, im^E) * convert(CD, ext_coeff)
    nterms = length(L.terms)
    nlegs = length(first(L.terms).legs)

    seq = Vector{Field{S}}(undef, O * nlegs + 2)
    seq_slots = Vector{UInt8}(undef, O * nlegs + 2)
    seq[1] = ext_out
    seq[2] = ext_in
    seq_slots[1] = UInt8(0)
    seq_slots[2] = UInt8(0)
    vertex_legs = Vector{Vector{Field{S}}}(undef, O)

    for exponents in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(exponents)
        mult = Combinatorics.multinomial(exponents...)
        term_coeff = convert(CD, mult)
        @inbounds for v in 1:O
            term = L.terms[idxs[v]]
            term_coeff *= convert(CD, term.coefficient)
            vertex_legs[v] = term.legs
            bulk_pos = Bulk(v)
            base_idx = 2 + (v - 1) * nlegs
            for s in 1:nlegs
                seq[base_idx + s] = term.legs[s](bulk_pos)
                seq_slots[base_idx + s] = UInt8(s)
            end
        end
        iszero(term_coeff) && continue
        term_prefactor = base_prefactor * term_coeff

        u_indices = Int[]
        b_indices = Int[]
        sizehint!(u_indices, E)
        sizehint!(b_indices, E)
        for i in eachindex(seq)
            if is_unbarred(seq[i])
                push!(u_indices, i)
            else
                push!(b_indices, i)
            end
        end
        (length(u_indices) == E && length(b_indices) == E) || continue

        ref_order = Vector{Int}(undef, 2E)
        copyto!(ref_order, 1, u_indices, 1, E)
        copyto!(ref_order, E + 1, b_indices, 1, E)
        init_sign = _sequence_pairing_sign(S, seq, ref_order)

        destroys = Field{S}[seq[i] for i in u_indices]
        destroy_slots = UInt8[seq_slots[i] for i in u_indices]
        rev_b = reverse(b_indices)
        creates = Field{S}[seq[i] for i in rev_b]
        create_slots = UInt8[seq_slots[i] for i in rev_b]

        problem, lookup, transport = _gc_build_slot_wick_problem(
            destroys,
            creates,
            destroy_slots,
            create_slots,
            E;
            regularise,
            _set_reg_to_zero,
            causal_pruning=true,
            skip_external_pair=true,
        )
        completions, _ = generation_statistics(problem, AnyConnectivity, transport)
        for completion in completions
            iszero(completion.weight) && continue
            contractions_vec, edge_local_slots = _gc_completion_slot_contractions(
                completion.port_edges, lookup, E
            )
            passes_wick_filters(contractions_vec) || continue
            coeff = _simplify(term_prefactor * (Int(init_sign) * Int(completion.weight)))
            _route_and_push_nonlocal_pairing!(
                out,
                contractions_vec,
                edge_local_slots,
                vertex_legs,
                L.kernel,
                O,
                E,
                coeff,
            )
        end
    end
    return out
end

function _external_endpoints(ext_mul::QMul{C,S}) where {C<:Number,S<:Statistics}
    length(ext_mul.args_nc) == 2 ||
        throw(ArgumentError("expected a two-field external product"))
    f1, f2 = ext_mul.args_nc[1], ext_mul.args_nc[2]
    if is_unbarred(f1) && is_barred(f2)
        return f1, f2, ext_mul.arg_c
    elseif is_unbarred(f2) && is_barred(f1)
        sign = exchange_sign(S, f1, f2)
        return f2, f1, sign == 1 ? ext_mul.arg_c : -ext_mul.arg_c
    else
        throw(
            ArgumentError("external product must contain one unbarred and one barred field")
        )
    end
end

"""
    fourier_dressed_propagator(L::NonLocalVertex, order::Int[, edges::Int]; target=nothing, preserve_regularisation=true)
    fourier_dressed_propagator(L::NonLocalVertex, ::Val{O}, ::Val{E}; target=nothing, preserve_regularisation=true)
    fourier_dressed_propagator(L::NonLocalVertex, ::Val{E}; target=nothing, preserve_regularisation=true)
    fourier_dressed_propagator(L::NonLocalVertex; target=nothing, preserve_regularisation=true)

Compute the order-`O` Fourier-space dressed propagator for a [`NonLocalVertex`](@ref),
retaining exact routed momentum arguments in each diagram's canonically ordered
`Vector{VertexFactor}` alongside derivative kinematics. Pass `SelfEnergy(GF)` to
amputate external legs and retain only 1PI contributions.

The two-argument `Val{E}` and one-argument forms default to first order (`order = 1`),
whereas `fourier_dressed_propagator(L, order::Int)` takes perturbation order. Equal-time
`advanced_to_retarded` simplification is intentionally not applied, matching
`DressedPropagator(...; simplify=false)`, while causal loop filtering treats each bulk vertex
as an instantaneous spatial interaction `V(x - y) δ(t_x - t_y)`.
"""
function fourier_dressed_propagator(
    L::NonLocalVertex{C,S,F,A},
    O::Int,
    E::Int;
    target=nothing,
    preserve_regularisation::Bool=true,
) where {C<:Number,S<:Statistics,F,A}
    O >= 1 || throw(ArgumentError("perturbation order must be a positive Int"))
    expected_E = number_of_propagators(L) * O + 1
    expected_E == E || throw(
        ArgumentError(
            "edge count $E does not match expected propagator count $expected_E for order $O",
        ),
    )
    f1, f2 = _nonlocal_propagator_fields(L, target)
    selected_target = field_family(f1)
    keldysh_ext, retarded_ext, advanced_ext = propagator_external_products(S, f1, f2)

    CD = diagram_coefficient_type(C)
    regularise = _nonlocal_should_regularise(L)
    _set_reg_to_zero = !preserve_regularisation

    keldysh = NonLocalFourierDiagrams{CD,S}()
    retarded = NonLocalFourierDiagrams{CD,S}()
    advanced = NonLocalFourierDiagrams{CD,S}()

    for (dest, ext_mul) in
        ((keldysh, keldysh_ext), (retarded, retarded_ext), (advanced, advanced_ext))
        ext_out, ext_in, ext_coeff = _external_endpoints(ext_mul)
        _contract_nonlocal_component!(
            dest, ext_out, ext_in, ext_coeff, L, O, E; regularise, _set_reg_to_zero
        )
    end

    return DressedPropagator(
        keldysh, retarded, advanced, O, L.parameter^O, selected_target, L.kernel
    )
end

function fourier_dressed_propagator(
    L::NonLocalVertex, O::Int; target=nothing, preserve_regularisation::Bool=true
)
    return fourier_dressed_propagator(
        L, O, number_of_propagators(L) * O + 1; target, preserve_regularisation
    )
end

function fourier_dressed_propagator(
    L::NonLocalVertex,
    ::Val{O},
    ::Val{E};
    target=nothing,
    preserve_regularisation::Bool=true,
) where {O,E}
    return fourier_dressed_propagator(L, Int(O), Int(E); target, preserve_regularisation)
end

function fourier_dressed_propagator(
    L::NonLocalVertex, ::Val{E}; target=nothing, preserve_regularisation::Bool=true
) where {E}
    return fourier_dressed_propagator(L, 1, Int(E); target, preserve_regularisation)
end

function fourier_dressed_propagator(
    L::NonLocalVertex; target=nothing, preserve_regularisation::Bool=true
)
    return fourier_dressed_propagator(L, 1; target, preserve_regularisation)
end

function _construct_nonlocal_fourier_self_energy!(
    self_energy::SmallCollections.SmallDict, diagrams::NonLocalFourierDiagrams{C,S}
) where {C<:Number,S<:Statistics}
    for (graph, contributions) in diagrams
        coordinate_edges = contractions(graph.coordinate)
        is_irreducible(coordinate_edges) || continue

        out_t, in_t = _external_propagator_types(coordinate_edges)
        if is_keldysh(out_t) && is_keldysh(in_t)
            continue
        end

        component = self_energy_type(S, out_t, in_t)
        amputated = _amputate_fourier_graph(graph)
        for contribution in contributions
            _push_nonlocal_fourier!(
                self_energy[component],
                amputated,
                contribution.coefficient,
                contribution.kinematic,
                contribution.vertex_factors,
            )
        end
    end
    return self_energy
end

function SelfEnergy(
    G::NonLocalFourierDressedPropagator{C,S,F,A}
) where {C<:Number,S<:Statistics,F,A}
    D = NonLocalFourierDiagrams{C,S}
    self_energy = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    _construct_nonlocal_fourier_self_energy!(self_energy, G.keldysh)
    return SelfEnergy(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        G.order,
        G.parameter,
        G.target,
        vertex_kernel(G),
    )
end

############################################################
#  Numeric Evaluation of Vertex Factors & Contributions
############################################################

"""
    evaluate_vertex_factor(kernel::VertexKernel, vf::VertexFactor, basis_momenta)

Evaluate `kernel` on the routed momentum arguments stored in `vf` at numeric
`basis_momenta`.
"""
function evaluate_vertex_factor(
    kernel::VertexKernel{F,Val{:transfer}}, vf::VertexFactor, basis_momenta
) where {F}
    kernel.evaluator === nothing && throw(
        ArgumentError("VertexKernel $(kernel.name) has no numeric evaluator attached")
    )
    length(vf.arguments) == 1 ||
        throw(ArgumentError("transfer VertexKernel expects exactly one momentum argument"))
    q = evaluate_linear_momentum(vf.arguments[1], basis_momenta)
    return kernel.evaluator(q)
end

function evaluate_vertex_factor(
    kernel::VertexKernel{F,Val{:vector}}, vf::VertexFactor, basis_momenta
) where {F}
    kernel.evaluator === nothing && throw(
        ArgumentError("VertexKernel $(kernel.name) has no numeric evaluator attached")
    )
    evaluated = [evaluate_linear_momentum(arg, basis_momenta) for arg in vf.arguments]
    return kernel.evaluator(evaluated)
end

function evaluate_vertex_factor(
    kernel::VertexKernel{F,Val{N}}, vf::VertexFactor, basis_momenta
) where {F,N}
    kernel.evaluator === nothing && throw(
        ArgumentError("VertexKernel $(kernel.name) has no numeric evaluator attached")
    )
    length(vf.arguments) == N ||
        throw(ArgumentError("VertexKernel $(kernel.name) expects $N momentum arguments"))
    evaluated = ntuple(
        i -> evaluate_linear_momentum(vf.arguments[i], basis_momenta), Val(N)
    )
    return kernel.evaluator(evaluated...)
end

@inline function _evaluate_vertex_factors(
    kernel::VertexKernel, vfs::Vector{VertexFactor}, basis_momenta
)
    isempty(vfs) && throw(ArgumentError("expected at least one vertex factor"))
    acc = evaluate_vertex_factor(kernel, vfs[1], basis_momenta)
    for i in 2:length(vfs)
        acc = acc * evaluate_vertex_factor(kernel, vfs[i], basis_momenta)
    end
    return acc
end

"""
    evaluate_nonlocal_contribution(kernel::VertexKernel, contribution::NonLocalFourierContribution, basis_momenta; vertex_momenta=basis_momenta)

Evaluate the full scalar weight of one [`NonLocalFourierContribution`](@ref):
`contribution.coefficient * evaluate_kinematic_factor(contribution.kinematic, basis_momenta) * prod(evaluate_vertex_factor(kernel, vf, vertex_momenta) for vf in vertex_factors(contribution))`.

When `contribution.kinematic` is the constant identity (no derivatives), `basis_momenta`
may be scalar, tuple, vector, or named-tuple momenta matching `vertex_momenta`.
"""
function evaluate_nonlocal_contribution(
    kernel::VertexKernel,
    contribution::NonLocalFourierContribution,
    basis_momenta;
    vertex_momenta=basis_momenta,
)
    k_val = evaluate_kinematic_factor(contribution.kinematic, basis_momenta)
    v_val = _evaluate_vertex_factors(kernel, contribution.vertex_factors, vertex_momenta)
    return contribution.coefficient * k_val * v_val
end

function DressedPropagator(
    L::NonLocalVertex,
    order::Int,
    edges::Int;
    target=nothing,
    preserve_regularisation::Bool=true,
)
    return fourier_dressed_propagator(L, order, edges; target, preserve_regularisation)
end

function DressedPropagator(
    L::NonLocalVertex, order::Int; target=nothing, preserve_regularisation::Bool=true
)
    return fourier_dressed_propagator(L, order; target, preserve_regularisation)
end

function DressedPropagator(
    L::NonLocalVertex,
    order::Val{O},
    edges::Val{E};
    target=nothing,
    preserve_regularisation::Bool=true,
) where {O,E}
    return fourier_dressed_propagator(L, order, edges; target, preserve_regularisation)
end

function DressedPropagator(
    L::NonLocalVertex, edges::Val{E}; target=nothing, preserve_regularisation::Bool=true
) where {E}
    return fourier_dressed_propagator(L, edges; target, preserve_regularisation)
end

function DressedPropagator(
    L::NonLocalVertex; target=nothing, preserve_regularisation::Bool=true
)
    return fourier_dressed_propagator(L; target, preserve_regularisation)
end
