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

function VertexKernel(
    name::Symbol, evaluator::F=nothing; symmetric::Bool=false
) where {F}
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

Construct a momentum-transfer [`VertexKernel`](@ref) representing a two-body potential
`V(q)`, where `q` is the net momentum transferred out of `transfer_slots` under the package
Fourier convention `G(x_out - x_in) = ∫ e^{+i p (x_out - x_in)} G(p)` and
`V(x - y) = ∫ e^{+i q (x - y)} V(q)` (giving `+p_j` for barred legs and `-p_j` for unbarred
legs).

When `symmetric=true`, `q` and `-q` are canonicalized to the same sign representative so
exchange contractions with `V(k - q)` and `V(q - k)` combine automatically.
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
    all(>(0), slots) ||
        throw(ArgumentError("transfer_slots indices must be positive"))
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

"""
    VertexFactor(kernel_name::Symbol, arguments::Vector{LinearMomentum})

Exact routed momentum arguments entering one non-local vertex kernel in a Fourier diagram.
For a momentum-transfer kernel `V(q)`, `arguments` has length 1 (`[q]`). For a general
`n`-leg kernel `V(p_1, ..., p_n)`, `arguments` has length `n` in vertex slot order.
"""
struct VertexFactor
    kernel_name::Symbol
    arguments::Vector{LinearMomentum}
end

"""
    vertex_arguments(vf::VertexFactor)
    vertex_arguments(c::NonLocalFourierContribution{C,1})

Return the exact routed `LinearMomentum` arguments of a `VertexFactor` (or of the sole
vertex factor in a first-order `NonLocalFourierContribution`).
"""
vertex_arguments(vf::VertexFactor) = vf.arguments

Base.length(vf::VertexFactor) = length(vf.arguments)
Base.getindex(vf::VertexFactor, i::Int) = vf.arguments[i]
Base.iterate(vf::VertexFactor) = iterate(vf.arguments)
Base.iterate(vf::VertexFactor, state) = iterate(vf.arguments, state)
Base.eltype(::Type{VertexFactor}) = LinearMomentum
Base.IteratorSize(::Type{VertexFactor}) = Base.HasLength()

function Base.isequal(a::VertexFactor, b::VertexFactor)
    return a.kernel_name === b.kernel_name && isequal(a.arguments, b.arguments)
end
Base.:(==)(a::VertexFactor, b::VertexFactor) = isequal(a, b)
function Base.hash(vf::VertexFactor, h::UInt)
    return hash(VertexFactor, hash(vf.arguments, hash(vf.kernel_name, h)))
end

"""One ordered field monomial in a non-local interaction vertex."""
struct NonLocalTerm{C<:Number,S<:Statistics}
    coefficient::C
    legs::Vector{Field{S}}
end

function Base.isequal(a::NonLocalTerm{C1,S}, b::NonLocalTerm{C2,S}) where {C1,C2,S}
    return isequal(a.coefficient, b.coefficient) && isequal(a.legs, b.legs)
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
struct NonLocalVertex{C<:Number,S<:Statistics,F,A}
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
    (nlegs > 0 && iseven(nlegs)) ||
        throw(ArgumentError("each NonLocalVertex term must have a positive even number of legs"))
    for term in terms
        length(term.legs) == nlegs ||
            throw(ArgumentError("all NonLocalVertex terms must have the same number of legs"))
        all(is_bulk, term.legs) ||
            throw(ArgumentError("NonLocalVertex only accepts bulk fields"))
        balanced_orientation(term.legs) ||
            throw(ArgumentError("NonLocalVertex only accepts conserved terms"))
        is_physical(term.legs) ||
            throw(ArgumentError("NonLocalVertex only accepts physical terms"))
    end
    for slot in kernel.transfer_slots
        slot <= nlegs || throw(
            ArgumentError(
                "transfer slot $slot exceeds vertex leg count $nlegs"
            ),
        )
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

function _nonlocal_families(terms::Vector{NonLocalTerm{C,S}}) where {C<:Number,S<:Statistics}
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
    a::NonLocalVertex{C1,S,F1,A1}, b::NonLocalVertex{C2,S,F2,A2}
) where {C1,C2,S,F1,F2,A1,A2}
    return isequal(a.terms, b.terms) &&
           isequal(a.kernel, b.kernel) &&
           isequal(a.families, b.families) &&
           isequal(a.parameter, b.parameter)
end
Base.:(==)(a::NonLocalVertex, b::NonLocalVertex) = isequal(a, b)
function Base.hash(L::NonLocalVertex, h::UInt)
    return hash(
        NonLocalVertex, hash((L.terms, L.kernel, L.families, L.parameter), h)
    )
end

function Base.:+(
    a::NonLocalVertex{C1,S1,F,A}, b::NonLocalVertex{C2,S2,F,A}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics,F,A}
    isequal(a.kernel, b.kernel) ||
        throw(ArgumentError("cannot add NonLocalVertex values with different VertexKernels"))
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

"""
    NonLocalFourierContribution{C<:Number,O}

Numeric coefficient, exact derivative `MomentumPolynomial`, and exact routed
`NTuple{O,VertexFactor}` (canonically sorted across the `O` bulk vertices) attached to one
canonical Fourier graph at perturbation order `O`.
"""
struct NonLocalFourierContribution{C<:Number,O}
    coefficient::C
    kinematic::MomentumPolynomial{ComplexRationals}
    vertex_factors::NTuple{O,VertexFactor}
end

function NonLocalFourierContribution(
    coefficient::C,
    kinematic::MomentumPolynomial{ComplexRationals},
    vf::VertexFactor,
) where {C<:Number}
    return NonLocalFourierContribution{C,1}(coefficient, kinematic, (vf,))
end

function Base.getproperty(c::NonLocalFourierContribution{C,1}, s::Symbol) where {C}
    if s === :vertex_factor
        return getfield(c, :vertex_factors)[1]
    end
    return getfield(c, s)
end

kinematic_factor(c::NonLocalFourierContribution) = c.kinematic

"""
    vertex_factors(c::NonLocalFourierContribution)

Return the canonically ordered `NTuple{O,VertexFactor}` carried by a
[`NonLocalFourierContribution`](@ref) at perturbation order `O`.
"""
vertex_factors(c::NonLocalFourierContribution) = c.vertex_factors

vertex_arguments(c::NonLocalFourierContribution{C,1}) where {C} = c.vertex_factors[1].arguments

function Base.isequal(
    a::NonLocalFourierContribution{C,O}, b::NonLocalFourierContribution{C,O}
) where {C<:Number,O}
    return isequal(a.coefficient, b.coefficient) &&
           isequal(a.kinematic, b.kinematic) &&
           isequal(a.vertex_factors, b.vertex_factors)
end
Base.:(==)(a::NonLocalFourierContribution, b::NonLocalFourierContribution) = isequal(a, b)
function Base.hash(c::NonLocalFourierContribution, h::UInt)
    return hash(
        NonLocalFourierContribution,
        hash(c.vertex_factors, hash(c.kinematic, hash(c.coefficient, h))),
    )
end

"""Collection of exact momentum-space diagrams with non-local vertex factors."""
struct NonLocalFourierDiagrams{C<:Number,S<:Statistics,O,E1,E2}
    diagrams::Dict{FourierDiagram{S,E1,E2,Nothing},Vector{NonLocalFourierContribution{C,O}}}
end

function NonLocalFourierDiagrams{C,S,O,E1,E2}() where {C<:Number,S<:Statistics,O,E1,E2}
    K = FourierDiagram{S,E1,E2,Nothing}
    return NonLocalFourierDiagrams{C,S,O,E1,E2}(
        Dict{K,Vector{NonLocalFourierContribution{C,O}}}()
    )
end

function SmallCollections.default(
    ::Type{NonLocalFourierDiagrams{C,S,O,E1,E2}}
) where {C,S,O,E1,E2}
    return NonLocalFourierDiagrams{C,S,O,E1,E2}()
end

Base.length(c::NonLocalFourierDiagrams) = length(c.diagrams)
Base.isempty(c::NonLocalFourierDiagrams) = isempty(c.diagrams)
Base.iszero(c::NonLocalFourierDiagrams) = isempty(c.diagrams)
Base.iterate(c::NonLocalFourierDiagrams) = iterate(c.diagrams)
Base.iterate(c::NonLocalFourierDiagrams, state) = iterate(c.diagrams, state)
function Base.eltype(::Type{NonLocalFourierDiagrams{C,S,O,E1,E2}}) where {C,S,O,E1,E2}
    return Pair{FourierDiagram{S,E1,E2,Nothing},Vector{NonLocalFourierContribution{C,O}}}
end
function Base.isequal(
    a::NonLocalFourierDiagrams{C,S,O,E1,E2}, b::NonLocalFourierDiagrams{C,S,O,E1,E2}
) where {C,S,O,E1,E2}
    return isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::NonLocalFourierDiagrams, b::NonLocalFourierDiagrams) = isequal(a, b)
Base.hash(c::NonLocalFourierDiagrams, h::UInt) = hash(c.diagrams, h)

function _push_nonlocal_fourier!(
    collection::NonLocalFourierDiagrams{C,S,O,E1,E2},
    graph::FourierDiagram{S,E1,E2,Nothing},
    coefficient::D,
    kinematic::MomentumPolynomial{ComplexRationals},
    vfs::NTuple{O,VertexFactor},
) where {C<:Number,D<:Number,S<:Statistics,O,E1,E2}
    value = _simplify(convert(C, coefficient))
    iszero(value) && return collection

    contributions = get!(collection.diagrams, graph) do
        return NonLocalFourierContribution{C,O}[]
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
            contributions[i] = NonLocalFourierContribution{C,O}(
                combined, kinematic, vfs
            )
        end
        return collection
    end
    push!(contributions, NonLocalFourierContribution{C,O}(value, kinematic, vfs))
    return collection
end

"""Exact Fourier-space dressed propagator with a non-local vertex kernel."""
struct NonLocalFourierDressedPropagator{C<:Number,S<:Statistics,O,E1,E2,F,A}
    keldysh::NonLocalFourierDiagrams{C,S,O,E1,E2}
    retarded::NonLocalFourierDiagrams{C,S,O,E1,E2}
    advanced::NonLocalFourierDiagrams{C,S,O,E1,E2}
    kernel::VertexKernel{F,A}
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(::NonLocalFourierDressedPropagator{C,S,O}) where {C,S,O} = O
statistics(::NonLocalFourierDressedPropagator{C,S}) where {C,S} = S
parameters(G::NonLocalFourierDressedPropagator) = G.parameter
target_family(G::NonLocalFourierDressedPropagator) = G.target
vertex_kernel(G::NonLocalFourierDressedPropagator) = G.kernel
function Base.isequal(
    a::NonLocalFourierDressedPropagator{C,S,O,E1,E2,F1,A1},
    b::NonLocalFourierDressedPropagator{C,S,O,E1,E2,F2,A2},
) where {C,S,O,E1,E2,F1,F2,A1,A2}
    return isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.kernel, b.kernel) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
Base.:(==)(a::NonLocalFourierDressedPropagator, b::NonLocalFourierDressedPropagator) =
    isequal(a, b)
function Base.hash(G::NonLocalFourierDressedPropagator, h::UInt)
    return hash(
        NonLocalFourierDressedPropagator,
        hash((G.keldysh, G.retarded, G.advanced, G.kernel, G.parameter, G.target), h),
    )
end

"""Exact Fourier-space self-energy with a non-local vertex kernel."""
struct NonLocalFourierSelfEnergy{C<:Number,S<:Statistics,O,E1,E2,F,A}
    keldysh::NonLocalFourierDiagrams{C,S,O,E1,E2}
    retarded::NonLocalFourierDiagrams{C,S,O,E1,E2}
    advanced::NonLocalFourierDiagrams{C,S,O,E1,E2}
    kernel::VertexKernel{F,A}
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(::NonLocalFourierSelfEnergy{C,S,O}) where {C,S,O} = O
statistics(::NonLocalFourierSelfEnergy{C,S}) where {C,S} = S
parameters(Σ::NonLocalFourierSelfEnergy) = Σ.parameter
target_family(Σ::NonLocalFourierSelfEnergy) = Σ.target
vertex_kernel(Σ::NonLocalFourierSelfEnergy) = Σ.kernel
function Base.isequal(
    a::NonLocalFourierSelfEnergy{C,S,O,E1,E2,F1,A1},
    b::NonLocalFourierSelfEnergy{C,S,O,E1,E2,F2,A2},
) where {C,S,O,E1,E2,F1,F2,A1,A2}
    return isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.kernel, b.kernel) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
Base.:(==)(a::NonLocalFourierSelfEnergy, b::NonLocalFourierSelfEnergy) = isequal(a, b)
function Base.hash(Σ::NonLocalFourierSelfEnergy, h::UInt)
    return hash(
        NonLocalFourierSelfEnergy,
        hash((Σ.keldysh, Σ.retarded, Σ.advanced, Σ.kernel, Σ.parameter, Σ.target), h),
    )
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
    stripped::Vector{Edge{S}},
    decorated::Vector{Edge{S}},
    slots::Vector{Tuple{Int,Int}},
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
    kernel::VertexKernel{F,A},
    legs::Vector{Field{S}},
    leg_momenta::Vector{LinearMomentum},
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

function _route_nonlocal_pairing(
    contractions_vec::Vector{Contraction{S}},
    slots_vec::Vector{Tuple{Int,Int}},
    vertex_legs::Vector{Vector{Field{S}}},
    kernel::VertexKernel{F,A},
    ::Val{O},
    ::Val{E},
    ::Val{E2},
) where {S<:Statistics,F,A,O,E,E2}
    decorated = Vector{Edge{S}}(undef, E)
    stripped = Vector{Edge{S}}(undef, E)
    slots = copy(slots_vec)
    @inbounds for i in 1:E
        edge = Edge(contractions_vec[i])
        decorated[i] = edge
        stripped[i] = _without_derivatives(edge)
    end

    graph_positions = canonicalization_positions(stripped)
    physical_permutation, _, _, _ = canonicalization_permutations(stripped, graph_positions)
    mapping = make_permutation_dict(physical_permutation, graph_positions, stripped)

    @inbounds for i in 1:E
        decorated[i] = _relabel_fourier_edge(decorated[i], mapping)
        stripped[i] = _relabel_fourier_edge(stripped[i], mapping)
    end
    _sort_fourier_source_with_slots!(stripped, decorated, slots)

    stripped_fixed = FixedVector{E,Edge{S}}(stripped)
    stripped_diagram = Diagram(stripped_fixed, Val(E2))::Diagram{S,E,E2}
    decorated_fixed = FixedVector{E,Edge{S}}(decorated)
    decorated_diagram = Diagram{S,E,E2}(decorated_fixed, topology(stripped_diagram))

    routed = _routing_only_fourier_diagram(stripped_diagram)
    decorated_routed = FourierDiagram{S,E,E2,Nothing}(
        decorated_diagram,
        routed.basis,
        routed.edge_momenta,
        routed.external_count,
        routed.loop_count,
        nothing,
    )
    lowered = lower_fourier_derivatives(decorated_routed)

    nlegs = length(vertex_legs[1])
    leg_momenta = [Vector{LinearMomentum}(undef, nlegs) for _ in 1:O]
    @inbounds for i in 1:E
        u_idx, b_idx = slots[i]
        p = routed.edge_momenta[i]
        if u_idx > 2
            offset = u_idx - 3
            v = offset ÷ nlegs + 1
            s = offset % nlegs + 1
            leg_momenta[v][s] = p
        end
        if b_idx > 2
            offset = b_idx - 3
            v = offset ÷ nlegs + 1
            s = offset % nlegs + 1
            leg_momenta[v][s] = p
        end
    end

    vfs = Vector{VertexFactor}(undef, O)
    @inbounds for v in 1:O
        vfs[v] = _build_vertex_factor(kernel, vertex_legs[v], leg_momenta[v])
    end
    if O > 1
        sort!(vfs; lt=_vertex_factor_isless)
    end
    vf_tuple = ntuple(v -> vfs[v], Val(O))
    return routed, kinematic_factor(lowered), vf_tuple
end

function _nonlocal_should_regularise(L::NonLocalVertex)
    for term in L.terms, f in term.legs
        regularisation(f) === Regularisation.Zero || return true
    end
    return false
end

function _recurse_nonlocal_matching!(
    out::NonLocalFourierDiagrams{CD,S,O,E,E2},
    k::Int,
    u_indices::Vector{Int},
    b_indices::Vector{Int},
    candidates::Vector{Vector{Tuple{Int,Contraction{S}}}},
    chosen_contractions::Vector{Contraction{S}},
    chosen_slots::Vector{Tuple{Int,Int}},
    paired_indices::Vector{Int},
    used::Vector{Bool},
    seq::Vector{Field{S}},
    vertex_legs::Vector{Vector{Field{S}}},
    kernel::VertexKernel{F,A},
    term_prefactor::CD,
    ::Val{O},
    ::Val{E},
    ::Val{E2},
)::Nothing where {CD<:Number,S<:Statistics,F,A,O,E,E2}
    if k > E
        passes_wick_filters(chosen_contractions) || return nothing
        sign = _sequence_pairing_sign(S, seq, paired_indices)
        graph, kinematic, vfs = _route_nonlocal_pairing(
            chosen_contractions, chosen_slots, vertex_legs, kernel, Val(O), Val(E), Val(E2)
        )
        coeff = term_prefactor * sign
        _push_nonlocal_fourier!(out, graph, coeff, kinematic, vfs)
        return nothing
    end
    u_idx = u_indices[k]
    @inbounds for (l, contraction) in candidates[k]
        used[l] && continue
        used[l] = true
        b_idx = b_indices[l]
        chosen_contractions[k] = contraction
        chosen_slots[k] = (u_idx, b_idx)
        paired_indices[2k - 1] = u_idx
        paired_indices[2k] = b_idx
        _recurse_nonlocal_matching!(
            out,
            k + 1,
            u_indices,
            b_indices,
            candidates,
            chosen_contractions,
            chosen_slots,
            paired_indices,
            used,
            seq,
            vertex_legs,
            kernel,
            term_prefactor,
            Val(O),
            Val(E),
            Val(E2),
        )
        used[l] = false
    end
    return nothing
end

function _contract_nonlocal_component!(
    out::NonLocalFourierDiagrams{CD,S,O,E,E2},
    ext_out::Field{S},
    ext_in::Field{S},
    ext_coeff::Number,
    L::NonLocalVertex{C,S,F,A},
    ::Val{O},
    ::Val{E},
    ::Val{E2};
    regularise::Bool,
    _set_reg_to_zero::Bool,
) where {CD<:Number,C<:Number,S<:Statistics,O,E,E2,F,A}
    base_prefactor =
        wick_prefactor(CD, Val(O)) * convert(CD, im^E) * convert(CD, ext_coeff)
    nterms = length(L.terms)
    nlegs = length(first(L.terms).legs)

    seq = Vector{Field{S}}(undef, O * nlegs + 2)
    seq[1] = ext_out
    seq[2] = ext_in
    vertex_legs = Vector{Vector{Field{S}}}(undef, O)
    chosen_contractions = Vector{Contraction{S}}(undef, E)
    chosen_slots = Vector{Tuple{Int,Int}}(undef, E)
    paired_indices = Vector{Int}(undef, 2E)
    used = fill(false, E)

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

        candidates = Vector{Vector{Tuple{Int,Contraction{S}}}}(undef, E)
        for k in 1:E
            u_idx = u_indices[k]
            fu = seq[u_idx]
            cand = Tuple{Int,Contraction{S}}[]
            for l in 1:E
                b_idx = b_indices[l]
                # Skip direct external-to-external contraction.
                (u_idx == 1 && b_idx == 2) && continue
                fb = seq[b_idx]
                potential = Contraction(fu, fb)
                contraction_filter(potential) || continue
                regularise && !regular(potential) && continue
                if regularise && _set_reg_to_zero
                    different_position = !allequal(position.(potential))
                    if different_position || is_keldysh(potential)
                        potential = map(set_reg_to_zero, potential)
                    end
                end
                push!(cand, (l, potential))
            end
            candidates[k] = cand
        end

        fill!(used, false)
        _recurse_nonlocal_matching!(
            out,
            1,
            u_indices,
            b_indices,
            candidates,
            chosen_contractions,
            chosen_slots,
            paired_indices,
            used,
            seq,
            vertex_legs,
            L.kernel,
            term_prefactor,
            Val(O),
            Val(E),
            Val(E2),
        )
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
        throw(ArgumentError("external product must contain one unbarred and one barred field"))
    end
end

"""
    fourier_dressed_propagator(L::NonLocalVertex, ::Val{O}, ::Val{E}; target=nothing, preserve_regularisation=false)
    fourier_dressed_propagator(L::NonLocalVertex, ::Val{E}; target=nothing, preserve_regularisation=false)
    fourier_dressed_propagator(L::NonLocalVertex; target=nothing, preserve_regularisation=false)

Compute the order-`O` Fourier-space dressed propagator for a [`NonLocalVertex`](@ref),
retaining exact routed momentum arguments in each diagram's canonically ordered
`NTuple{O,VertexFactor}` alongside derivative kinematics. Pass `SelfEnergy(GF)` to
amputate external legs and retain only 1PI contributions.

The two-argument and one-argument forms default to first order (`Val(1)`). Equal-time
`advanced_to_retarded` simplification is intentionally not applied, matching
`DressedPropagator(...; simplify=false)`, while causal loop filtering treats each bulk vertex
as an instantaneous spatial interaction `V(x - y) δ(t_x - t_y)`.
"""
function fourier_dressed_propagator(
    L::NonLocalVertex{C,S,F,A},
    ::Val{O},
    ::Val{E};
    target=nothing,
    preserve_regularisation::Bool=false,
) where {C<:Number,S<:Statistics,F,A,O,E}
    O isa Int && O >= 1 || throw(ArgumentError("perturbation order must be a positive Int"))
    expected_E = number_of_propagators(L) * O + 1
    expected_E == E || throw(
        ArgumentError(
            "Val($E) does not match expected propagator count $expected_E for order $O"
        ),
    )
    f1, f2 = _nonlocal_propagator_fields(L, target)
    selected_target = field_family(f1)
    keldysh_ext, retarded_ext, advanced_ext = propagator_external_products(S, f1, f2)

    CD = diagram_coefficient_type(C)
    E2 = max_edges(O)
    regularise = _nonlocal_should_regularise(L)
    _set_reg_to_zero = !preserve_regularisation

    keldysh = NonLocalFourierDiagrams{CD,S,O,E,E2}()
    retarded = NonLocalFourierDiagrams{CD,S,O,E,E2}()
    advanced = NonLocalFourierDiagrams{CD,S,O,E,E2}()

    for (dest, ext_mul) in (
        (keldysh, keldysh_ext), (retarded, retarded_ext), (advanced, advanced_ext)
    )
        ext_out, ext_in, ext_coeff = _external_endpoints(ext_mul)
        _contract_nonlocal_component!(
            dest,
            ext_out,
            ext_in,
            ext_coeff,
            L,
            Val(O),
            Val(E),
            Val(E2);
            regularise,
            _set_reg_to_zero,
        )
    end

    return NonLocalFourierDressedPropagator{CD,S,O,E,E2,F,A}(
        keldysh, retarded, advanced, L.kernel, L.parameter^O, selected_target
    )
end

function fourier_dressed_propagator(
    L::NonLocalVertex, ::Val{E}; target=nothing, preserve_regularisation::Bool=false
) where {E}
    return fourier_dressed_propagator(L, Val(1), Val(E); target, preserve_regularisation)
end

function fourier_dressed_propagator(
    L::NonLocalVertex; target=nothing, preserve_regularisation::Bool=false
)
    return fourier_dressed_propagator(
        L, Val(1), Val(number_of_propagators(L) + 1); target, preserve_regularisation
    )
end

function _construct_nonlocal_fourier_self_energy!(
    self_energy::SmallCollections.SmallDict,
    diagrams::NonLocalFourierDiagrams{C,S,O,E,E2},
    ::Val{SE},
    ::Val{ST},
) where {C<:Number,S<:Statistics,O,E,E2,SE,ST}
    for (graph, contributions) in diagrams
        coordinate_edges = contractions(graph.coordinate)
        is_irreducible(coordinate_edges) || continue

        categories = position_category.(coordinate_edges)
        types = propagator_type.(coordinate_edges)
        external_types = SmallCollections.SmallDict{E,Symbol,PropagatorType.T}(
            category => propagator for (category, propagator) in zip(categories, types)
        )
        if is_keldysh(external_types[:out]) && is_keldysh(external_types[:in])
            continue
        end

        component = self_energy_type(S, external_types)
        amputated = _amputate_fourier_graph(graph, Val(SE), Val(ST))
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
    G::NonLocalFourierDressedPropagator{C,S,O,E1,E2,F,A}
) where {C<:Number,S<:Statistics,O,E1,E2,F,A}
    SE = E1 - 2
    ST = max_edges(O)
    D = NonLocalFourierDiagrams{C,S,O,SE,ST}
    self_energy = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    _construct_nonlocal_fourier_self_energy!(self_energy, G.keldysh, Val(SE), Val(ST))
    return NonLocalFourierSelfEnergy{C,S,O,SE,ST,F,A}(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        G.kernel,
        G.parameter,
        G.target,
    )
end

function _nonlocal_fourier_zero(
    ::Type{NonLocalFourierDiagrams{C,S,O,E1,E2}}
) where {C,S,O,E1,E2}
    return NonLocalFourierDiagrams{C,S,O,E1,E2}()
end

function matrix(
    G::NonLocalFourierDressedPropagator{C,Boson,O,E1,E2}
) where {C<:Number,O,E1,E2}
    D = NonLocalFourierDiagrams{C,Boson,O,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    result[1, 1] = G.keldysh
    result[1, 2] = G.retarded
    result[2, 1] = G.advanced
    result[2, 2] = _nonlocal_fourier_zero(D)
    return result
end

function matrix(
    G::NonLocalFourierDressedPropagator{C,Fermion,O,E1,E2}
) where {C<:Number,O,E1,E2}
    D = NonLocalFourierDiagrams{C,Fermion,O,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    result[1, 1] = G.retarded
    result[1, 2] = G.keldysh
    result[2, 1] = _nonlocal_fourier_zero(D)
    result[2, 2] = G.advanced
    return result
end

function matrix(
    G::NonLocalFourierDressedPropagator{C,Mixed,O,E1,E2}
) where {C<:Number,O,E1,E2}
    D = NonLocalFourierDiagrams{C,Mixed,O,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    if is_bosonic(G.target)
        result[1, 1] = G.keldysh
        result[1, 2] = G.retarded
        result[2, 1] = G.advanced
        result[2, 2] = _nonlocal_fourier_zero(D)
    else
        result[1, 1] = G.retarded
        result[1, 2] = G.keldysh
        result[2, 1] = _nonlocal_fourier_zero(D)
        result[2, 2] = G.advanced
    end
    return result
end

function matrix(Σ::NonLocalFourierSelfEnergy{C,Boson,O,E1,E2}) where {C<:Number,O,E1,E2}
    D = NonLocalFourierDiagrams{C,Boson,O,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    result[1, 1] = _nonlocal_fourier_zero(D)
    result[1, 2] = Σ.advanced
    result[2, 1] = Σ.retarded
    result[2, 2] = Σ.keldysh
    return result
end

function matrix(Σ::NonLocalFourierSelfEnergy{C,Fermion,O,E1,E2}) where {C<:Number,O,E1,E2}
    D = NonLocalFourierDiagrams{C,Fermion,O,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    result[1, 1] = Σ.retarded
    result[1, 2] = Σ.keldysh
    result[2, 1] = _nonlocal_fourier_zero(D)
    result[2, 2] = Σ.advanced
    return result
end

function matrix(Σ::NonLocalFourierSelfEnergy{C,Mixed,O,E1,E2}) where {C<:Number,O,E1,E2}
    D = NonLocalFourierDiagrams{C,Mixed,O,E1,E2}
    result = Matrix{D}(undef, 2, 2)
    if is_bosonic(Σ.target)
        result[1, 1] = _nonlocal_fourier_zero(D)
        result[1, 2] = Σ.advanced
        result[2, 1] = Σ.retarded
        result[2, 2] = Σ.keldysh
    else
        result[1, 1] = Σ.retarded
        result[1, 2] = Σ.keldysh
        result[2, 1] = _nonlocal_fourier_zero(D)
        result[2, 2] = Σ.advanced
    end
    return result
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
    kernel.evaluator === nothing &&
        throw(ArgumentError("VertexKernel $(kernel.name) has no numeric evaluator attached"))
    length(vf.arguments) == 1 ||
        throw(ArgumentError("transfer VertexKernel expects exactly one momentum argument"))
    q = evaluate_linear_momentum(vf.arguments[1], basis_momenta)
    return kernel.evaluator(q)
end

function evaluate_vertex_factor(
    kernel::VertexKernel{F,Val{:vector}}, vf::VertexFactor, basis_momenta
) where {F}
    kernel.evaluator === nothing &&
        throw(ArgumentError("VertexKernel $(kernel.name) has no numeric evaluator attached"))
    evaluated = [evaluate_linear_momentum(arg, basis_momenta) for arg in vf.arguments]
    return kernel.evaluator(evaluated)
end

function evaluate_vertex_factor(
    kernel::VertexKernel{F,Val{N}}, vf::VertexFactor, basis_momenta
) where {F,N}
    kernel.evaluator === nothing &&
        throw(ArgumentError("VertexKernel $(kernel.name) has no numeric evaluator attached"))
    length(vf.arguments) == N ||
        throw(ArgumentError("VertexKernel $(kernel.name) expects $N momentum arguments"))
    evaluated = ntuple(
        i -> evaluate_linear_momentum(vf.arguments[i], basis_momenta), Val(N)
    )
    return kernel.evaluator(evaluated...)
end

@inline function _evaluate_vertex_factors(
    kernel::VertexKernel, vfs::NTuple{1,VertexFactor}, basis_momenta
)
    return evaluate_vertex_factor(kernel, vfs[1], basis_momenta)
end

@inline function _evaluate_vertex_factors(
    kernel::VertexKernel, vfs::NTuple{O,VertexFactor}, basis_momenta
) where {O}
    vals = map(vf -> evaluate_vertex_factor(kernel, vf, basis_momenta), vfs)
    return prod(vals)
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
