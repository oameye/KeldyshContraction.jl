"""
Exact change of dummy loop-momentum coordinates in one routed momentum basis.

The stored matrix has the convention `p_old = T * p_new` for basis variables, so a routed
linear momentum with row coefficient vector `c` transforms as `c -> c*T`. The physical external
momentum row is fixed. The loop block must be an integer unimodular matrix; loop rows may also
contain an exact integer shift by the external momentum.
"""
struct LoopMomentumTransform
    matrix::Matrix{MomentumCoefficient}
    external_index::Int16

    function LoopMomentumTransform(
        matrix::Matrix{MomentumCoefficient}, external_index::Int16
    )
        size(matrix, 1) == size(matrix, 2) ||
            throw(DimensionMismatch("loop-momentum transform must be square"))
        n = size(matrix, 1)
        ext = Int(external_index)
        1 <= ext <= n || throw(BoundsError(matrix, ext))
        all(value -> denominator(value) == 1, matrix) ||
            throw(ArgumentError("loop-momentum transform entries must be integers"))

        for j in 1:n
            expected = j == ext ? 1 // 1 : 0 // 1
            matrix[ext, j] == expected || throw(
                ArgumentError("external momentum must be fixed by the loop transform")
            )
        end

        loop_indices = Int[i for i in 1:n if i != ext]
        nloop = length(loop_indices)
        determinant = if nloop == 0
            one(MomentumCoefficient)
        elseif nloop == 1
            i1 = loop_indices[1]
            matrix[i1, i1]
        elseif nloop == 2
            i1, i2 = loop_indices[1], loop_indices[2]
            matrix[i1, i1] * matrix[i2, i2] - matrix[i1, i2] * matrix[i2, i1]
        else
            LinearAlgebra.det(matrix[loop_indices, loop_indices])
        end
        abs(determinant) == 1 ||
            throw(ArgumentError("loop block must be integer unimodular (det = ±1)"))

        return new(copy(matrix), external_index)
    end
end

function LoopMomentumTransform(matrix::AbstractMatrix, external_index::Integer)
    size(matrix, 1) == size(matrix, 2) ||
        throw(DimensionMismatch("loop-momentum transform must be square"))
    n = size(matrix, 1)
    1 <= external_index <= n || throw(BoundsError(matrix, external_index))
    external_index <= typemax(Int16) || throw(
        ArgumentError("loop-momentum basis is too large for the transform index type")
    )

    owned = Matrix{MomentumCoefficient}(undef, n, n)
    for index in eachindex(matrix)
        value = matrix[index]
        (value isa Integer || value isa Rational) || throw(
            ArgumentError("loop-momentum transforms require exact integer/rational data"),
        )
        owned[index] = convert(MomentumCoefficient, value)
    end
    return LoopMomentumTransform(owned, convert(Int16, external_index))
end

loop_transform_matrix(transform::LoopMomentumTransform) = copy(transform.matrix)
external_momentum_index(transform::LoopMomentumTransform) = Int(transform.external_index)

function _external_basis_index(basis::MomentumBasis, external::MomentumVariable)
    matches = Int[i for (i, variable) in enumerate(basis) if variable == external]
    length(matches) == 1 || throw(
        ArgumentError("external momentum must occur exactly once in the momentum basis")
    )
    return only(matches)
end

function _loop_basis_indices(basis::MomentumBasis, external::MomentumVariable)
    external_index = _external_basis_index(basis, external)
    return Int[i for i in eachindex(basis.variables) if i != external_index]
end

"""
Construct an exact loop signed-permutation / external-shift transform.

`permutation[i]` gives the new loop-coordinate slot used by old loop slot `i`. `signs[i]` is
`±1`, and `external_shifts[i]` adds that integer multiple of the fixed external momentum to the
old loop coordinate. The resulting transform is validated through the general unimodular
constructor.
"""
function loop_permutation_transform(
    basis::MomentumBasis,
    external::MomentumVariable,
    permutation::AbstractVector{<:Integer},
    signs::AbstractVector{<:Integer},
    external_shifts::AbstractVector{<:Integer},
)
    external_index = _external_basis_index(basis, external)
    loop_indices = _loop_basis_indices(basis, external)
    nloops = length(loop_indices)
    length(permutation) == nloops ||
        throw(DimensionMismatch("loop permutation has the wrong size"))
    length(signs) == nloops || throw(DimensionMismatch("loop signs have the wrong size"))
    length(external_shifts) == nloops ||
        throw(DimensionMismatch("loop external shifts have the wrong size"))

    sorted_permutation = stable_sort!(Int[convert(Int, value) for value in permutation])
    sorted_permutation == collect(1:nloops) ||
        throw(ArgumentError("loop permutation must contain each loop slot exactly once"))
    all(sign -> sign == 1 || sign == -1, signs) ||
        throw(ArgumentError("loop permutation signs must be ±1"))

    matrix = zeros(MomentumCoefficient, length(basis), length(basis))
    for i in 1:length(basis)
        matrix[i, i] = 1 // 1
    end
    for (slot, old_index) in enumerate(loop_indices)
        for new_index in loop_indices
            matrix[old_index, new_index] = 0 // 1
        end
        matrix[old_index, loop_indices[Int(permutation[slot])]] = Int(signs[slot]) // 1
        matrix[old_index, external_index] = Int(external_shifts[slot]) // 1
    end
    return LoopMomentumTransform(matrix, external_index)
end

function loop_permutation_transform(
    basis::MomentumBasis, external::MomentumVariable, permutation::AbstractVector{<:Integer}
)
    nloops = length(basis) - 1
    return loop_permutation_transform(
        basis, external, permutation, ones(Int8, nloops), zeros(Int, nloops)
    )
end

"""Apply an exact loop-coordinate transform to a routed linear momentum."""
function transform_loop_momenta(
    momentum::LinearMomentum, transform::LoopMomentumTransform
)::LinearMomentum
    n = size(transform.matrix, 1)
    length(momentum) == n ||
        throw(DimensionMismatch("momentum and loop transform use different basis sizes"))
    coefficients = zeros(MomentumCoefficient, n)
    @inbounds for j in 1:n
        value = zero(MomentumCoefficient)
        for i in 1:n
            value += momentum[i] * transform.matrix[i, j]
        end
        coefficients[j] = value
    end
    return LinearMomentum(coefficients)
end

function transform_loop_momenta(
    atom::ModeAtom{S,Tag}, transform::LoopMomentumTransform
) where {S<:Statistics,Tag}
    return ModeAtom{S,Tag}(atom.family, transform_loop_momenta(atom.momentum, transform))
end

function transform_loop_momenta(
    monomial::OccupationMonomial{S}, transform::LoopMomentumTransform
) where {S<:Statistics}
    return OccupationMonomial(
        OccupationAtom{S}[transform_loop_momenta(atom, transform) for atom in monomial]
    )
end

function transform_loop_momenta(
    polynomial::OccupationPolynomial{C,S}, transform::LoopMomentumTransform
) where {C<:Number,S<:Statistics}
    terms = Pair{OccupationMonomial{S},C}[
        transform_loop_momenta(monomial, transform) => coefficient for
        (monomial, coefficient) in polynomial
    ]
    return OccupationPolynomial{C,S}(terms)
end

function transform_loop_momenta(
    component::MomentumComponent, transform::LoopMomentumTransform
)
    return MomentumComponent(
        transform_loop_momenta(component.momentum, transform), component.axis
    )
end

function transform_loop_momenta(
    monomial::MomentumMonomial, transform::LoopMomentumTransform
)
    return MomentumMonomial(
        MomentumComponent[
            transform_loop_momenta(component, transform) for component in monomial
        ],
    )
end

function transform_loop_momenta(
    polynomial::MomentumPolynomial{C}, transform::LoopMomentumTransform
) where {C<:Number}
    D = promote_type(C, MomentumCoefficient)
    terms = Pair{MomentumMonomial,D}[]
    sizehint!(terms, length(polynomial))
    for (monomial, coefficient) in polynomial
        transformed = transform_loop_momenta(monomial, transform)
        normalized, factor, nonzero = _projective_kinematic_monomial(transformed)
        nonzero || continue
        push!(terms, normalized => convert(D, coefficient) * convert(D, factor))
    end
    return MomentumPolynomial{D}(terms)
end

function transform_loop_momenta(
    form::EnergyForm{S}, transform::LoopMomentumTransform
) where {S<:Statistics}
    energy_basis_size(form) == size(transform.matrix, 1) ||
        throw(DimensionMismatch("energy form and loop transform use different basis sizes"))
    terms = Pair{DispersionAtom{S},EnergyCoefficient}[
        transform_loop_momenta(atom, transform) => coefficient for
        (atom, coefficient) in form
    ]
    return EnergyForm(energy_basis_size(form), terms)
end

function _transform_frequency_support(
    support::FrequencySupport{S}, transform::LoopMomentumTransform
) where {S<:Statistics}
    shells = EnergyShell{S}[]
    principal_values = PrincipalValueSupport{S}[]
    factor = one(MomentumCoefficient)
    sizehint!(shells, length(support.shells))
    sizehint!(principal_values, length(support.principal_values))

    for shell in support.shells
        transformed, shell_factor = energy_shell(
            transform_loop_momenta(shell.energy, transform)
        )
        push!(shells, transformed)
        factor *= shell_factor
    end
    for principal_value in support.principal_values
        transformed, pv_factor = principal_value_support(
            transform_loop_momenta(principal_value.energy, transform)
        )
        push!(principal_values, transformed)
        factor *= pv_factor
    end
    return FrequencySupport(shells, principal_values), factor
end

"""Canonical regular phase-space sector after the physical loop-coordinate quotient."""
const CollisionKernelSector{S} = PhaseSpaceSector{S,FrequencySupport{S},:kernel}
function CollisionKernelSector(
    parameter::ParameterMonomial,
    basis::MomentumBasis,
    external_momentum::MomentumVariable,
    kinematic::MomentumPolynomial{ComplexRationals},
    support::FrequencySupport{S},
) where {S<:Statistics}
    return CollisionKernelSector{S}(parameter, basis, external_momentum, kinematic, support)
end

function _transform_kernel_sector(
    sector::ReducedCollisionSector{S}, transform::LoopMomentumTransform
) where {S<:Statistics}
    support, factor = _transform_frequency_support(frequency_support(sector), transform)
    transformed = CollisionKernelSector{S}(
        parameters(sector),
        momentum_basis(sector),
        external_wigner_momentum(sector),
        transform_loop_momenta(kinematic_factor(sector), transform),
        support,
    )
    return transformed, factor
end

struct _LoopGraphColor
    kind::UInt8
    name::Symbol
    indices::NTuple{4,Int16}
    statistics_tag::UInt8
    self_conjugate::Bool
    axis::Symbol
    a::MomentumCoefficient
    b::MomentumCoefficient
end

const _LOOP_COLOR_NONE = :__loop_none__
const _LOOP_COLOR_NO_INDICES = ntuple(_ -> typemin(Int16), 4)

function Base.isequal(a::_LoopGraphColor, b::_LoopGraphColor)
    return a.kind == b.kind &&
           a.name === b.name &&
           a.indices == b.indices &&
           a.statistics_tag == b.statistics_tag &&
           a.self_conjugate == b.self_conjugate &&
           a.axis === b.axis &&
           a.a == b.a &&
           a.b == b.b
end
Base.:(==)(a::_LoopGraphColor, b::_LoopGraphColor) = isequal(a, b)
function Base.hash(color::_LoopGraphColor, h::UInt)
    h = hash(color.kind, h)
    h = hash(color.name, h)
    h = hash(color.indices, h)
    h = hash(color.statistics_tag, h)
    h = hash(color.self_conjugate, h)
    h = hash(color.axis, h)
    h = hash(color.a, h)
    return hash(color.b, h)
end
function Base.isless(a::_LoopGraphColor, b::_LoopGraphColor)
    a.kind == b.kind || return a.kind < b.kind
    a.name === b.name || return isless(a.name, b.name)
    a.indices == b.indices || return a.indices < b.indices
    a.statistics_tag == b.statistics_tag || return a.statistics_tag < b.statistics_tag
    a.self_conjugate == b.self_conjugate || return a.self_conjugate < b.self_conjugate
    a.axis === b.axis || return isless(a.axis, b.axis)
    a.a == b.a || return a.a < b.a
    return a.b < b.b
end

function _loop_graph_color(kind::Integer)
    return _LoopGraphColor(
        UInt8(kind),
        _LOOP_COLOR_NONE,
        _LOOP_COLOR_NO_INDICES,
        UInt8(0),
        false,
        _LOOP_COLOR_NONE,
        0 // 1,
        0 // 1,
    )
end

function _loop_family_color(
    kind::Integer,
    family::FieldFamily,
    a::MomentumCoefficient=0 // 1,
    b::MomentumCoefficient=0 // 1,
)
    return _LoopGraphColor(
        UInt8(kind),
        name(family),
        slots(field_indices(family)),
        UInt8(field_statistics(family)),
        is_self_conjugate(family),
        _LOOP_COLOR_NONE,
        a,
        b,
    )
end

function _loop_axis_color(kind::Integer, axis::Symbol, a::MomentumCoefficient=0 // 1)
    return _LoopGraphColor(
        UInt8(kind),
        _LOOP_COLOR_NONE,
        _LOOP_COLOR_NO_INDICES,
        UInt8(0),
        false,
        axis,
        a,
        0 // 1,
    )
end

# Return the primitive integer representative of one routed linear form without
# choosing between L and -L. Magnitudes are graph semantics; the global orientation
# is chosen only by the complete loop-canonicalization witness.
function _primitive_projective_momentum(momentum::LinearMomentum)
    common_denominator = 1
    has_nonzero = false
    for coefficient in momentum.coefficients
        iszero(coefficient) && continue
        has_nonzero = true
        common_denominator = lcm(common_denominator, denominator(coefficient))
    end
    has_nonzero || return zeros(MomentumCoefficient, length(momentum.coefficients))

    integers = Vector{Int}(undef, length(momentum.coefficients))
    divisor = 0
    for index in eachindex(momentum.coefficients)
        coefficient = momentum.coefficients[index]
        value = numerator(coefficient) * (common_denominator ÷ denominator(coefficient))
        integers[index] = value
        iszero(value) || (divisor = gcd(divisor, abs(value)))
    end

    primitive = Vector{MomentumCoefficient}(undef, length(integers))
    for index in eachindex(integers)
        primitive[index] = (integers[index] ÷ divisor) // 1
    end
    return primitive
end

mutable struct _LoopCanonicalGraphBuilder
    colors::Vector{_LoopGraphColor}
    edges::Vector{Tuple{Int,Int}}
end

function _LoopCanonicalGraphBuilder()
    return _LoopCanonicalGraphBuilder(_LoopGraphColor[], Tuple{Int,Int}[])
end

function _add_loop_vertex!(builder::_LoopCanonicalGraphBuilder, color::_LoopGraphColor)
    push!(builder.colors, color)
    return length(builder.colors)
end
function _add_loop_edge!(builder::_LoopCanonicalGraphBuilder, source::Int, target::Int)
    push!(builder.edges, (source, target))
    return builder
end

function _add_loop_momentum_incidence!(
    builder::_LoopCanonicalGraphBuilder,
    occurrence::Int,
    momentum::LinearMomentum,
    loop_indices::Vector{Int},
    positive_vertices::Vector{Int},
    negative_vertices::Vector{Int},
    loop_incidences::Vector{Vector{Tuple{Int,MomentumCoefficient}}},
)
    for (slot, basis_index) in enumerate(loop_indices)
        coefficient = momentum[basis_index]
        iszero(coefficient) && continue
        incidence = _add_loop_vertex!(
            builder,
            _LoopGraphColor(
                UInt8(4),
                _LOOP_COLOR_NONE,
                _LOOP_COLOR_NO_INDICES,
                UInt8(0),
                false,
                _LOOP_COLOR_NONE,
                abs(coefficient),
                0 // 1,
            ),
        )
        _add_loop_edge!(builder, occurrence, incidence)
        push!(loop_incidences[slot], (occurrence, coefficient))
        orientation = coefficient > 0 ? positive_vertices[slot] : negative_vertices[slot]
        _add_loop_edge!(builder, incidence, orientation)
    end
    return builder
end

# Encode a derivative linear form as the unoriented projective line {L,-L}. The two
# local orientation vertices have identical colors; coefficient magnitudes connect
# them to the fixed external orientation or to a dummy loop's two global orientations.
function _add_projective_kinematic_component!(
    builder::_LoopCanonicalGraphBuilder,
    term_vertex::Int,
    component::MomentumComponent,
    external_index::Int,
    loop_indices::Vector{Int},
    positive_vertices::Vector{Int},
    negative_vertices::Vector{Int},
    external_positive::Int,
    external_negative::Int,
)
    component_pair = _add_loop_vertex!(builder, _loop_axis_color(21, component.axis))
    component_positive = _add_loop_vertex!(builder, _loop_graph_color(22))
    component_negative = _add_loop_vertex!(builder, _loop_graph_color(22))
    _add_loop_edge!(builder, term_vertex, component_pair)
    _add_loop_edge!(builder, component_pair, component_positive)
    _add_loop_edge!(builder, component_pair, component_negative)

    primitive = _primitive_projective_momentum(component.momentum)
    for basis_index in eachindex(primitive)
        coefficient = primitive[basis_index]
        iszero(coefficient) && continue
        magnitude = abs(coefficient)

        loop_slot = 0
        if basis_index != external_index
            for (slot, loop_index) in enumerate(loop_indices)
                if basis_index == loop_index
                    loop_slot = slot
                    break
                end
            end
            iszero(loop_slot) &&
                error("projective derivative uses an unknown momentum basis slot")
        end

        for local_sign in (1, -1)
            incidence = _add_loop_vertex!(
                builder, _loop_axis_color(23, :projective_component_coefficient, magnitude)
            )
            component_orientation =
                local_sign == 1 ? component_positive : component_negative
            coefficient_positive = (local_sign == 1) == (coefficient > 0)
            target = if basis_index == external_index
                coefficient_positive ? external_positive : external_negative
            else
                if coefficient_positive
                    positive_vertices[loop_slot]
                else
                    negative_vertices[loop_slot]
                end
            end
            _add_loop_edge!(builder, component_orientation, incidence)
            _add_loop_edge!(builder, incidence, target)
        end
    end
    return builder
end

function _add_loop_semantics!(
    builder::_LoopCanonicalGraphBuilder,
    root::Int,
    sector::ReducedCollisionSector{S},
    monomial::OccupationMonomial{S},
    external_index::Int,
    loop_indices::Vector{Int},
    positive_vertices::Vector{Int},
    negative_vertices::Vector{Int},
    loop_incidences::Vector{Vector{Tuple{Int,MomentumCoefficient}}},
) where {S<:Statistics}
    external_positive = _add_loop_vertex!(builder, _loop_graph_color(5))
    external_negative = _add_loop_vertex!(builder, _loop_graph_color(6))
    _add_loop_edge!(builder, root, external_positive)
    _add_loop_edge!(builder, root, external_negative)

    for atom in monomial
        momentum = atom.momentum
        vertex = _add_loop_vertex!(
            builder, _loop_family_color(10, atom.family, momentum[external_index])
        )
        _add_loop_edge!(builder, root, vertex)
        _add_loop_momentum_incidence!(
            builder,
            vertex,
            momentum,
            loop_indices,
            positive_vertices,
            negative_vertices,
            loop_incidences,
        )
    end

    for (kinematic_monomial, _) in kinematic_factor(sector)
        # The physical scalar coefficient is a linear weight, not canonical graph data.
        term_vertex = _add_loop_vertex!(builder, _loop_graph_color(20))
        _add_loop_edge!(builder, root, term_vertex)
        for component in kinematic_monomial
            _add_projective_kinematic_component!(
                builder,
                term_vertex,
                component,
                external_index,
                loop_indices,
                positive_vertices,
                negative_vertices,
                external_positive,
                external_negative,
            )
        end
    end

    support = frequency_support(sector)
    for shell in support.shells
        _add_loop_support!(
            builder,
            root,
            30,
            shell.energy,
            external_index,
            loop_indices,
            positive_vertices,
            negative_vertices,
            loop_incidences,
        )
    end
    for principal_value in support.principal_values
        _add_loop_support!(
            builder,
            root,
            31,
            principal_value.energy,
            external_index,
            loop_indices,
            positive_vertices,
            negative_vertices,
            loop_incidences,
        )
    end
    return builder
end

# A shell or PV support is stored up to the sign of its energy form, with that sign kept in the
# coefficient. Each energy term therefore hangs off one of two interchangeable orientation
# vertices by the sign of its coefficient, so a form and its negation give isomorphic graphs.
function _add_loop_support!(
    builder::_LoopCanonicalGraphBuilder,
    root::Int,
    kind::Integer,
    energy,
    external_index::Int,
    loop_indices::Vector{Int},
    positive_vertices::Vector{Int},
    negative_vertices::Vector{Int},
    loop_incidences::Vector{Vector{Tuple{Int,MomentumCoefficient}}},
)
    support_vertex = _add_loop_vertex!(builder, _loop_graph_color(kind))
    _add_loop_edge!(builder, root, support_vertex)
    orientations = (
        _add_loop_vertex!(builder, _loop_graph_color(33)),
        _add_loop_vertex!(builder, _loop_graph_color(33)),
    )
    _add_loop_edge!(builder, support_vertex, orientations[1])
    _add_loop_edge!(builder, support_vertex, orientations[2])
    for (atom, coefficient) in energy
        momentum = atom.momentum
        energy_vertex = _add_loop_vertex!(
            builder,
            _loop_family_color(32, atom.family, abs(coefficient), momentum[external_index]),
        )
        _add_loop_edge!(builder, orientations[coefficient > 0 ? 1 : 2], energy_vertex)
        _add_loop_momentum_incidence!(
            builder,
            energy_vertex,
            momentum,
            loop_indices,
            positive_vertices,
            negative_vertices,
            loop_incidences,
        )
    end
    return nothing
end

function _loop_graph(builder::_LoopCanonicalGraphBuilder)
    colors = stable_sort!(unique(copy(builder.colors)))
    labels = Int[searchsortedfirst(colors, color) for color in builder.colors]
    # A repeated incidence carries no extra information for the gauge.
    edges = unique!(Pair{Int,Int}[source => target for (source, target) in builder.edges])
    return labels, edges
end

"""
Return the deterministic signed-permutation gauge of one complete regular integrand atom.

The graph contains the occupation monomial, derivative kinematics, and shell/PV support together.
Each loop variable is represented by an unlabeled orientation pair, so graph canonicalization
chooses loop order without enumerating the `2^L L!` signed-permutation group. The sign convention
then makes the earliest canonical semantic occurrence of each loop coordinate positive.
"""
function _canonical_loop_transform(
    sector::ReducedCollisionSector{S}, monomial::OccupationMonomial{S}
) where {S<:Statistics}
    basis = momentum_basis(sector)
    external = external_wigner_momentum(sector)
    external_index = _external_basis_index(basis, external)
    loop_indices = _loop_basis_indices(basis, external)
    nloops = length(loop_indices)

    builder = _LoopCanonicalGraphBuilder()
    root = _add_loop_vertex!(builder, _loop_graph_color(1))
    pair_vertices = Vector{Int}(undef, nloops)
    positive_vertices = Vector{Int}(undef, nloops)
    negative_vertices = Vector{Int}(undef, nloops)
    loop_incidences = [Tuple{Int,MomentumCoefficient}[] for _ in 1:nloops]
    for slot in 1:nloops
        pair = _add_loop_vertex!(builder, _loop_graph_color(2))
        positive = _add_loop_vertex!(builder, _loop_graph_color(3))
        negative = _add_loop_vertex!(builder, _loop_graph_color(3))
        pair_vertices[slot] = pair
        positive_vertices[slot] = positive
        negative_vertices[slot] = negative
        _add_loop_edge!(builder, root, pair)
        _add_loop_edge!(builder, pair, positive)
        _add_loop_edge!(builder, pair, negative)
    end

    _add_loop_semantics!(
        builder,
        root,
        sector,
        monomial,
        external_index,
        loop_indices,
        positive_vertices,
        negative_vertices,
        loop_incidences,
    )

    permutation, _ = canonical_order(_loop_graph(builder)...)
    rank = Vector{Int}(undef, length(permutation))
    for (canonical_rank, original_vertex) in enumerate(permutation)
        rank[original_vertex] = canonical_rank
    end

    ordered_slots = stable_sortperm_by(1:nloops, slot -> rank[pair_vertices[slot]])
    loop_permutation = zeros(Int, nloops)
    loop_signs = ones(Int, nloops)
    for (new_slot, old_slot) in enumerate(ordered_slots)
        loop_permutation[old_slot] = new_slot
        incidences = loop_incidences[old_slot]
        if isempty(incidences)
            # A loop seen only by derivative kinematics: orient it by its own pair.
            loop_signs[old_slot] =
                if rank[positive_vertices[old_slot]] < rank[negative_vertices[old_slot]]
                    1
                else
                    -1
                end
        else
            # Otherwise make its earliest canonical occupation or support occurrence positive.
            canonical_first = first(
                stable_sort_by!(copy(incidences), record -> rank[first(record)])
            )
            loop_signs[old_slot] = last(canonical_first) > 0 ? 1 : -1
        end
    end
    return loop_permutation_transform(
        basis, external, loop_permutation, loop_signs, zeros(Int, nloops)
    )
end

"""
Regular occupation expression after quotienting physically dummy loop-coordinate labels.

Each complete integrand atom is put in one deterministic signed-permutation gauge before exact
coefficient merging. The representation is therefore an actual quotient class, not a Reynolds
average over coordinate spellings.
"""
struct LoopQuotientedExpression{C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    terms::Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}}
    order::Int
    target::FieldFamily{S}
    parameter::ParameterMonomial
    context::Ctx
    collision_normalized::Bool
end

function LoopQuotientedExpression{C,S,G,Ctx}(
    terms::Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}},
    order::Int,
    target::FieldFamily{S},
    parameter::ParameterMonomial,
    context::Ctx,
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return LoopQuotientedExpression{C,S,G,Ctx}(
        terms, order, target, parameter, context, true
    )
end

order(expression::LoopQuotientedExpression) = expression.order
statistics(::LoopQuotientedExpression{C,S}) where {C,S} = S
target_family(expression::LoopQuotientedExpression) = expression.target
parameters(expression::LoopQuotientedExpression) = expression.parameter
gradient_order(::LoopQuotientedExpression{C,S,G}) where {C,S,G} = Val(G)
wigner_context(expression::LoopQuotientedExpression) = expression.context
loop_quotient_terms(expression::LoopQuotientedExpression) = expression.terms
Base.length(expression::LoopQuotientedExpression) = length(expression.terms)
Base.isempty(expression::LoopQuotientedExpression) = isempty(expression.terms)
Base.pairs(expression::LoopQuotientedExpression) = pairs(expression.terms)
Base.iterate(expression::LoopQuotientedExpression) = iterate(expression.terms)
function Base.iterate(expression::LoopQuotientedExpression, state)
    return iterate(expression.terms, state)
end

function Base.isequal(
    a::LoopQuotientedExpression{C1,S,G1,Ctx1}, b::LoopQuotientedExpression{C2,S,G2,Ctx2}
) where {C1,C2,S,G1,G2,Ctx1,Ctx2}
    return a.order == b.order &&
           G1 == G2 &&
           a.collision_normalized == b.collision_normalized &&
           isequal(a.terms, b.terms) &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.context, b.context)
end
function Base.:(==)(
    a::LoopQuotientedExpression{C1,S}, b::LoopQuotientedExpression{C2,S}
) where {C1,C2,S}
    return isequal(a, b)
end
function Base.hash(e::LoopQuotientedExpression{C,S,G}, h::UInt) where {C,S,G}
    return hash(
        LoopQuotientedExpression,
        hash(
            (e.order, G, e.collision_normalized, e.terms, e.target, e.parameter, e.context),
            h,
        ),
    )
end

"""
    CollisionKernel

Canonical regular quasiparticle phase-space kernel after the physical dummy-loop quotient.

Only regular strict-QP terms enter this representation. Dependent-shell, unresolved causal, and
Trotter branches remain upstream in `ReducedFrequencyCollision`.
"""
const CollisionKernel{C,S,G,Ctx} = CollisionKernelData{
    CollisionKernelSector{S},OccupationPolynomial{C,S},S,G,Ctx,:collision
}

collision_kernel_terms(kernel::CollisionKernel) = kernel.terms

function _active_loop_slots(
    sector::CollisionKernelSector{S}, monomial::OccupationMonomial{S}
) where {S<:Statistics}
    loop_indices = _loop_basis_indices(
        momentum_basis(sector), external_wigner_momentum(sector)
    )
    support = frequency_support(sector)
    kinematic_monomial, _ = only(kinematic_factor(sector))
    return filter(eachindex(loop_indices)) do slot
        index = loop_indices[slot]
        return any(atom -> !iszero(atom.momentum[index]), monomial) ||
               any(component -> !iszero(component.momentum[index]), kinematic_monomial) ||
               any(support.shells) do shell
                   return any(term -> !iszero(first(term).momentum[index]), shell.energy)
               end ||
               any(support.principal_values) do principal_value
                   return any(
                       term -> !iszero(first(term).momentum[index]), principal_value.energy
                   )
               end
    end
end

function _vanishes_under_loop_reflection(
    sector::CollisionKernelSector{S}, monomial::OccupationMonomial{S}
) where {S<:Statistics}
    basis = momentum_basis(sector)
    external = external_wigner_momentum(sector)
    nloops = length(basis) - 1
    iszero(nloops) && return false

    kinematic = kinematic_factor(sector)
    length(kinematic) == 1 || return false
    reference_monomial, reference_coefficient = only(kinematic)
    reference_coefficient == one(ComplexRationals) || return false

    active = _active_loop_slots(sector, monomial)
    nactive = length(active)
    supp = frequency_support(sector)
    has_odd_factor = !isempty(supp.principal_values) || !isempty(reference_monomial)
    has_odd_factor || return false
    permutation = collect(1:nloops)
    shifts = zeros(Int, nloops)
    signs = ones(Int, nloops)
    has_support = !(isempty(supp.shells) && isempty(supp.principal_values))
    shift_vals = (has_support && nactive <= 2) ? (-1, 0, 1) : (0,)
    n_shifts = length(shift_vals)^nactive
    for image in Combinatorics.permutations(active),
        mask in 0:(2 ^ nactive - 1),
        smask in 0:(n_shifts - 1)

        rem_s = smask
        for position in 1:nactive
            slot = active[position]
            permutation[slot] = image[position]
            signs[slot] = isodd(mask >> (position - 1)) ? -1 : 1
            shifts[slot] = shift_vals[(rem_s % length(shift_vals)) + 1]
            rem_s ÷= length(shift_vals)
        end
        transform = loop_permutation_transform(basis, external, permutation, signs, shifts)
        transform_loop_momenta(monomial, transform) == monomial || continue
        transformed_support, support_factor = _transform_frequency_support(
            frequency_support(sector), transform
        )
        transformed_support == frequency_support(sector) || continue
        transformed_kinematic = transform_loop_momenta(kinematic, transform)
        length(transformed_kinematic) == 1 || continue
        transformed_monomial, kinematic_sign = only(transformed_kinematic)
        transformed_monomial == reference_monomial || continue
        factor = kinematic_sign * convert(ComplexRationals, support_factor)
        factor != one(ComplexRationals) && return true
    end
    return false
end

function _merge_kernel_polynomial!(
    terms::Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}},
    sector::CollisionKernelSector{S},
    polynomial::OccupationPolynomial{C,S},
) where {C<:Number,S<:Statistics}
    iszero(polynomial) && return terms
    if haskey(terms, sector)
        combined = terms[sector] + polynomial
        if iszero(combined)
            delete!(terms, sector)
        else
            terms[sector] = combined
        end
    else
        terms[sector] = polynomial
    end
    return terms
end

function _push_kernel_polynomial!(
    terms::Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}},
    sector::CollisionKernelSector{S},
    polynomial::OccupationPolynomial{C,S},
) where {C<:Number,S<:Statistics}
    iszero(polynomial) && return terms

    for (kinematic_monomial, kinematic_coefficient) in kinematic_factor(sector)
        iszero(kinematic_coefficient) && continue
        unit_kinematic = MomentumPolynomial(kinematic_monomial, one(ComplexRationals))
        unit_sector = CollisionKernelSector{S}(
            parameters(sector),
            momentum_basis(sector),
            external_wigner_momentum(sector),
            unit_kinematic,
            frequency_support(sector),
        )
        scale = convert(C, kinematic_coefficient)
        contributions = Pair{OccupationMonomial{S},C}[]
        sizehint!(contributions, length(polynomial))
        for (monomial, coefficient) in polynomial
            _vanishes_under_loop_reflection(unit_sector, monomial) && continue
            push!(contributions, monomial => scale * coefficient)
        end
        isempty(contributions) && continue
        _merge_kernel_polynomial!(
            terms, unit_sector, OccupationPolynomial{C,S}(contributions)
        )
    end

    return terms
end

function _kinematic_atom_sector(
    sector::ReducedCollisionSector{S}, monomial::MomentumMonomial
) where {S<:Statistics}
    kinematic = MomentumPolynomial(monomial, one(ComplexRationals))
    return ReducedCollisionSector{S}(
        parameters(sector),
        momentum_basis(sector),
        external_wigner_momentum(sector),
        kinematic,
        frequency_support(sector),
    )
end

"""
    quotient_momenta(expression)

Canonicalize each regular integrand atom under signed permutations of dummy loop coordinates and
merge equivalent classes exactly. Before choosing the loop gauge, each derivative kinematic
polynomial is distributed into unit-coefficient momentum monomials. Scalar kinematic coefficients
are folded into the occupation coefficient, so factored and expanded phase-space expressions have
the same canonical representation. Occupation factors, derivative kinematics, and shell/PV
support are transformed coherently. The canonical gauge is obtained by graph canonicalization
rather than an explicit factorial search.

General exact unimodular transforms and external-momentum shifts remain available through
`LoopMomentumTransform`; automatic quotienting currently uses the universally safe signed-
permutation subgroup.
"""
function _scan_stabilizer_lm!(
    pure_present::BitVector,
    single_loop_ext_shifts::Set{Int},
    lm::LinearMomentum,
    ext_idx::Int,
    loop_idxs::Vector{Int},
    nloops::Int,
)
    coeffs = lm.coefficients
    nz_slot = 0
    nz_count = 0
    for s in 1:nloops
        c = coeffs[loop_idxs[s]]
        if !iszero(c)
            nz_count += 1
            nz_slot = s
        end
    end
    if nz_count == 1 && abs(coeffs[loop_idxs[nz_slot]]) == 1 // 1
        ce = coeffs[ext_idx]
        if iszero(ce)
            pure_present[nz_slot] = true
        elseif denominator(ce) == 1 && abs(numerator(ce)) == 1
            push!(single_loop_ext_shifts, 1)
            push!(single_loop_ext_shifts, -1)
        end
    end
    return nothing
end

function _allowed_stabilizer_shifts(
    supp::FrequencySupport{S}, ext_idx::Int, loop_idxs::Vector{Int}
)::Vector{Vector{Int}} where {S<:Statistics}
    nloops = length(loop_idxs)
    has_support = !(isempty(supp.shells) && isempty(supp.principal_values))
    if !has_support || nloops > 2
        return [Int[0] for _ in 1:nloops]
    end
    # Collect pure-basis loop slots present in `supp` and external shifts on 1-loop atoms
    pure_present = falses(nloops)
    single_loop_ext_shifts = Set{Int}((0,))
    for sh in supp.shells
        for (atom, _) in sh.energy
            _scan_stabilizer_lm!(
                pure_present,
                single_loop_ext_shifts,
                atom.momentum,
                ext_idx,
                loop_idxs,
                nloops,
            )
        end
    end
    for pv in supp.principal_values
        for (atom, _) in pv.energy
            _scan_stabilizer_lm!(
                pure_present,
                single_loop_ext_shifts,
                atom.momentum,
                ext_idx,
                loop_idxs,
                nloops,
            )
        end
    end
    allowed_single = sort!(collect(single_loop_ext_shifts))
    return [pure_present[s] ? allowed_single : Int[-1, 0, 1] for s in 1:nloops]
end

function sector_stabilizer_transforms(
    sector::CollisionKernelSector{S}
)::Vector{Tuple{LoopMomentumTransform,ComplexRationals}} where {S<:Statistics}
    basis = momentum_basis(sector)
    external = external_wigner_momentum(sector)
    nloops = length(basis) - 1
    out = Tuple{LoopMomentumTransform,ComplexRationals}[]
    (iszero(nloops) || nloops > 4) && return out

    ext_idx = _external_basis_index(basis, external)
    loop_idxs = _loop_basis_indices(basis, external)
    kin = kinematic_factor(sector)
    has_unit_kin = length(kin) == 1 && last(only(kin)) == one(ComplexRationals)
    ref_kin_mono = has_unit_kin ? first(only(kin)) : nothing
    supp = frequency_support(sector)
    per_slot_shifts = _allowed_stabilizer_shifts(supp, ext_idx, loop_idxs)
    shifts = zeros(Int, nloops)
    signs = ones(Int, nloops)
    n_shifts = 1
    for sv in per_slot_shifts
        n_shifts *= length(sv)
    end
    function push_stabilizer!(transform::LoopMomentumTransform)
        t_supp, s_factor = _transform_frequency_support(supp, transform)
        t_supp == supp || return nothing
        t_kin = transform_loop_momenta(kin, transform)
        if t_kin == kin
            push!(out, (transform, convert(ComplexRationals, s_factor)))
        elseif has_unit_kin && length(t_kin) == 1
            t_mono, t_c = only(t_kin)
            if t_mono == ref_kin_mono && t_c == -one(ComplexRationals)
                push!(out, (transform, -convert(ComplexRationals, s_factor)))
            end
        end
        return nothing
    end
    for perm in Combinatorics.permutations(1:nloops),
        mask in 0:(2 ^ nloops - 1),
        smask in 0:(n_shifts - 1)

        rem_s = smask
        for i in 1:nloops
            signs[i] = isodd(mask >> (i - 1)) ? -1 : 1
            sv = per_slot_shifts[i]
            shifts[i] = sv[(rem_s % length(sv)) + 1]
            rem_s ÷= length(sv)
        end
        push_stabilizer!(loop_permutation_transform(basis, external, perm, signs, shifts))
    end
    # Lines of equal role can also be exchanged with the one of momentum k - q₁ - q₂.
    if nloops == 2 && !(isempty(supp.shells) && isempty(supp.principal_values))
        foreach(
            push_stabilizer!, build_unimodular_support_transforms(basis, external, supp)
        )
    end
    return out
end

function _stabilizer_canonical_monomial(
    stabilizers::Vector{Tuple{LoopMomentumTransform,ComplexRationals}},
    monomial::OccupationMonomial{S},
) where {S<:Statistics}
    best_mono = monomial
    best_factor = one(ComplexRationals)
    for (transform, s_factor) in stabilizers
        cand = transform_loop_momenta(monomial, transform)
        if isless(cand, best_mono)
            best_mono = cand
            best_factor = s_factor
        end
    end
    return (best_mono, best_factor)
end

function energy_form_order_key(ef::EnergyForm{S}) where {S}
    return Tuple{Symbol,Vector{Tuple{Rational{Int},Bool}},Rational{Int}}[
        (
            atom.family.name,
            Tuple{Rational{Int},Bool}[(abs(c), c < 0) for c in atom.momentum.coefficients],
            c,
        ) for (atom, c) in ef
    ]
end

function support_complexity_key(supp::FrequencySupport{S}, ext_idx::Int) where {S}
    max_ext = 0 // 1
    l1_tot = 0 // 1
    n_pos_pure = 0
    n_pure = 0
    n_pure_sign_mismatch = 0
    for sh in supp.shells
        pure_sign = 0
        for (atom, ecoeff) in sh.energy
            coeffs = atom.momentum.coefficients
            aext = abs(coeffs[ext_idx])
            aext > max_ext && (max_ext = aext)
            nnz = 0
            only_c = 0 // 1
            for c in coeffs
                l1_tot += abs(c)
                if !iszero(c)
                    nnz += 1
                    only_c = c
                end
            end
            if nnz == 1 && iszero(aext)
                n_pure += 1
                only_c == 1 // 1 && (n_pos_pure += 1)
                es = ecoeff > 0 ? 1 : -1
                if pure_sign == 0
                    pure_sign = es
                elseif pure_sign != es
                    n_pure_sign_mismatch += 1
                end
            end
        end
    end
    for pv in supp.principal_values
        pure_sign = 0
        for (atom, ecoeff) in pv.energy
            coeffs = atom.momentum.coefficients
            aext = abs(coeffs[ext_idx])
            aext > max_ext && (max_ext = aext)
            nnz = 0
            only_c = 0 // 1
            for c in coeffs
                l1_tot += abs(c)
                if !iszero(c)
                    nnz += 1
                    only_c = c
                end
            end
            if nnz == 1 && iszero(aext)
                n_pure += 1
                only_c == 1 // 1 && (n_pos_pure += 1)
                es = ecoeff > 0 ? 1 : -1
                if pure_sign == 0
                    pure_sign = es
                elseif pure_sign != es
                    n_pure_sign_mismatch += 1
                end
            end
        end
    end
    return (max_ext, l1_tot, -n_pos_pure, -n_pure, n_pure_sign_mismatch)
end

function sector_canonical_order_key(sec::CollisionKernelSector{S}, ext_idx::Int) where {S}
    supp = frequency_support(sec)
    comp_key = support_complexity_key(supp, ext_idx)
    sh_key = [energy_form_order_key(sh.energy) for sh in supp.shells]
    pv_key = [energy_form_order_key(pv.energy) for pv in supp.principal_values]
    kin_key = Tuple{
            Vector{Tuple{Symbol,Vector{Tuple{Rational{Int},Bool}}}},
            Tuple{Rational{Int},Rational{Int}},
        }[
        (
            Tuple{Symbol,Vector{Tuple{Rational{Int},Bool}}}[
                (
                    mc.axis,
                    Tuple{Rational{Int},Bool}[
                        (abs(v), v < 0) for v in mc.momentum.coefficients
                    ],
                ) for mc in mono
            ],
            (real(c), imag(c)),
        ) for (mono, c) in kinematic_factor(sec)
    ]
    return (comp_key, sh_key, pv_key, kin_key)
end

function support_internal_momenta(
    supp::FrequencySupport{S}, ext_idx::Int
)::Vector{Vector{Int}} where {S}
    vecs = Vector{Int}[]
    function add_lm!(lm::LinearMomentum)
        all(c -> denominator(c) == 1, lm.coefficients) || return nothing
        v = Int[numerator(c) for c in lm.coefficients]
        # Skip pure external momentum (no loop components)
        any(i -> i != ext_idx && v[i] != 0, eachindex(v)) || return nothing
        v in vecs || push!(vecs, v)
        return nothing
    end
    for sh in supp.shells
        for (atom, _) in sh.energy
            add_lm!(atom.momentum)
        end
    end
    for pv in supp.principal_values
        for (atom, _) in pv.energy
            add_lm!(atom.momentum)
        end
    end
    return vecs
end

function build_unimodular_support_transforms(
    basis::MomentumBasis, external::MomentumVariable, supp::FrequencySupport{S}
)::Vector{LoopMomentumTransform} where {S}
    ext_idx = _external_basis_index(basis, external)
    loop_idxs = _loop_basis_indices(basis, external)
    nloops = length(loop_idxs)
    nbasis = length(basis)
    out = LoopMomentumTransform[]
    seen = Set{LoopMomentumTransform}()
    (iszero(nloops) || nloops > 2) && return out

    # For 2-loop supports with >= 2 internal momenta, any transform achieving 2 pure basis
    # loop momenta must map some pair (±v1, ±v2) of support momenta to (l1, l2).
    if nloops == 2
        vecs = support_internal_momenta(supp, ext_idx)
        nv = length(vecs)
        if 2 <= nv <= 6
            l1, l2 = loop_idxs[1], loop_idxs[2]
            for i in 1:nv, j in 1:nv
                i == j && continue
                v1, v2 = vecs[i], vecs[j]
                for s1 in (1, -1), s2 in (1, -1)
                    a11 = s1 * v1[l1]
                    a12 = s1 * v1[l2]
                    a21 = s2 * v2[l1]
                    a22 = s2 * v2[l2]
                    det_a = a11 * a22 - a12 * a21
                    abs(det_a) == 1 || continue
                    # A^{-1} = det_a * [a22 -a12; -a21 a11]
                    inv11 = det_a * a22
                    inv12 = -det_a * a12
                    inv21 = -det_a * a21
                    inv22 = det_a * a11
                    c1 = s1 * v1[ext_idx]
                    c2 = s2 * v2[ext_idx]
                    sh1 = -(inv11 * c1 + inv12 * c2)
                    sh2 = -(inv21 * c1 + inv22 * c2)
                    M = zeros(MomentumCoefficient, nbasis, nbasis)
                    M[ext_idx, ext_idx] = 1 // 1
                    M[l1, l1] = inv11 // 1
                    M[l1, l2] = inv12 // 1
                    M[l2, l1] = inv21 // 1
                    M[l2, l2] = inv22 // 1
                    M[l1, ext_idx] = sh1 // 1
                    M[l2, ext_idx] = sh2 // 1
                    tr = LoopMomentumTransform(M, Int16(ext_idx))
                    if !(tr in seen)
                        push!(seen, tr)
                        push!(out, tr)
                    end
                end
            end
            !isempty(out) && return out
        end
    end

    # 1-loop (or degenerate 2-loop with < 2 independent support momenta):
    # all signed permutations + unit external shifts (covers q -> k - q, etc.)
    shifts = zeros(Int, nloops)
    signs = ones(Int, nloops)
    shift_vals = (-1, 0, 1)
    n_shifts = 3^nloops
    for perm in Combinatorics.permutations(1:nloops),
        mask in 0:(2 ^ nloops - 1),
        smask in 0:(n_shifts - 1)

        rem_s = smask
        for i in 1:nloops
            signs[i] = isodd(mask >> (i - 1)) ? -1 : 1
            shifts[i] = shift_vals[(rem_s % 3) + 1]
            rem_s ÷= 3
        end
        tr = loop_permutation_transform(basis, external, perm, signs, shifts)
        if !(tr in seen)
            push!(seen, tr)
            push!(out, tr)
        end
    end
    return out
end

function affine_canonical_sector_transform(
    sector::CollisionKernelSector{S}
)::Tuple{
    CollisionKernelSector{S},Union{Nothing,LoopMomentumTransform},Rational{Int}
} where {S}
    basis = momentum_basis(sector)
    external = external_wigner_momentum(sector)
    nloops = length(basis) - 1
    supp = frequency_support(sector)
    if iszero(nloops) ||
        nloops > 2 ||
        (isempty(supp.shells) && isempty(supp.principal_values))
        return (sector, nothing, 1 // 1)
    end
    ext_idx = _external_basis_index(basis, external)
    kin = kinematic_factor(sector)
    best_sec = sector
    best_key = sector_canonical_order_key(sector, ext_idx)
    best_comp = best_key[1]
    best_tr = nothing
    best_fac = 1 // 1
    for tr in build_unimodular_support_transforms(basis, external, supp)
        t_supp, s_fac = _transform_frequency_support(supp, tr)
        cand_comp = support_complexity_key(t_supp, ext_idx)
        isless(best_comp, cand_comp) && continue
        t_kin = transform_loop_momenta(kin, tr)
        length(t_kin) == 1 || continue
        t_mono, t_c = only(t_kin)
        (t_c == one(ComplexRationals) || t_c == -one(ComplexRationals)) || continue
        cand_sec = CollisionKernelSector{S}(
            parameters(sector),
            basis,
            external,
            MomentumPolynomial(t_mono, one(ComplexRationals)),
            t_supp,
        )
        cand_key = sector_canonical_order_key(cand_sec, ext_idx)
        if isless(cand_key, best_key)
            best_sec = cand_sec
            best_key = cand_key
            best_comp = cand_comp
            best_tr = tr
            best_fac = s_fac * (t_c == one(ComplexRationals) ? (1 // 1) : (-1 // 1))
        end
    end
    return (best_sec, best_tr, best_fac)
end

function _vanishes_under_stabilizers(
    stabilizers::Vector{Tuple{LoopMomentumTransform,ComplexRationals}},
    monomial::OccupationMonomial{S},
)::Bool where {S<:Statistics}
    for (tr, fac) in stabilizers
        fac == one(ComplexRationals) && continue
        transform_loop_momenta(monomial, tr) == monomial && return true
    end
    return false
end

function quotient_momenta(
    expression::OccupationReducedExpression{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    D = promote_type(C, ComplexRationals, Rational{Int})
    out = Dict{CollisionKernelSector{S},OccupationPolynomial{D,S}}()
    empty_mono = OccupationMonomial{S}()
    aff_cache = Dict{
        CollisionKernelSector{S},
        Tuple{CollisionKernelSector{S},Union{Nothing,LoopMomentumTransform},Rational{Int}},
    }()
    stab_cache = Dict{
        CollisionKernelSector{S},Vector{Tuple{LoopMomentumTransform,ComplexRationals}}
    }()

    for (sector, polynomial) in occupation_reduced_terms(expression)
        for (kinematic_monomial, kinematic_coefficient) in kinematic_factor(sector)
            atom_sector = _kinematic_atom_sector(sector, kinematic_monomial)
            # Canonicalize the sector (shell + PV + kinematics) FIRST so all monomials
            # sharing the same physical phase-space shell always merge into one sector
            # (e.g. Hubbard 2->2 Pauli blocking), then quotient each monomial under the
            # stabilizer of that canonical sector.
            sec_transform = _canonical_loop_transform(atom_sector, empty_mono)
            canon_sector0, sec_support_factor0 = _transform_kernel_sector(
                atom_sector, sec_transform
            )
            aff_entry = get(aff_cache, canon_sector0, nothing)
            if aff_entry === nothing
                aff_entry = affine_canonical_sector_transform(canon_sector0)
                aff_cache[canon_sector0] = aff_entry
            end
            canon_sector, aff_tr, aff_fac = aff_entry
            # Normalize any `-1` scalar kinematic coefficient on `canon_sector` into the
            # polynomial coefficient, matching `_push_kernel_polynomial!`.
            kin_unit_scale = one(ComplexRationals)
            canon_kin = kinematic_factor(canon_sector)
            if length(canon_kin) == 1
                ck_mono, ck_coeff = only(canon_kin)
                if ck_coeff != one(ComplexRationals)
                    kin_unit_scale = ck_coeff
                    canon_sector = CollisionKernelSector{S}(
                        parameters(canon_sector),
                        momentum_basis(canon_sector),
                        external_wigner_momentum(canon_sector),
                        MomentumPolynomial(ck_mono, one(ComplexRationals)),
                        frequency_support(canon_sector),
                    )
                end
            end
            sec_support_factor = sec_support_factor0 * aff_fac
            stabilizers = get(stab_cache, canon_sector, nothing)
            if stabilizers === nothing
                stabilizers = sector_stabilizer_transforms(canon_sector)
                stab_cache[canon_sector] = stabilizers
            end
            has_odd_stab = false
            for (_, sfac) in stabilizers
                if sfac != one(ComplexRationals)
                    has_odd_stab = true
                    break
                end
            end
            contributions = Pair{OccupationMonomial{S},D}[]
            sizehint!(contributions, length(polynomial))
            scale =
                convert(D, kinematic_coefficient) *
                convert(D, kin_unit_scale) *
                convert(D, sec_support_factor)
            for (occupation_monomial, occupation_coefficient) in polynomial
                mono_in_sec0 = transform_loop_momenta(occupation_monomial, sec_transform)
                mono_in_sec = if aff_tr === nothing
                    mono_in_sec0
                else
                    transform_loop_momenta(mono_in_sec0, aff_tr)
                end
                canon_mono, stab_factor = _stabilizer_canonical_monomial(
                    stabilizers, mono_in_sec
                )
                has_odd_stab &&
                    _vanishes_under_stabilizers(stabilizers, canon_mono) &&
                    continue
                transformed_coefficient =
                    convert(D, occupation_coefficient) * scale * convert(D, stab_factor)
                push!(contributions, canon_mono => transformed_coefficient)
            end
            isempty(contributions) && continue
            _merge_kernel_polynomial!(
                out, canon_sector, OccupationPolynomial{D,S}(contributions)
            )
        end
    end

    return LoopQuotientedExpression{D,S,G,Ctx}(
        out,
        expression.order,
        target_family(expression),
        parameters(expression),
        wigner_context(expression),
        expression.collision_normalized,
    )
end

"""Construct a canonical [`CollisionKernel`](@ref) from a loop-quotiented occupation expression."""
function kinetic_kernel(
    expression::LoopQuotientedExpression{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    expression.collision_normalized || throw(
        ArgumentError(
            "cannot construct a CollisionKernel from an unnormalized occupation expression",
        ),
    )
    return CollisionKernel{C,S,G,Ctx}(
        expression.terms,
        expression.order,
        target_family(expression),
        parameters(expression),
        wigner_context(expression),
    )
end

"""Quotient dummy loop coordinates and construct the regular strict-QP collision kernel."""
function kinetic_kernel(expression::OccupationReducedExpression)
    return kinetic_kernel(quotient_momenta(expression))
end

"""
    kinetic_kernel(result::ReducedFrequencyCollision)

Lower a completely regular reduced collision to the final `CollisionKernel`.

This method is deliberately strict. Genuine causal-frequency blockers and unresolved
finite-Trotter states do not have a finite value in the strict quasiparticle reduction and
are therefore never discarded implicitly. To opt in to the finite regular branch explicitly,
pass `pinch=RegularPinch()` to `kinetic_kernel(S, order; pinch=RegularPinch())`.
"""
function kinetic_kernel(result::ReducedFrequencyCollision)
    blocked = reduced_blocked_terms(result)
    unresolved = reduced_trotter_terms(result)
    if !isempty(blocked) || !isempty(unresolved)
        throw(
            ArgumentError(
                "cannot construct a complete CollisionKernel: the reduced collision contains " *
                "$(length(blocked)) causal-frequency blocker(s) and $(length(unresolved)) " *
                "unresolved finite-Trotter state(s). Opt in to the finite regular branch " *
                "explicitly with `kinetic_kernel(S, order; pinch=RegularPinch())`.",
            ),
        )
    end
    return kinetic_kernel(reduce_occupations(result))
end
