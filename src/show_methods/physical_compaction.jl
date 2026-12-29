# Exact display-only compaction for physical collision expressions.
#
# The compiler IR remains untouched. Display compaction groups only sectors with identical
# parameter, loop measure and singular support, proves exact rank-one separation between
# derivative kinematics and distribution weights, and then searches a bounded set of routed
# linear momenta for a shorter exact factorization. Every failed proof falls back to the fully
# expanded physical expression.

function _inline_sum_string(terms::Vector{String})
    isempty(terms) && return "0"
    out = first(terms)
    for term in Iterators.drop(terms, 1)
        if startswith(term, "-")
            out *= " - " * term[2:end]
        else
            out *= " + " * term
        end
    end
    return out
end

function _wrap_sum(text::String, nterms::Int, latex::Bool)
    nterms <= 1 && return text
    return latex ? "\\left[" * text * "\\right]" : "[" * text * "]"
end

_display_cost(text::String) = ncodeunits(text)

function _expanded_polynomial_string(polynomial, basis, external, latex::Bool)
    rendered = String[]
    for (monomial, coefficient) in polynomial
        monomial_text = _polynomial_monomial_string(monomial, basis, external, latex)
        factors = isempty(monomial_text) ? String[] : String[monomial_text]
        push!(rendered, _term_string(coefficient, factors, latex))
    end
    return _wrap_sum(_inline_sum_string(rendered), length(rendered), latex)
end

# A single-term distribution factor hands its scalar to the caller, which merges it into the
# leading coefficient of the whole term instead of printing it inside the product.
function _expanded_polynomial_parts(
    polynomial, basis, external, latex::Bool, ::Type{D}
) where {D<:Number}
    length(polynomial) == 1 ||
        return (one(D), _expanded_polynomial_string(polynomial, basis, external, latex))
    monomial, coefficient = first(polynomial)
    return convert(D, coefficient),
    _polynomial_monomial_string(monomial, basis, external, latex)
end

function _collect_polynomial_atoms(
    polynomial::OccupationPolynomial{C,S}
) where {C<:Number,S<:Statistics}
    atoms = OccupationAtom{S}[]
    for (monomial, _) in polynomial
        for atom in monomial
            any(existing -> isequal(existing, atom), atoms) || push!(atoms, atom)
        end
    end
    stable_sort!(atoms)
    return atoms
end

function _collect_polynomial_atoms(
    polynomial::StatisticalPolynomial{C,S}
) where {C<:Number,S<:Statistics}
    atoms = StatisticalAtom{S}[]
    for (monomial, _) in polynomial
        for atom in monomial
            any(existing -> isequal(existing, atom), atoms) || push!(atoms, atom)
        end
    end
    stable_sort!(atoms)
    return atoms
end

function _multilinear_coefficients(
    polynomial::OccupationPolynomial{C,S}, atoms::Vector{OccupationAtom{S}}
) where {C<:Number,S<:Statistics}
    n = length(atoms)
    n <= 8 || return false, C[]
    atom_index = Dict{OccupationAtom{S},Int}(atom => i for (i, atom) in enumerate(atoms))
    coefficients = fill(zero(C), 1 << n)
    for (monomial, coefficient) in polynomial
        mask = 0
        for atom in monomial
            index = atom_index[atom]
            bit = 1 << (index - 1)
            iszero(mask & bit) || return false, C[]
            mask |= bit
        end
        coefficients[mask + 1] += coefficient
    end
    return true, coefficients
end

function _multilinear_coefficients(
    polynomial::StatisticalPolynomial{C,S}, atoms::Vector{StatisticalAtom{S}}
) where {C<:Number,S<:Statistics}
    n = length(atoms)
    n <= 8 || return false, C[]
    atom_index = Dict{StatisticalAtom{S},Int}(atom => i for (i, atom) in enumerate(atoms))
    coefficients = fill(zero(C), 1 << n)
    for (monomial, coefficient) in polynomial
        mask = 0
        for atom in monomial
            index = atom_index[atom]
            bit = 1 << (index - 1)
            iszero(mask & bit) || return false, C[]
            mask |= bit
        end
        coefficients[mask + 1] += coefficient
    end
    return true, coefficients
end

function _occupation_literal_string(
    atom::OccupationAtom, gain::Bool, basis, external, latex::Bool, sigma::Int
)
    atom_text = _distribution_atom_string(
        "n", atom.family, atom.momentum, basis, external, latex
    )
    gain || return atom_text
    sign = sigma > 0 ? "+" : "-"
    return if latex
        "\\left(1" * sign * atom_text * "\\right)"
    else
        "(1" * sign * atom_text * ")"
    end
end

function _statistical_literal_string(
    atom::StatisticalAtom, plus::Bool, basis, external, latex::Bool
)
    atom_text = _distribution_atom_string(
        "F", atom.family, atom.momentum, basis, external, latex
    )
    sign = plus ? "+" : "-"
    return if latex
        "\\left(1" * sign * atom_text * "\\right)"
    else
        "(1" * sign * atom_text * ")"
    end
end

function _physical_basis_occupation_string(
    polynomial::OccupationPolynomial{C,S}, basis, external, latex::Bool
) where {C<:Number,S<:Statistics}
    D = promote_type(C, Rational{Int})
    expanded = _expanded_polynomial_string(polynomial, basis, external, latex)
    atoms = _collect_polynomial_atoms(polynomial)
    valid, coefficients = _multilinear_coefficients(polynomial, atoms)
    valid || return _expanded_polynomial_parts(polynomial, basis, external, latex, D)

    n = length(atoms)
    for variable in 0:(n - 1)
        sigma_var = Int(occupation_statistics_sign(atoms[variable + 1].family))
        bit = 1 << variable
        for mask in 0:((1 << n) - 1)
            iszero(mask & bit) || continue
            i0 = mask + 1
            i1 = (mask | bit) + 1
            a0 = coefficients[i0]
            a1 = coefficients[i1]
            coefficients[i0] = a1 - sigma_var * a0
            coefficients[i1] = a0
        end
    end

    rendered = String[]
    scalars = D[]
    bodies = String[]
    for state in 0:((1 << n) - 1)
        coefficient = coefficients[state + 1]
        iszero(coefficient) && continue
        factors = String[]
        for (index, atom) in enumerate(atoms)
            gain = !iszero(state & (1 << (index - 1)))
            sigma_atom = Int(occupation_statistics_sign(atom.family))
            push!(
                factors,
                _occupation_literal_string(atom, gain, basis, external, latex, sigma_atom),
            )
        end
        push!(rendered, _term_string(coefficient, factors, latex))
        push!(scalars, coefficient)
        push!(bodies, _term_string(one(D), factors, latex))
    end
    stable_sort_by!(rendered, compacted_term_sort_key)
    physical = _wrap_sum(_inline_sum_string(rendered), length(rendered), latex)
    # Prefer the textbook Boltzmann gain/loss form whenever it collapses to 1-2 physical
    # terms strictly fewer than the expanded monomial sum, or has strictly lower display cost.
    prefer_physical =
        (length(rendered) <= 2 && length(rendered) < length(polynomial)) ||
        _display_cost(physical) < _display_cost(expanded)
    prefer_physical ||
        return _expanded_polynomial_parts(polynomial, basis, external, latex, D)
    length(rendered) == 1 && return convert(D, only(scalars)), only(bodies)
    return one(D), physical
end

compacted_term_sort_key(text::String) = (startswith(text, "-"), text)

function _physical_basis_statistical_string(
    polynomial::StatisticalPolynomial{C,S}, basis, external, latex::Bool
) where {C<:Number,S<:Statistics}
    D = promote_type(C, Rational{Int})
    expanded = _expanded_polynomial_string(polynomial, basis, external, latex)
    atoms = _collect_polynomial_atoms(polynomial)
    valid, raw = _multilinear_coefficients(polynomial, atoms)
    valid || return _expanded_polynomial_parts(polynomial, basis, external, latex, D)

    n = length(atoms)
    coefficients = D[convert(D, value) for value in raw]
    for variable in 0:(n - 1)
        bit = 1 << variable
        for mask in 0:((1 << n) - 1)
            iszero(mask & bit) || continue
            i0 = mask + 1
            i1 = (mask | bit) + 1
            a0 = coefficients[i0]
            a1 = coefficients[i1]
            coefficients[i0] = (a0 - a1) / 2
            coefficients[i1] = (a0 + a1) / 2
        end
    end

    rendered = String[]
    scalars = D[]
    bodies = String[]
    for state in 0:((1 << n) - 1)
        coefficient = coefficients[state + 1]
        iszero(coefficient) && continue
        factors = String[]
        for (index, atom) in enumerate(atoms)
            plus = !iszero(state & (1 << (index - 1)))
            push!(factors, _statistical_literal_string(atom, plus, basis, external, latex))
        end
        push!(rendered, _term_string(coefficient, factors, latex))
        push!(scalars, coefficient)
        push!(bodies, _term_string(one(D), factors, latex))
    end
    stable_sort_by!(rendered, compacted_term_sort_key)
    physical = _wrap_sum(_inline_sum_string(rendered), length(rendered), latex)
    # Prefer the textbook Boltzmann gain/loss form whenever it collapses to 1-2 physical
    # terms strictly fewer than the expanded monomial sum, or has strictly lower display cost.
    prefer_physical =
        (length(rendered) <= 2 && length(rendered) < length(polynomial)) ||
        _display_cost(physical) < _display_cost(expanded)
    prefer_physical ||
        return _expanded_polynomial_parts(polynomial, basis, external, latex, D)
    length(rendered) == 1 && return convert(D, only(scalars)), only(bodies)
    return one(D), physical
end

function _compact_distribution_string(
    polynomial::OccupationPolynomial, basis, external, latex::Bool
)
    return _physical_basis_occupation_string(polynomial, basis, external, latex)
end

function _compact_distribution_string(
    polynomial::StatisticalPolynomial, basis, external, latex::Bool
)
    return _physical_basis_statistical_string(polynomial, basis, external, latex)
end

function _polynomial_scale(
    a::OccupationPolynomial{C,S}, b::OccupationPolynomial{C,S}
) where {C<:Number,S<:Statistics}
    length(a) == length(b) || return false, zero(C)
    isempty(a) && return true, one(C)
    left = a.terms
    right = b.terms
    for i in eachindex(left)
        isequal(first(left[i]), first(right[i])) || return false, zero(C)
    end
    scale = last(first(left)) / last(first(right))
    for i in eachindex(left)
        last(left[i]) == scale * last(right[i]) || return false, zero(C)
    end
    return true, convert(C, scale)
end

function _polynomial_scale(
    a::StatisticalPolynomial{C,S}, b::StatisticalPolynomial{C,S}
) where {C<:Number,S<:Statistics}
    length(a) == length(b) || return false, zero(C)
    isempty(a) && return true, one(C)
    left = a.terms
    right = b.terms
    for i in eachindex(left)
        isequal(first(left[i]), first(right[i])) || return false, zero(C)
    end
    scale = last(first(left)) / last(first(right))
    for i in eachindex(left)
        last(left[i]) == scale * last(right[i]) || return false, zero(C)
    end
    return true, convert(C, scale)
end

function _complex_rational(value::Number)
    converted = try
        convert(ComplexRationals, value)
    catch
        return false, zero(ComplexRationals)
    end
    return true, converted
end

function _basis_component_polynomial(component::MomentumComponent, basis::MomentumBasis)
    terms = Pair{MomentumMonomial,ComplexRationals}[]
    for slot in eachindex(component.momentum.coefficients)
        coefficient = component.momentum[slot]
        iszero(coefficient) && continue
        unit = MomentumComponent(basis_momentum(basis, slot), component.axis)
        monomial = MomentumMonomial(MomentumComponent[unit])
        push!(terms, monomial => convert(ComplexRationals, coefficient))
    end
    return MomentumPolynomial{ComplexRationals}(terms)
end

function _expanded_momentum_monomial(monomial::MomentumMonomial, basis::MomentumBasis)
    out = MomentumPolynomial(MomentumMonomial(), one(ComplexRationals))
    for component in monomial
        out *= _basis_component_polynomial(component, basis)
    end
    return out
end

function _expanded_kinematic_polynomial(
    polynomial::MomentumPolynomial{ComplexRationals}, basis::MomentumBasis
)
    out = MomentumPolynomial{ComplexRationals}()
    for (monomial, coefficient) in polynomial
        out += coefficient * _expanded_momentum_monomial(monomial, basis)
    end
    return out
end

function _normalize_candidate_momentum(momentum_value::LinearMomentum)
    nonzero = MomentumCoefficient[
        value for value in momentum_value.coefficients if !iszero(value)
    ]
    isempty(nonzero) && return false, momentum_value

    denominator_lcm = foldl(lcm, (denominator(value) for value in nonzero); init=1)
    integer_coefficients = Int[numerator(value * denominator_lcm) for value in nonzero]
    coefficient_gcd = foldl(gcd, (abs(value) for value in integer_coefficients); init=0)
    scale = coefficient_gcd // denominator_lcm
    normalized = inv(scale) * momentum_value
    first_nonzero = first(value for value in normalized.coefficients if !iszero(value))
    return true, first_nonzero < 0 ? -normalized : normalized
end

function _push_unique_momentum!(
    momenta::Vector{LinearMomentum}, momentum_value::LinearMomentum
)
    valid, normalized = _normalize_candidate_momentum(momentum_value)
    valid || return momenta
    any(value -> isequal(value, normalized), momenta) || push!(momenta, normalized)
    return momenta
end

function _append_distribution_momenta!(
    raw::Vector{LinearMomentum}, polynomial::OccupationPolynomial
)
    for (monomial, _) in polynomial
        for atom in monomial
            push!(raw, atom.momentum)
        end
    end
    return raw
end

function _append_distribution_momenta!(
    raw::Vector{LinearMomentum}, polynomial::StatisticalPolynomial
)
    for (monomial, _) in polynomial
        for atom in monomial
            push!(raw, atom.momentum)
        end
    end
    return raw
end

function _candidate_momenta(
    kinematic::MomentumPolynomial{ComplexRationals},
    distribution,
    support::FrequencySupport,
    basis::MomentumBasis,
)
    raw = LinearMomentum[]
    for slot in 1:length(basis)
        push!(raw, basis_momentum(basis, slot))
    end
    for (monomial, _) in kinematic
        for component in monomial
            push!(raw, component.momentum)
        end
    end
    _append_distribution_momenta!(raw, distribution)
    for shell in support.shells
        for (atom, _) in shell.energy
            push!(raw, atom.momentum)
        end
    end
    for principal_value in support.principal_values
        for (atom, _) in principal_value.energy
            push!(raw, atom.momentum)
        end
    end

    physical = LinearMomentum[]
    for momentum_value in raw
        _push_unique_momentum!(physical, momentum_value)
    end

    candidates = copy(physical)
    nphysical = length(physical)
    for i in 1:nphysical
        for j in (i + 1):nphysical
            j <= nphysical || continue
            _push_unique_momentum!(candidates, physical[i] - physical[j])
            _push_unique_momentum!(candidates, physical[i] + physical[j])
        end
    end
    return candidates
end

function _axis_counts(polynomial::MomentumPolynomial{ComplexRationals})
    isempty(polynomial) && return true, Dict{Symbol,Int}()
    reference = Dict{Symbol,Int}()
    first_monomial = first(first(polynomial))
    for component in first_monomial
        reference[component.axis] = get(reference, component.axis, 0) + 1
    end
    for (monomial, _) in polynomial
        counts = Dict{Symbol,Int}()
        for component in monomial
            counts[component.axis] = get(counts, component.axis, 0) + 1
        end
        counts == reference || return false, Dict{Symbol,Int}()
    end
    return true, reference
end

function _momentum_polynomial_scale(
    target::MomentumPolynomial{ComplexRationals},
    candidate::MomentumPolynomial{ComplexRationals},
)
    length(target) == length(candidate) || return false, zero(ComplexRationals)
    isempty(target) && return true, one(ComplexRationals)
    target_terms = target.terms
    candidate_terms = candidate.terms
    for i in eachindex(target_terms)
        isequal(first(target_terms[i]), first(candidate_terms[i])) ||
            return false, zero(ComplexRationals)
    end
    scale = last(first(target_terms)) / last(first(candidate_terms))
    for i in eachindex(target_terms)
        last(target_terms[i]) == scale * last(candidate_terms[i]) ||
            return false, zero(ComplexRationals)
    end
    return true, scale
end

function _factor_components_string(factors, basis, external, latex::Bool)
    rendered = _grouped_factor_strings(factors) do component
        return _component_string(component, basis, external, latex)
    end
    return join(rendered, latex ? "\\," : " ")
end

function _search_linear_factorization_rec!(
    start::Int,
    depth::Int,
    degree::Int,
    product::MomentumPolynomial{ComplexRationals},
    target::MomentumPolynomial{ComplexRationals},
    candidates::Vector{MomentumComponent},
    remaining::Dict{Symbol,Int},
    factors::Vector{MomentumComponent},
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
    best_found::Base.RefValue{Bool},
    best_scale::Base.RefValue{ComplexRationals},
    best_text::Base.RefValue{String},
)
    if depth > degree
        valid, scale = _momentum_polynomial_scale(target, product)
        valid || return nothing
        text = _factor_components_string(factors, basis, external, latex)
        if !best_found[] || _display_cost(text) < _display_cost(best_text[])
            best_found[] = true
            best_scale[] = scale
            best_text[] = text
        end
        return nothing
    end
    for index in start:length(candidates)
        component = candidates[index]
        available = get(remaining, component.axis, 0)
        iszero(available) && continue
        remaining[component.axis] = available - 1
        push!(factors, component)
        _search_linear_factorization_rec!(
            index,
            depth + 1,
            degree,
            product * _basis_component_polynomial(component, basis),
            target,
            candidates,
            remaining,
            factors,
            basis,
            external,
            latex,
            best_found,
            best_scale,
            best_text,
        )
        pop!(factors)
        remaining[component.axis] = available
    end
    return nothing
end

function _search_linear_factorization(
    target::MomentumPolynomial{ComplexRationals},
    candidates::Vector{MomentumComponent},
    counts::Dict{Symbol,Int},
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    degree = sum(values(counts))
    degree <= 6 || return false, zero(ComplexRationals), ""
    max_candidates = degree <= 4 ? 24 : 14
    length(candidates) > max_candidates && resize!(candidates, max_candidates)

    remaining = copy(counts)
    identity_poly = MomentumPolynomial(MomentumMonomial(), one(ComplexRationals))
    factors = MomentumComponent[]
    best_found = Ref(false)
    best_scale = Ref(zero(ComplexRationals))
    best_text = Ref("")

    _search_linear_factorization_rec!(
        1,
        1,
        degree,
        identity_poly,
        target,
        candidates,
        remaining,
        factors,
        basis,
        external,
        latex,
        best_found,
        best_scale,
        best_text,
    )
    return best_found[], best_scale[], best_text[]
end

function _expanded_kinematic_string(
    polynomial::MomentumPolynomial{ComplexRationals},
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    rendered = String[]
    for (monomial, coefficient) in polynomial
        monomial_text = _momentum_monomial_string(monomial, basis, external, latex)
        factors = isempty(monomial_text) ? String[] : String[monomial_text]
        push!(rendered, _term_string(coefficient, factors, latex))
    end
    return _wrap_sum(_inline_sum_string(rendered), length(rendered), latex)
end

function _compact_kinematic_string(
    polynomial::MomentumPolynomial{ComplexRationals},
    distribution,
    support::FrequencySupport,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    fallback = _expanded_kinematic_string(polynomial, basis, external, latex)
    expanded = _expanded_kinematic_polynomial(polynomial, basis)
    valid_counts, counts = _axis_counts(expanded)
    valid_counts || return one(ComplexRationals), fallback
    degree = sum(values(counts))
    if iszero(degree)
        isempty(expanded) && return zero(ComplexRationals), ""
        return last(first(expanded)), ""
    end

    momenta = _candidate_momenta(polynomial, distribution, support, basis)
    axes = stable_sort!(collect(keys(counts)))
    candidates = MomentumComponent[]
    for momentum_value in momenta, axis in axes
        push!(candidates, MomentumComponent(momentum_value, axis))
    end
    found, factor_scale, factor_text = _search_linear_factorization(
        expanded, candidates, counts, basis, external, latex
    )
    found || return one(ComplexRationals), fallback

    factor_render = _term_string(factor_scale, String[factor_text], latex)
    if _display_cost(factor_render) < _display_cost(fallback)
        return factor_scale, factor_text
    end
    return one(ComplexRationals), fallback
end

function _rank_one_kinematic(
    group::Vector{Pair{K,OccupationPolynomial{C,S}}}
) where {K,C<:Number,S<:Statistics}
    reference = last(first(group))
    kinematic = MomentumPolynomial{ComplexRationals}()
    for (sector, polynomial) in group
        valid_scale, scale = _polynomial_scale(polynomial, reference)
        valid_scale || return false, kinematic, reference
        valid_coefficient, coefficient = _complex_rational(scale)
        valid_coefficient || return false, kinematic, reference
        kinematic += coefficient * kinematic_factor(sector)
    end
    return true, kinematic, reference
end

function _rank_one_kinematic(
    group::Vector{Pair{K,StatisticalPolynomial{C,S}}}
) where {K,C<:Number,S<:Statistics}
    reference = last(first(group))
    kinematic = MomentumPolynomial{ComplexRationals}()
    for (sector, polynomial) in group
        valid_scale, scale = _polynomial_scale(polynomial, reference)
        valid_scale || return false, kinematic, reference
        valid_coefficient, coefficient = _complex_rational(scale)
        valid_coefficient || return false, kinematic, reference
        kinematic += coefficient * kinematic_factor(sector)
    end
    return true, kinematic, reference
end

function _compact_group_string(group::Vector{Pair{K,P}}, latex::Bool) where {K,P}
    isempty(group) && return "0"
    sector = first(first(group))
    basis = momentum_basis(sector)
    external = external_wigner_momentum(sector)
    support = frequency_support(sector)
    rank_one, kinematic, distribution = _rank_one_kinematic(group)
    rank_one || return _physical_collision_string(group, latex)

    coefficient, kinematic_text = _compact_kinematic_string(
        kinematic, distribution, support, basis, external, latex
    )
    distribution_coefficient, distribution_text = _compact_distribution_string(
        distribution, basis, external, latex
    )
    factors = String[
        _parameter_string(parameters(sector), latex),
        _measure_string(basis, external, latex),
        kinematic_text,
        distribution_text == "1" ? "" : distribution_text,
        _frequency_support_string(support, basis, external, latex),
    ]
    compact = _term_string(coefficient * distribution_coefficient, factors, latex)
    expanded = _physical_collision_string(group, latex)
    return _display_cost(compact) < _display_cost(expanded) ? compact : expanded
end

function _compact_physical_collision_string_impl(
    terms::Dict{K,P}, ::Type{S}, latex::Bool
) where {K,P,S<:Statistics}
    GroupKey = Tuple{ParameterMonomial,MomentumBasis,MomentumVariable,FrequencySupport{S}}
    groups = Dict{GroupKey,Vector{Pair{K,P}}}()
    for (sector, polynomial) in terms
        key = (
            parameters(sector),
            momentum_basis(sector),
            external_wigner_momentum(sector),
            frequency_support(sector),
        )
        group = get!(groups, key) do
            return Pair{K,P}[]
        end
        push!(group, sector => polynomial)
    end

    rendered = String[]
    for group in values(groups)
        push!(rendered, _compact_group_string(group, latex))
    end
    stable_sort!(rendered)
    return _sum_string(rendered, latex)
end

function _compact_physical_collision_string(
    terms::Dict{ReducedCollisionSector{S},StatisticalPolynomial{C,S}}, latex::Bool
) where {C<:Number,S<:Statistics}
    return _compact_physical_collision_string_impl(terms, S, latex)
end

function _compact_physical_collision_string(
    terms::Dict{ReducedCollisionSector{S},OccupationPolynomial{C,S}}, latex::Bool
) where {C<:Number,S<:Statistics}
    return _compact_physical_collision_string_impl(terms, S, latex)
end

function _compact_physical_collision_string(
    terms::Dict{CollisionKernelSector{S},OccupationPolynomial{C,S}}, latex::Bool
) where {C<:Number,S<:Statistics}
    return _compact_physical_collision_string_impl(terms, S, latex)
end

function Base.show(
    io::IO, ::MIME"text/plain", result::ReducedFrequencyCollision{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    _show_stage_plain(io, "Reduced causal-frequency collision", result)
    write(
        io,
        "\n  I_reg(k) = ",
        _compact_physical_collision_string(reduced_regular_terms(result), false),
    )
    write(io, "\n  ", _blocked_summary(result, false))
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/latex", result::ReducedFrequencyCollision{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return _latex_display(io) do
        write(
            io,
            "\\begin{aligned}\nI_{\\mathrm{reg}}(k)={}&",
            _compact_physical_collision_string(reduced_regular_terms(result), true),
            "\\\\\n&",
            _blocked_summary(result, true),
            "\n\\end{aligned}",
        )
        return nothing
    end
end

function Base.show(
    io::IO, ::MIME"text/plain", result::OccupationReducedExpression{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    _show_stage_plain(io, "Occupation-reduced regular collision", result)
    write(
        io,
        "\n  C_n^reg(k) = ",
        _compact_physical_collision_string(occupation_reduced_terms(result), false),
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/latex", result::OccupationReducedExpression{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return _latex_display(io) do
        write(
            io,
            "\\begin{aligned}\nC_n^{\\mathrm{reg}}(k)={}&",
            _compact_physical_collision_string(occupation_reduced_terms(result), true),
            "\n\\end{aligned}",
        )
        return nothing
    end
end

function Base.show(
    io::IO, ::MIME"text/plain", result::LoopQuotientedExpression{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    _show_stage_plain(io, "Loop-quotiented regular collision", result)
    write(
        io,
        "\n  C_n^quot(k) = ",
        _compact_physical_collision_string(loop_quotient_terms(result), false),
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/latex", result::LoopQuotientedExpression{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return _latex_display(io) do
        write(
            io,
            "\\begin{aligned}\nC_n^{\\mathrm{quot}}(k)={}&",
            _compact_physical_collision_string(loop_quotient_terms(result), true),
            "\n\\end{aligned}",
        )
        return nothing
    end
end

function Base.show(
    io::IO, ::MIME"text/plain", kernel::CollisionKernel{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    _show_stage_plain(io, "Collision kernel", kernel)
    write(
        io,
        "\n  C_n(k) = ",
        _compact_physical_collision_string(collision_kernel_terms(kernel), false),
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/latex", kernel::CollisionKernel{C,S,G,Ctx}
) where {C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext}
    return _latex_display(io) do
        write(
            io,
            "\\begin{aligned}\nC_n(k)={}&",
            _compact_physical_collision_string(collision_kernel_terms(kernel), true),
            "\n\\end{aligned}",
        )
        return nothing
    end
end
