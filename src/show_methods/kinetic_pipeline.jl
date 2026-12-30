# Physics-facing displays for the staged kinetic compiler.
#
# The early diagrammatic stages are summarized by their physical representation. Once the
# collision expression exists, displays render the actual routed integrand rather than a
# description of the compiler pass that produced it.

function _show_stage_plain(io::IO, label::AbstractString, x)
    st = if applicable(target_family, x)
        is_bosonic(target_family(x)) ? :Boson : :Fermion
    else
        nameof(statistics(x))
    end
    print(io, label, " (order=", order(x), ", statistics=", st, ", parameter=")
    show(io, parameters(x))
    print(io, ")")
    return nothing
end

function _latex_display(writer, io::IO)
    write(io, "\$\$\n")
    writer()
    write(io, "\n\$\$")
    return nothing
end

function write_latex_number(io::IO, x::Real)
    if x isa Rational
        if isone(denominator(x))
            write(io, string(numerator(x)))
        elseif x < 0
            write(io, "-\\frac{", string(-numerator(x)), "}{", string(denominator(x)), "}")
        else
            write(io, "\\frac{", string(numerator(x)), "}{", string(denominator(x)), "}")
        end
    else
        write(io, string(x))
    end
    return nothing
end

function write_latex_number(io::IO, x::Complex)
    re, imv = real(x), imag(x)
    if iszero(imv)
        write_latex_number(io, re)
    elseif iszero(re)
        if imv == 1
            write(io, "i")
        elseif imv == -1
            write(io, "-i")
        else
            write_latex_number(io, imv)
            write(io, " i")
        end
    else
        write(io, "(")
        write_latex_number(io, re)
        write(io, imv >= 0 ? " + " : " - ")
        av = abs(imv)
        av == 1 || write_latex_number(io, av)
        write(io, " i)")
    end
    return nothing
end

function write_latex_symbol(io::IO, symbol::Symbol)
    write(io, _emit_symbol(LatexMath(), symbol))
    return nothing
end

function _display_real_plain(io::IO, x::Real)::Nothing
    if x isa Rational
        if denominator(x) == 1
            write(io, string(numerator(x)))
        else
            write(io, string(numerator(x)), "/", string(denominator(x)))
        end
    else
        show(io, x)
    end
    return nothing
end

function _display_number(x::Number, latex::Bool)::String
    if latex
        io = IOBuffer()
        write_latex_number(io, x)
        return String(take!(io))
    end
    if x isa Complex
        re, imv = real(x), imag(x)
        iszero(imv) && return _display_number(re, false)
        io = IOBuffer()
        if iszero(re)
            if imv == 1
                write(io, "im")
            elseif imv == -1
                write(io, "-im")
            elseif imv isa Rational && denominator(imv) != 1
                if imv < 0
                    write(
                        io,
                        "-(",
                        string(-numerator(imv)),
                        "/",
                        string(denominator(imv)),
                        ")*im",
                    )
                else
                    write(
                        io,
                        "(",
                        string(numerator(imv)),
                        "/",
                        string(denominator(imv)),
                        ")*im",
                    )
                end
            else
                _display_real_plain(io, imv)
                write(io, "*im")
            end
        else
            write(io, "(")
            _display_real_plain(io, re)
            write(io, imv >= 0 ? " + " : " - ")
            av = abs(imv)
            if av == 1
                write(io, "im")
            elseif av isa Rational && denominator(av) != 1
                write(io, "(", string(numerator(av)), "/", string(denominator(av)), ")*im")
            else
                _display_real_plain(io, av)
                write(io, "*im")
            end
            write(io, ")")
        end
        return String(take!(io))
    end
    io = IOBuffer()
    if x isa Real
        _display_real_plain(io, x)
    else
        show(io, x)
    end
    return String(take!(io))
end

function _display_symbol(symbol::Symbol, latex::Bool)
    latex || return string(symbol)
    io = IOBuffer()
    write_latex_symbol(io, symbol)
    return String(take!(io))
end

function _parameter_string(parameter::ParameterMonomial, latex::Bool)
    isempty(parameter.powers) && return ""
    factors = String[]
    for power in parameter.powers
        base = _display_symbol(power.name, latex)
        if power.exponent == 1
            push!(factors, base)
        elseif latex
            push!(factors, base * "^{" * string(power.exponent) * "}")
        else
            push!(factors, base * "^" * string(power.exponent))
        end
    end
    return join(factors, latex ? "\\," : " ")
end

function _momentum_label(
    basis::MomentumBasis, external::MomentumVariable, slot::Int, latex::Bool
)
    external_slot = _external_basis_index(basis, external)
    slot == external_slot && return "k"
    loop_slots = _loop_basis_indices(basis, external)
    ordinal = findfirst(==(slot), loop_slots)
    ordinal === nothing && return "q?"
    length(loop_slots) == 1 && return "q"
    return latex ? "q_{" * string(ordinal) * "}" : "q" * string(ordinal)
end

function _linear_momentum_string(
    momentum::LinearMomentum, basis::MomentumBasis, external::MomentumVariable, latex::Bool
)
    terms = String[]
    for slot in eachindex(momentum.coefficients)
        coefficient = momentum[slot]
        iszero(coefficient) && continue
        label = _momentum_label(basis, external, slot, latex)
        magnitude = abs(coefficient)
        if magnitude == 1
            body = label
        else
            multiplication = latex ? "\\," : "*"
            body = _display_number(magnitude, latex) * multiplication * label
        end
        push!(terms, coefficient < 0 ? "-" * body : body)
    end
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

function _component_string(
    component::MomentumComponent,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    momentum_text = _linear_momentum_string(component.momentum, basis, external, latex)
    nonzero_slots = findall(value -> !iszero(value), component.momentum.coefficients)
    simple =
        length(nonzero_slots) == 1 && component.momentum[first(nonzero_slots)] == 1 // 1
    axis = _display_symbol(component.axis, latex)

    if simple && latex
        slot = first(nonzero_slots)
        external_slot = _external_basis_index(basis, external)
        slot == external_slot && return "k_{" * axis * "}"

        loop_slots = _loop_basis_indices(basis, external)
        ordinal = findfirst(==(slot), loop_slots)
        ordinal === nothing && return "\\left(" * momentum_text * "\\right)_{" * axis * "}"
        if length(loop_slots) == 1
            return "q_{" * axis * "}"
        end
        return "q_{" * string(ordinal) * "," * axis * "}"
    elseif simple
        return momentum_text * "_" * axis
    elseif latex
        return "\\left(" * momentum_text * "\\right)_{" * axis * "}"
    end
    return "(" * momentum_text * ")_" * axis
end

function _grouped_factor_strings(render, factors)
    out = String[]
    i = 1
    while i <= length(factors)
        factor = factors[i]
        multiplicity = 1
        while i + multiplicity <= length(factors)
            factors[i + multiplicity] == factor || break
            multiplicity += 1
        end
        text = render(factor)
        if multiplicity > 1
            text *= "^" * string(multiplicity)
        end
        push!(out, text)
        i += multiplicity
    end
    return out
end

function _momentum_monomial_string(
    monomial::MomentumMonomial,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    factors = _grouped_factor_strings(monomial.factors) do component
        return _component_string(component, basis, external, latex)
    end
    return join(factors, latex ? "\\," : " ")
end

_family_string(family::FieldFamily, latex::Bool) = _display_symbol(name(family), latex)

function _regulator_label(shift::Int)
    iszero(shift) && return ""
    shift == 1 && return "+"
    shift == -1 && return "-"
    return shift > 0 ? "+" * string(shift) : string(shift)
end

function _regulated_family_string(family::FieldFamily, shift::Int, latex::Bool)
    family_text = _family_string(family, latex)
    regulator = _regulator_label(shift)
    isempty(regulator) && return family_text
    return family_text * "," * regulator
end

function _distribution_atom_string(
    prefix::String,
    family::FieldFamily,
    momentum::LinearMomentum,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    family_text = _family_string(family, latex)
    momentum_text = _linear_momentum_string(momentum, basis, external, latex)
    if latex
        return prefix * "_{" * family_text * "}\\!\\left(" * momentum_text * "\\right)"
    end
    return prefix * "_" * family_text * "(" * momentum_text * ")"
end

function _statistical_monomial_string(
    monomial::StatisticalMonomial,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    factors = _grouped_factor_strings(monomial.factors) do atom
        return _distribution_atom_string(
            "F", atom.family, atom.momentum, basis, external, latex
        )
    end
    return join(factors, latex ? "\\," : " ")
end

function _occupation_monomial_string(
    monomial::OccupationMonomial,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    factors = _grouped_factor_strings(monomial.factors) do atom
        return _distribution_atom_string(
            "n", atom.family, atom.momentum, basis, external, latex
        )
    end
    return join(factors, latex ? "\\," : " ")
end

function _energy_form_string(
    form::EnergyForm, basis::MomentumBasis, external::MomentumVariable, latex::Bool
)
    terms = String[]
    for (atom, coefficient) in form
        family_text = _family_string(atom.family, latex)
        momentum_text = _linear_momentum_string(atom.momentum, basis, external, latex)
        if latex
            energy =
                "\\varepsilon_{" * family_text * "}\\!\\left(" * momentum_text * "\\right)"
        else
            energy = "ε_" * family_text * "(" * momentum_text * ")"
        end
        magnitude = abs(coefficient)
        if magnitude == 1
            body = energy
        else
            multiplication = latex ? "\\," : "*"
            body = _display_number(magnitude, latex) * multiplication * energy
        end
        push!(terms, coefficient < 0 ? "-" * body : body)
    end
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

function _frequency_support_string(
    support::FrequencySupport, basis::MomentumBasis, external::MomentumVariable, latex::Bool
)
    factors = String[]
    for shell in support.shells
        energy = _energy_form_string(shell.energy, basis, external, latex)
        if latex
            push!(factors, "\\delta\\!\\left(" * energy * "\\right)")
        else
            push!(factors, "δ(" * energy * ")")
        end
    end
    for pv in support.principal_values
        energy = _energy_form_string(pv.energy, basis, external, latex)
        if latex
            push!(factors, "\\operatorname{PV}\\!\\left(\\frac{1}{" * energy * "}\\right)")
        else
            push!(factors, "PV(1/(" * energy * "))")
        end
    end
    return join(factors, latex ? "\\," : " ")
end

function _measure_string(basis::MomentumBasis, external::MomentumVariable, latex::Bool)
    loops = _loop_basis_indices(basis, external)
    labels = [_momentum_label(basis, external, slot, latex) for slot in loops]
    if latex
        return join(["\\int_{" * label * "}" for label in labels])
    end
    return join(["∫_" * label for label in labels], " ")
end

function _term_string(coefficient::Number, factors::Vector{String}, latex::Bool)
    separator = latex ? "\\," : " "
    iszero(coefficient) && return "0"
    nonempty_factors = [factor for factor in factors if !isempty(factor)]
    body = join(nonempty_factors, separator)
    isempty(body) && return _display_number(coefficient, latex)
    isone(coefficient) && return body
    isone(-coefficient) && return "-" * body
    return _display_number(coefficient, latex) * separator * body
end

function _sum_string(all_terms::Vector{String}, latex::Bool)
    terms = [term for term in all_terms if term != "0"]
    isempty(terms) && return "0"
    separator = latex ? "\\\\\n&{}" : "\n    "
    out = first(terms)
    for term in Iterators.drop(terms, 1)
        if startswith(term, "-")
            out *= separator * "- " * term[2:end]
        else
            out *= separator * "+ " * term
        end
    end
    return out
end

function _polynomial_monomial_string(
    monomial::StatisticalMonomial,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    return _statistical_monomial_string(monomial, basis, external, latex)
end

function _polynomial_monomial_string(
    monomial::OccupationMonomial,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    return _occupation_monomial_string(monomial, basis, external, latex)
end

function _physical_collision_string(terms, latex::Bool)
    rendered = String[]
    for (sector, polynomial) in terms
        basis = momentum_basis(sector)
        external = external_wigner_momentum(sector)
        parameter_text = _parameter_string(parameters(sector), latex)
        measure_text = _measure_string(basis, external, latex)
        support_text = _frequency_support_string(
            frequency_support(sector), basis, external, latex
        )
        for (kinematic, kinematic_coefficient) in kinematic_factor(sector)
            kinematic_text = _momentum_monomial_string(kinematic, basis, external, latex)
            for (monomial, polynomial_coefficient) in polynomial
                coefficient = kinematic_coefficient * polynomial_coefficient
                iszero(coefficient) && continue
                polynomial_text = _polynomial_monomial_string(
                    monomial, basis, external, latex
                )
                factors = String[
                    parameter_text,
                    measure_text,
                    kinematic_text,
                    polynomial_text,
                    support_text,
                ]
                push!(rendered, _term_string(coefficient, factors, latex))
            end
        end
    end
    return _sum_string(rendered, latex)
end

function _sd_line_string(
    line::KineticLine,
    kind::SpectralDispersiveKind,
    basis::MomentumBasis,
    external::MomentumVariable,
    latex::Bool,
)
    prefix = kind === CollisionSpectral ? "A" : "D"
    shift = Int(regularization_shift(line))
    family = _regulated_family_string(line.family, shift, latex)
    momentum_text = _linear_momentum_string(momentum(line), basis, external, latex)
    if latex
        return prefix * "_{" * family * "}\\!\\left(" * momentum_text * "\\right)"
    end
    return prefix * "_" * family * "(" * momentum_text * ")"
end

function _sd_expression_terms(
    collision::SpectralDispersiveCollision,
    expression::SpectralDispersiveExpression,
    include_external::Bool,
    latex::Bool,
)
    rendered = String[]
    parameter_text = _parameter_string(parameters(collision), latex)
    for (term, source_coefficient) in expression
        basis = momentum_basis(term)
        external = external_wigner_momentum(term)
        measure_text = _measure_string(basis, external, latex)
        lines = kinetic_lines(term.carrier)
        kinds = spectral_dispersive_kinds(term)
        line_factors = String[]
        if include_external
            external_slot = _external_basis_index(basis, external)
            external_momentum = basis_momentum(basis, external_slot)
            push!(
                line_factors,
                _distribution_atom_string(
                    "F", target_family(collision), external_momentum, basis, external, latex
                ),
            )
        end
        for i in eachindex(lines)
            line = lines[i]
            if statistical_weight(line) === DistributionWeight
                push!(
                    line_factors,
                    _distribution_atom_string(
                        "F", line.family, momentum(line), basis, external, latex
                    ),
                )
            end
            push!(line_factors, _sd_line_string(line, kinds[i], basis, external, latex))
        end
        for (kinematic, kinematic_coefficient) in kinematic_factor(term)
            coefficient = source_coefficient * kinematic_coefficient
            iszero(coefficient) && continue
            kinematic_text = _momentum_monomial_string(kinematic, basis, external, latex)
            factors = vcat(
                String[parameter_text, measure_text, kinematic_text], line_factors
            )
            push!(rendered, _term_string(coefficient, factors, latex))
        end
    end
    return rendered
end

function _spectral_dispersive_string(collision::SpectralDispersiveCollision, latex::Bool)
    rendered = String[]
    append!(
        rendered, _sd_expression_terms(collision, collision_offset(collision), false, latex)
    )
    append!(
        rendered,
        _sd_expression_terms(
            collision, collision_distribution_coefficient(collision), true, latex
        ),
    )
    return _sum_string(rendered, latex)
end

function _blocked_summary(result::ReducedFrequencyCollision, latex::Bool)
    blocked = reduced_blocked_terms(result)
    unresolved = reduced_trotter_terms(result)
    if latex
        return "N_{\\mathrm{blocked}}=" *
               string(length(blocked)) *
               ",\\qquad N_{\\mathrm{Trotter}}=" *
               string(length(unresolved))
    end
    return "causal blockers: " *
           string(length(blocked)) *
           "\n  unresolved Trotter states: " *
           string(length(unresolved))
end

function Base.show(io::IO, ::MIME"text/plain", collision::SpectralDispersiveCollision)
    _show_stage_plain(io, "Spectral/dispersive collision", collision)
    write(io, "\n  I_coll(k) = ", _spectral_dispersive_string(collision, false))
    return nothing
end

function Base.show(io::IO, C::CollisionKernel)
    print(
        io,
        "CollisionKernel(order=",
        order(C),
        ", target=",
        name(target_family(C)),
        ", sectors=",
        length(C),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/latex", collision::SpectralDispersiveCollision)
    return _latex_display(io) do
        write(
            io,
            "\\begin{aligned}\nI_{\\mathrm{coll}}(k)={}&",
            _spectral_dispersive_string(collision, true),
            "\n\\end{aligned}",
        )
        return nothing
    end
end

function _count_fw_kinds(expr::FiniteWidthFrequencyExpression)::NTuple{3,Int}
    n_fac = 0
    n_conv = 0
    n_unsup = 0
    for (term, _) in expr
        kind = finite_width_reduction_kind(term)
        if kind === FiniteWidthFactorized
            n_fac += 1
        elseif kind === FiniteWidthConvolution
            n_conv += 1
        else
            n_unsup += 1
        end
    end
    return (n_fac, n_conv, n_unsup)
end

function Base.show(io::IO, c::FiniteWidthFrequencyCollision)
    print(
        io,
        "FiniteWidthFrequencyCollision(order=",
        order(c),
        ", target=",
        name(target_family(c)),
        ", offset_terms=",
        length(collision_offset(c)),
        ", dist_terms=",
        length(collision_distribution_coefficient(c)),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::FiniteWidthFrequencyCollision)
    _show_stage_plain(io, "Finite-width frequency collision", c)
    off = collision_offset(c)
    dist = collision_distribution_coefficient(c)
    of, oc, ou = _count_fw_kinds(off)
    df, dc, du = _count_fw_kinds(dist)
    print(
        io,
        "\n  target: ",
        name(target_family(c)),
        "\n  offset I_0: ",
        length(off),
        " terms (factorized=",
        of,
        ", convolution=",
        oc,
        ", unsupported=",
        ou,
        ")",
        "\n  distribution coeff I_1: ",
        length(dist),
        " terms (factorized=",
        df,
        ", convolution=",
        dc,
        ", unsupported=",
        du,
        ")",
    )
    return nothing
end

function Base.show(io::IO, c::FiniteWidthEvaluatedCollision)
    off = collision_offset(c)
    dist = collision_distribution_coefficient(c)
    n_res =
        length(finite_width_resolved_terms(off)) + length(finite_width_resolved_terms(dist))
    n_unsup =
        length(finite_width_unsupported_terms(off)) +
        length(finite_width_unsupported_terms(dist))
    print(
        io,
        "FiniteWidthEvaluatedCollision(order=",
        order(c),
        ", target=",
        name(target_family(c)),
        ", resolved=",
        n_res,
        ", unsupported=",
        n_unsup,
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::FiniteWidthEvaluatedCollision)
    _show_stage_plain(io, "Finite-width evaluated collision", c)
    off = collision_offset(c)
    dist = collision_distribution_coefficient(c)
    print(
        io,
        "\n  target: ",
        name(target_family(c)),
        "\n  offset I_0: resolved=",
        length(finite_width_resolved_terms(off)),
        ", unsupported=",
        length(finite_width_unsupported_terms(off)),
        "\n  distribution coeff I_1: resolved=",
        length(finite_width_resolved_terms(dist)),
        ", unsupported=",
        length(finite_width_unsupported_terms(dist)),
    )
    return nothing
end

function Base.show(
    io::IO, c::AffineCollision{Expr,C,S,G,Ctx,Tag}
) where {Expr,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    print(
        io,
        "AffineCollision{:",
        Tag,
        "}(order=",
        order(c),
        ", target=",
        name(target_family(c)),
        ", offset_terms=",
        length(collision_offset(c)),
        ", dist_terms=",
        length(collision_distribution_coefficient(c)),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", c::AffineCollision{Expr,C,S,G,Ctx,Tag}
) where {Expr,C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    _show_stage_plain(io, string("Affine collision (:", Tag, ")"), c)
    print(
        io,
        "\n  target: ",
        name(target_family(c)),
        "\n  offset I_0: ",
        length(collision_offset(c)),
        " terms",
        "\n  distribution coeff I_1: ",
        length(collision_distribution_coefficient(c)),
        " terms",
    )
    return nothing
end

function _linearization_mode_label(::Type{FixedFrequencyMode})
    return "Finite-width collision linearization (fixed frequency)"
end
function _linearization_mode_label(::Type{ExternalSpectralMode})
    return "Finite-width collision linearization (external spectral)"
end
function _linearization_mode_label(::Type{M}) where {M<:AbstractLinearizationMode}
    return string("Finite-width collision linearization (", nameof(M), ")")
end

function Base.show(
    io::IO, r::FiniteWidthLinearization{C,S,G,Ctx,Mode}
) where {
    C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Mode<:AbstractLinearizationMode
}
    n_unsup = length(r.unsupported_offset) + length(r.unsupported_distribution)
    print(
        io,
        "FiniteWidthLinearization{",
        nameof(Mode),
        "}(order=",
        order(r),
        ", target=",
        name(target_family(r)),
        ", terms=",
        length(r.terms),
        ", unsupported=",
        n_unsup,
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", r::FiniteWidthLinearization{C,S,G,Ctx,Mode}
) where {
    C<:Number,S<:Statistics,G,Ctx<:AbstractWignerContext,Mode<:AbstractLinearizationMode
}
    label = _linearization_mode_label(Mode)
    _show_stage_plain(io, label, r)
    print(
        io,
        "\n  target: ",
        name(target_family(r)),
        "\n  resolved terms: ",
        length(r.terms),
        " (occupation=",
        length(r.occupation),
        ", spectral=",
        length(r.spectral),
        ")",
        "\n  unsupported: offset=",
        length(r.unsupported_offset),
        ", distribution=",
        length(r.unsupported_distribution),
    )
    return nothing
end

function Base.show(io::IO, k::BackgroundLinearizedCollisionKernel)
    print(
        io,
        "BackgroundLinearizedCollisionKernel(order=",
        order(k),
        ", target=",
        name(target_family(k)),
        ", sectors=",
        length(k),
        ")",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", k::BackgroundLinearizedCollisionKernel)
    _show_stage_plain(io, "Background-linearized collision kernel", k)
    n_channels = 0
    for (_, lin) in background_linearized_collision_terms(k)
        n_channels += length(lin)
    end
    print(
        io,
        "\n  target: ",
        name(target_family(k)),
        "\n  sectors: ",
        length(k),
        ", variation channels: ",
        n_channels,
    )
    return nothing
end

function Base.show(
    io::IO, k::CollisionKernelData{K,V,S,G,Ctx,Tag}
) where {K,V,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    print(
        io,
        "CollisionKernelData{:",
        Tag,
        "}(order=",
        order(k),
        ", target=",
        name(target_family(k)),
        ", sectors=",
        length(k),
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", k::CollisionKernelData{K,V,S,G,Ctx,Tag}
) where {K,V,S<:Statistics,G,Ctx<:AbstractWignerContext,Tag}
    _show_stage_plain(io, string("Collision kernel data (:", Tag, ")"), k)
    print(io, "\n  target: ", name(target_family(k)), "\n  sectors: ", length(k))
    return nothing
end

function Base.show(io::IO, M::ProjectedCollisionMatrix{V}) where {V<:Number}
    nr, nc = size(M.values)
    print(
        io,
        "ProjectedCollisionMatrix{",
        V,
        "}(",
        nr,
        "x",
        nc,
        ", left=",
        M.left,
        ", right=",
        M.right,
        ")",
    )
    return nothing
end

function Base.show(
    io::IO, ::MIME"text/plain", M::ProjectedCollisionMatrix{V}
) where {V<:Number}
    nr, nc = size(M.values)
    print(
        io,
        nr,
        "x",
        nc,
        " ProjectedCollisionMatrix{",
        V,
        "}\n  left:  ",
        M.left,
        "\n  right: ",
        M.right,
    )
    for r in 1:nr
        print(io, "\n  [")
        for c in 1:nc
            c > 1 && print(io, "  ")
            show(io, M.values[r, c])
        end
        print(io, "]")
    end
    return nothing
end

function Base.show(io::IO, p::CollisionMomentProjection)
    print(io, "CollisionMomentProjection(moment=")
    show(io, p.moment)
    print(io, ", collision=")
    show(io, p.collision)
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::CollisionMomentProjection)
    print(io, "CollisionMomentProjection\n  moment: ")
    show(io, p.moment)
    print(io, "\n  collision: ")
    show(io, p.collision)
    return nothing
end
