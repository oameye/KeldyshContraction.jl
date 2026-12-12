const TYPST_SYMBOLS = Dict{Symbol,String}(
    :α => "alpha",
    :β => "beta",
    :γ => "gamma",
    :δ => "delta",
    :ϵ => "epsilon.alt",
    :ε => "epsilon",
    :ζ => "zeta",
    :η => "eta",
    :θ => "theta",
    :ϑ => "theta.alt",
    :ι => "iota",
    :κ => "kappa",
    :λ => "lambda",
    :μ => "mu",
    :ν => "nu",
    :ξ => "xi",
    :π => "pi",
    :ϖ => "pi.alt",
    :ρ => "rho",
    :ϱ => "rho.alt",
    :σ => "sigma",
    :ς => "sigma.alt",
    :τ => "tau",
    :υ => "upsilon",
    :ϕ => "phi",
    :φ => "phi.alt",
    :χ => "chi",
    :ψ => "psi",
    :ω => "omega",
    :Γ => "Gamma",
    :Δ => "Delta",
    :Θ => "Theta",
    :Λ => "Lambda",
    :Ξ => "Xi",
    :Π => "Pi",
    :Σ => "Sigma",
    :Υ => "Upsilon",
    :Φ => "Phi",
    :Ψ => "Psi",
    :Ω => "Omega",
)

function write_typst_symbol(io::IO, symbol::Symbol)::Nothing
    if haskey(TYPST_SYMBOLS, symbol)
        write(io, TYPST_SYMBOLS[symbol])
    else
        write(io, string(symbol))
    end
    return nothing
end

function write_typst_derivatives(io::IO, field::Field)::Nothing
    for axis in derivative_multiindex(field)
        write(io, "diff_")
        write_typst_symbol(io, axis)
        write(io, " ")
    end
    return nothing
end

function write_typst_regularisation(io::IO, field::Field)::Nothing
    reg = Int(regularisation(field))
    if reg == 1
        write(io, "^+")
    elseif reg == -1
        write(io, "^-")
    end
    return nothing
end

"""
    write_typst(io::IO, x) -> Nothing

Write a Typst math representation of `x` directly to `io` without enclosing `\$` delimiters.
"""
function write_typst(io::IO, field::Field{Boson})::Nothing
    write_typst_derivatives(io, field)
    component = is_classical(field) ? "c" : "P"
    has_reg = Int(regularisation(field)) != 0
    if is_barred(field)
        write(io, "overline(")
        write_typst_symbol(io, name(field))
        write(io, "^", component, ")")
    elseif has_reg
        write(io, "(")
        write_typst_symbol(io, name(field))
        write(io, "^", component, ")")
    else
        write_typst_symbol(io, name(field))
        write(io, "^", component)
    end
    write_typst_regularisation(io, field)
    return nothing
end

function write_typst(io::IO, field::Field{Fermion})::Nothing
    write_typst_derivatives(io, field)
    component = is_one(field) ? "1" : "2"
    has_reg = Int(regularisation(field)) != 0
    if is_barred(field)
        write(io, "overline(")
        write_typst_symbol(io, name(field))
        write(io, "^", component, ")")
    elseif has_reg
        write(io, "(")
        write_typst_symbol(io, name(field))
        write(io, "^", component, ")")
    else
        write_typst_symbol(io, name(field))
        write(io, "^", component)
    end
    write_typst_regularisation(io, field)
    return nothing
end

function write_typst(io::IO, field::Field{Mixed})::Nothing
    return if is_bosonic(field)
        write_typst(io, _as_boson_field(field))
    else
        write_typst(io, _as_fermion_field(field))
    end
end

function write_typst_number(io::IO, x::Rational)::Nothing
    if denominator(x) == 1
        show(io, numerator(x))
    else
        write(io, "frac(", string(numerator(x)), ", ", string(denominator(x)), ")")
    end
    return nothing
end

function write_typst_number(io::IO, x::Real)::Nothing
    show(io, x)
    return nothing
end

function write_typst_number(io::IO, x::Complex)::Nothing
    re = real(x)
    im_part = imag(x)
    if iszero(im_part)
        write_typst_number(io, re)
    elseif iszero(re)
        if isone(im_part)
            write(io, "i")
        elseif isone(-im_part)
            write(io, "-i")
        else
            write_typst_number(io, im_part)
            write(io, " i")
        end
    else
        write(io, "(")
        write_typst_number(io, re)
        if im_part < 0
            write(io, " - ")
            write_typst_number(io, -im_part)
        else
            write(io, " + ")
            write_typst_number(io, im_part)
        end
        write(io, " i)")
    end
    return nothing
end

function write_typst_number(io::IO, x::Number)::Nothing
    show(io, x)
    return nothing
end

function write_typst_qmul(io::IO, coefficient, fields)::Nothing
    if isempty(fields)
        write_typst_number(io, coefficient)
        return nothing
    end

    if !SymbolicUtils._isone(coefficient)
        if SymbolicUtils._isone(-coefficient)
            write(io, "- ")
        else
            write_typst_number(io, coefficient)
            write(io, " ")
        end
    end
    for (i, field) in enumerate(fields)
        i > 1 && write(io, " ")
        write_typst(io, field)
    end
    return nothing
end

function write_typst(io::IO, term::QMul)::Nothing
    write_typst_qmul(io, term.arg_c, term.args_nc)
    return nothing
end

_typst_negative_coeff(x::LatexOrderedReal) = x < 0
function _typst_negative_coeff(x::Complex{T}) where {T<:LatexOrderedReal}
    re, im_part = real(x), imag(x)
    return (iszero(im_part) && re < 0) || (iszero(re) && im_part < 0)
end
_typst_negative_coeff(::Number) = false

function write_typst(io::IO, sum::QAdd)::Nothing
    for (i, term) in enumerate(sum.arguments)
        coefficient = term.arg_c
        if _typst_negative_coeff(coefficient)
            write(io, isone(i) ? "- " : " - ")
            write_typst_qmul(io, -coefficient, term.args_nc)
        else
            i > 1 && write(io, " + ")
            write_typst_qmul(io, coefficient, term.args_nc)
        end
    end
    return nothing
end

function write_typst_position(io::IO, position::Position, reg::Regularisation.T)::Nothing
    if is_in(position)
        write(io, "x_2")
    elseif is_out(position)
        write(io, "x_1")
    else
        write(io, "y_", string(Int(index(position))))
    end
    if reg === Regularisation.Plus
        write(io, "^+")
    elseif reg === Regularisation.Minus
        write(io, "^-")
    end
    return nothing
end

function write_typst(io::IO, momentum::Momentum)::Nothing
    if iszero(momentum.index)
        write(io, "k")
    else
        write(io, "q_", string(Int(momentum.index)))
    end
    return nothing
end

function write_typst(io::IO, momenta::Momenta)::Nothing
    if length(momenta.prefactors) == 1 && iszero(momenta.prefactors[1])
        write(io, "0")
        return nothing
    end
    for (i, (prefactor, momentum)) in enumerate(zip(momenta.prefactors, momenta.momenta))
        if i > 1
            write(io, prefactor < 0 ? " - " : " + ")
        elseif prefactor < 0
            write(io, "-")
        end
        ap = abs(prefactor)
        if !isone(ap)
            write(io, string(ap), " ")
        end
        write_typst(io, momentum)
    end
    return nothing
end

function write_typst(io::IO, edge::Edge)::Nothing
    type = propagator_type(edge)
    write(io, is_spectral(type) ? "A" : "G")
    if is_retarded(type)
        write(io, "^R")
    elseif is_advanced(type)
        write(io, "^A")
    elseif is_keldysh(type)
        write(io, "^K")
    end
    write(io, "(")
    if has_momenta(edge)
        write_typst(io, edge.momenta)
    else
        out, in = positions(edge)
        r2, r1 = regularisations(edge)
        write_typst_position(io, out, r2)
        write(io, ", ")
        write_typst_position(io, in, r1)
    end
    write(io, ")")
    return nothing
end

function write_typst(io::IO, diagram::Diagram)::Nothing
    for (i, edge) in enumerate(contractions(diagram))
        i > 1 && write(io, " ")
        write_typst(io, edge)
    end
    return nothing
end

function write_typst_diagram_term(io::IO, diagram::Diagram, coefficient)::Nothing
    if isempty(diagram)
        write_typst_number(io, coefficient)
        return nothing
    end
    if !SymbolicUtils._isone(coefficient)
        write_typst_number(io, coefficient)
        write(io, " ")
    end
    write_typst(io, diagram)
    return nothing
end

function write_typst(io::IO, diagrams::Diagrams)::Nothing
    if isempty(diagrams.diagrams)
        write(io, "0")
        return nothing
    end
    entries = collect(diagrams.diagrams)
    for (i, (diagram, coefficient)) in enumerate(entries)
        if _typst_negative_coeff(coefficient)
            write(io, isone(i) ? "- " : " - ")
            write_typst_diagram_term(io, diagram, -coefficient)
        else
            i > 1 && write(io, " + ")
            write_typst_diagram_term(io, diagram, coefficient)
        end
    end
    return nothing
end

function write_typst(io::IO, L::InteractionLagrangian)::Nothing
    write_typst(io, L.lagrangian)
    return nothing
end

function Base.show(io::IO, ::MIME"text/typst", x::T_LATEX)::Nothing
    write(io, "\$")
    write_typst(io, x)
    write(io, "\$")
    return nothing
end

function Base.show(io::IO, ::MIME"text/typst", L::InteractionLagrangian)::Nothing
    write(io, "\$")
    write_typst(io, L)
    write(io, "\$")
    return nothing
end

"""
    latex_string(x) -> String

Return the LaTeX math representation of `x` as a `String` without enclosing `\$` delimiters.
Delegates directly to [`write_latex`](@ref).
"""
function latex_string(x)::String
    io = IOBuffer()
    write_latex(io, x)
    return String(take!(io))
end

"""
    typst_string(x) -> String

Return the Typst math representation of `x` as a `String` without enclosing `\$` delimiters.
Delegates directly to [`write_typst`](@ref).
"""
function typst_string(x)::String
    io = IOBuffer()
    write_typst(io, x)
    return String(take!(io))
end
