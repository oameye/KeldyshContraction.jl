# Symbolic atoms of the expression-first Keldysh algebra:
# - Coupling parameters (`Param`, `@params`)
# - Uniform / background c-number fields (`CFieldFamily`, `CFieldAtom`, `@cfields`)
# - Discrete spacetime site coordinates & non-local kernels (`CoordExpr`, `@coords`, `Kernel`, `KernelFactor`)
# - First-class contour branches (`FieldBranch`) and `FieldAtom`

#########################
#  FieldBranch
#########################

"""
First-class Keldysh contour branch stored by frontend `FieldAtom` and `CFieldAtom`.
`Unbranched` represents a microscopic operator before contour doubling; `Forward` (`+`)
and `Backward` (`-`) are the Schwinger-Keldysh branches; `First` (`Quantum`/`One`) and
`Second` (`Classical`/`Two`) are the rotated Keldysh components.
"""
@enumx FieldBranch::UInt8 begin
    Unbranched = 0
    Forward = 1
    Backward = 2
    First = 3
    Second = 4
end

@inline function _contour_branch(k::KeldyshIndex.T)::FieldBranch.T
    return k === KeldyshIndex.First ? FieldBranch.First : FieldBranch.Second
end

@inline function _keldysh_from_branch(b::FieldBranch.T)::KeldyshIndex.T
    if b === FieldBranch.First
        return KeldyshIndex.First
    elseif b === FieldBranch.Second
        return KeldyshIndex.Second
    else
        throw(
            ArgumentError(
                "cannot lower unrotated contour branch $(b); call keldysh_rotate first"
            ),
        )
    end
end

#########################
#   Spacetime Coordinates
#########################

"""Exact integer linear combination of discrete spacetime coordinates (`x`, `y`, `x - y`)."""
struct CoordExpr
    terms::Vector{Pair{Symbol,Int8}}
end

function _normalize_coord_terms(raw::Vector{Pair{Symbol,Int8}})::Vector{Pair{Symbol,Int8}}
    isempty(raw) && return Pair{Symbol,Int8}[]
    sorted = sort(raw; by=first)
    out = Pair{Symbol,Int8}[]
    sizehint!(out, length(sorted))
    cur_s = sorted[1].first
    cur_c = Int(sorted[1].second)
    @inbounds for i in 2:length(sorted)
        s, c = sorted[i]
        if s === cur_s
            cur_c += Int(c)
        else
            cur_c != 0 && push!(out, cur_s => Int8(cur_c))
            cur_s = s
            cur_c = Int(c)
        end
    end
    cur_c != 0 && push!(out, cur_s => Int8(cur_c))
    return out
end

const LOCAL_COORD = CoordExpr(Pair{Symbol,Int8}[])

CoordExpr(name::Symbol) = CoordExpr(Pair{Symbol,Int8}[name => Int8(1)])

@inline is_local_coord(c::CoordExpr) = isempty(c.terms)

function is_single_coord(c::CoordExpr)::Bool
    return length(c.terms) == 1 && c.terms[1].second == Int8(1)
end

function coord_symbol(c::CoordExpr)::Symbol
    is_single_coord(c) ||
        throw(ArgumentError("expected a single spacetime coordinate, got $c"))
    return c.terms[1].first
end

"""
    @coords x y ...

Declare discrete spacetime site coordinates as [`CoordExpr`](@ref) bindings for non-local
interaction kernels `V(x - y)`.
"""
macro coords(syms...)
    defs = map(syms) do s
        s isa Symbol ||
            throw(ArgumentError("@coords expects bare variable symbols, got $s"))
        return :($(esc(s)) = CoordExpr($(QuoteNode(s))))
    end
    names = map(esc, syms)
    return Expr(:block, defs..., :(tuple($(names...))))
end

Base.isequal(a::CoordExpr, b::CoordExpr) = isequal(a.terms, b.terms)
Base.:(==)(a::CoordExpr, b::CoordExpr) = isequal(a, b)
Base.hash(c::CoordExpr, h::UInt) = hash(CoordExpr, hash(c.terms, h))
function Base.isless(a::CoordExpr, b::CoordExpr)::Bool
    na, nb = length(a.terms), length(b.terms)
    n = min(na, nb)
    @inbounds for i in 1:n
        sa, ca = a.terms[i]
        sb, cb = b.terms[i]
        sa === sb || return isless(sa, sb)
        ca == cb || return ca < cb
    end
    return na < nb
end

Base.:-(c::CoordExpr) = CoordExpr(Pair{Symbol,Int8}[s => -v for (s, v) in c.terms])
function Base.:+(a::CoordExpr, b::CoordExpr)::CoordExpr
    raw = Vector{Pair{Symbol,Int8}}(undef, length(a.terms) + length(b.terms))
    copyto!(raw, 1, a.terms, 1, length(a.terms))
    copyto!(raw, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return CoordExpr(_normalize_coord_terms(raw))
end
Base.:-(a::CoordExpr, b::CoordExpr) = a + (-b)
function Base.:*(k::Integer, c::CoordExpr)::CoordExpr
    k == 0 && return LOCAL_COORD
    return CoordExpr(Pair{Symbol,Int8}[s => Int8(k * v) for (s, v) in c.terms])
end
Base.:*(c::CoordExpr, k::Integer) = k * c

function _canonical_symmetric_coord(c::CoordExpr)::CoordExpr
    isempty(c.terms) && return c
    return c.terms[1].second < 0 ? -c : c
end

function Base.show(io::IO, c::CoordExpr)
    if isempty(c.terms)
        write(io, "0")
        return nothing
    end
    for (i, (s, v)) in enumerate(c.terms)
        if i == 1
            if v == -1
                write(io, "-", string(s))
            elseif v == 1
                write(io, string(s))
            else
                write(io, string(Int(v)), "*", string(s))
            end
        else
            if v == 1
                write(io, " + ", string(s))
            elseif v == -1
                write(io, " - ", string(s))
            elseif v > 0
                write(io, " + ", string(Int(v)), "*", string(s))
            else
                write(io, " - ", string(Int(-v)), "*", string(s))
            end
        end
    end
    return nothing
end

#########################
#  Non-local Kernels
#########################

"""
    Kernel(name::Symbol; symmetric=false)

Symbolic non-local interaction kernel callable on discrete coordinates (`V(x - y)` or
`U(x, y, z)`). Numeric evaluators are supplied later at `evaluate(...)` time so kernels
compose cleanly in heterogeneous sums without function-type parameters.
"""
struct Kernel
    name::Symbol
    symmetric::Bool
end

Kernel(name::Symbol; symmetric::Bool=false) = Kernel(name, symmetric)

Base.isequal(a::Kernel, b::Kernel) = a.name === b.name && a.symmetric == b.symmetric
Base.:(==)(a::Kernel, b::Kernel) = isequal(a, b)
Base.hash(k::Kernel, h::UInt) = hash(Kernel, hash(k.symmetric, hash(k.name, h)))

"""Concrete non-local kernel evaluation `V(x - y)` or `U(x, y, z)` inside a `QExpr`."""
struct KernelFactor
    name::Symbol
    args::Vector{CoordExpr}
    symmetric::Bool
end

function (k::Kernel)(args::CoordExpr...)::KernelFactor
    isempty(args) &&
        throw(ArgumentError("Kernel $(k.name) requires at least one coordinate argument"))
    vargs = CoordExpr[
        (k.symmetric && length(args) == 1) ? _canonical_symmetric_coord(a) : a for a in args
    ]
    return KernelFactor(k.name, vargs, k.symmetric)
end

function Base.isequal(a::KernelFactor, b::KernelFactor)::Bool
    return a.name === b.name && a.symmetric == b.symmetric && isequal(a.args, b.args)
end
Base.:(==)(a::KernelFactor, b::KernelFactor) = isequal(a, b)
function Base.hash(k::KernelFactor, h::UInt)
    return hash(KernelFactor, hash(k.symmetric, hash(k.args, hash(k.name, h))))
end
function Base.isless(a::KernelFactor, b::KernelFactor)::Bool
    a.name === b.name || return isless(a.name, b.name)
    a.symmetric == b.symmetric || return a.symmetric < b.symmetric
    na, nb = length(a.args), length(b.args)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.args[i], b.args[i]) || return isless(a.args[i], b.args[i])
    end
    return na < nb
end

function Base.show(io::IO, k::KernelFactor)
    write(io, string(k.name), "(")
    for (i, a) in enumerate(k.args)
        i > 1 && write(io, ", ")
        show(io, a)
    end
    write(io, ")")
    return nothing
end

#########################
#   Coupling Parameters
#########################

"""
    Param(name::Symbol; complex=false)

Symbolic coupling parameter (real by default; set `complex=true` or use `@params u::Complex`
for complex couplings).
"""
struct Param
    name::Symbol
    is_complex::Bool
end

Param(name::Symbol; complex::Bool=false) = Param(name, complex)

Base.isequal(a::Param, b::Param) = a.name === b.name && a.is_complex == b.is_complex
Base.:(==)(a::Param, b::Param) = isequal(a, b)
Base.hash(p::Param, h::UInt) = hash(Param, hash(p.is_complex, hash(p.name, h)))
function Base.isless(a::Param, b::Param)::Bool
    a.name === b.name || return isless(a.name, b.name)
    return a.is_complex < b.is_complex
end
Base.show(io::IO, p::Param) = write(io, string(p.name))

"""
    @params g γ ...
    @params u::Complex g ...

Declare symbolic coupling [`Param`](@ref) bindings (real by default).
"""
macro params(ps...)
    defs = map(ps) do p
        if p isa Symbol
            return :($(esc(p)) = Param($(QuoteNode(p)), false))
        elseif p isa Expr && p.head === :(::) && length(p.args) == 2
            pname, ptype = p.args
            pname isa Symbol ||
                throw(ArgumentError("@params name must be a symbol, got $pname"))
            is_c = if ptype === :Complex
                true
            elseif ptype === :Real
                false
            else
                throw(
                    ArgumentError(
                        "@params type annotation must be Real or Complex, got $ptype"
                    ),
                )
            end
            return :($(esc(pname)) = Param($(QuoteNode(pname)), $is_c))
        else
            throw(ArgumentError("invalid @params declaration: $p"))
        end
    end
    names = map(p -> esc(p isa Symbol ? p : p.args[1]), ps)
    return Expr(:block, defs..., :(tuple($(names...))))
end

#########################
#   C-Number Backgrounds
#########################

"""
    CFieldFamily(name::Symbol; real=false, charge=real ? 0 : 1)

Uniform or spatially dependent c-number background field (such as a Bose condensate `φ`).
"""
struct CFieldFamily
    name::Symbol
    real::Bool
    charge::Int16

    function CFieldFamily(name::Symbol, real::Bool, charge::Int16)
        real &&
            charge != Int16(0) &&
            throw(
                ArgumentError("real c-number fields must have charge 0, got $(Int(charge))")
            )
        return new(name, real, charge)
    end
end

function CFieldFamily(name::Symbol; real::Bool=false, charge::Integer=(real ? 0 : 1))
    return CFieldFamily(name, real, Int16(charge))
end

function Base.isequal(a::CFieldFamily, b::CFieldFamily)
    return a.name === b.name && a.real == b.real && a.charge == b.charge
end
Base.:(==)(a::CFieldFamily, b::CFieldFamily) = isequal(a, b)
function Base.hash(f::CFieldFamily, h::UInt)
    return hash(CFieldFamily, hash(f.charge, hash(f.real, hash(f.name, h))))
end
function Base.isless(a::CFieldFamily, b::CFieldFamily)::Bool
    a.name === b.name || return isless(a.name, b.name)
    a.real == b.real || return a.real < b.real
    return a.charge < b.charge
end
Base.show(io::IO, f::CFieldFamily) = write(io, string(f.name))

"""
    @cfields φ ...
    @cfields φ::Real ...

Declare c-number background [`CFieldFamily`](@ref) bindings for condensate shifts and
1PI equations of motion.
"""
macro cfields(cs...)
    defs = map(cs) do c
        if c isa Symbol
            return :($(esc(c)) = CFieldFamily($(QuoteNode(c))))
        elseif c isa Expr && c.head === :(::) && length(c.args) == 2
            cname, ctype = c.args
            cname isa Symbol ||
                throw(ArgumentError("@cfields name must be a symbol, got $cname"))
            is_r = if ctype === :Real
                true
            elseif ctype === :Complex
                false
            else
                throw(
                    ArgumentError(
                        "@cfields type annotation must be Real or Complex, got $ctype"
                    ),
                )
            end
            return :($(esc(cname)) = CFieldFamily($(QuoteNode(cname)); real=$is_r))
        else
            throw(ArgumentError("invalid @cfields declaration: $c"))
        end
    end
    names = map(c -> esc(c isa Symbol ? c : c.args[1]), cs)
    return Expr(:block, defs..., :(tuple($(names...))))
end

"""Concrete c-number field occurrence carrying orientation, branch, indices, coord, and derivatives."""
struct CFieldAtom
    family::CFieldFamily
    orientation::Orientation.T
    branch::FieldBranch.T
    indices::Vector{SymIndex}
    coord::CoordExpr
    deriv::DerivativeMultiIndex
end

function CFieldAtom(
    family::CFieldFamily;
    orientation::Orientation.T=Orientation.Unbarred,
    branch::FieldBranch.T=FieldBranch.Unbranched,
    indices::Vector{SymIndex}=SymIndex[],
    coord::CoordExpr=LOCAL_COORD,
    deriv::DerivativeMultiIndex=DerivativeMultiIndex(),
)
    canon_o = family.real ? Orientation.Unbarred : orientation
    return CFieldAtom(family, canon_o, branch, indices, coord, deriv)
end

function Base.isequal(a::CFieldAtom, b::CFieldAtom)::Bool
    return isequal(a.family, b.family) &&
           a.orientation === b.orientation &&
           a.branch === b.branch &&
           isequal(a.indices, b.indices) &&
           isequal(a.coord, b.coord) &&
           isequal(a.deriv, b.deriv)
end
Base.:(==)(a::CFieldAtom, b::CFieldAtom) = isequal(a, b)
function Base.hash(a::CFieldAtom, h::UInt)
    return hash(
        CFieldAtom,
        hash(
            a.deriv,
            hash(
                a.coord,
                hash(a.indices, hash(a.branch, hash(a.orientation, hash(a.family, h)))),
            ),
        ),
    )
end
function Base.isless(a::CFieldAtom, b::CFieldAtom)::Bool
    isequal(a.family, b.family) || return isless(a.family, b.family)
    a.orientation === b.orientation || return Int(a.orientation) < Int(b.orientation)
    a.branch === b.branch || return Int(a.branch) < Int(b.branch)
    isequal(a.coord, b.coord) || return isless(a.coord, b.coord)
    na, nb = length(a.indices), length(b.indices)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.indices[i], b.indices[i]) || return isless(a.indices[i], b.indices[i])
    end
    na == nb || return na < nb
    return isless(a.deriv, b.deriv)
end

function bar(a::CFieldAtom)::CFieldAtom
    a.family.real && return a
    o = a.orientation === Orientation.Unbarred ? Orientation.Barred : Orientation.Unbarred
    return CFieldAtom(a.family, o, a.branch, copy(a.indices), a.coord, a.deriv)
end
bar(f::CFieldFamily)::CFieldAtom = bar(CFieldAtom(f))
Base.adjoint(a::CFieldAtom)::CFieldAtom = bar(a)
Base.adjoint(f::CFieldFamily)::CFieldAtom = bar(f)
Base.conj(a::CFieldAtom)::CFieldAtom = bar(a)
Base.conj(f::CFieldFamily)::CFieldAtom = bar(f)

function partial(a::CFieldAtom, axis::Symbol)::CFieldAtom
    return CFieldAtom(
        a.family,
        a.orientation,
        a.branch,
        copy(a.indices),
        a.coord,
        append_derivative(a.deriv, axis),
    )
end
partial(f::CFieldFamily, axis::Symbol)::CFieldAtom = partial(CFieldAtom(f), axis)
function partial(a::Union{CFieldFamily,CFieldAtom}, axis::Symbol, n::Integer)::CFieldAtom
    n < 0 && throw(ArgumentError("derivative order must be non-negative, got $n"))
    derivative_axis_slot(axis)
    out = a isa CFieldAtom ? a : CFieldAtom(a)
    for _ in 1:n
        out = partial(out, axis)
    end
    return out
end

Base.getindex(f::CFieldFamily, k::KeldyshIndex.T) = CFieldAtom(f; branch=_contour_branch(k))
Base.getindex(f::CFieldFamily, ::typeof(+)) = CFieldAtom(f; branch=FieldBranch.Forward)
Base.getindex(f::CFieldFamily, ::typeof(-)) = CFieldAtom(f; branch=FieldBranch.Backward)
Base.getindex(f::CFieldFamily, idxs::SymIndex...) = CFieldAtom(f; indices=SymIndex[idxs...])
function Base.getindex(f::CFieldFamily, k::KeldyshIndex.T, idxs::SymIndex...)
    return CFieldAtom(f; branch=_contour_branch(k), indices=SymIndex[idxs...])
end
function Base.getindex(f::CFieldFamily, ::typeof(+), idxs::SymIndex...)
    return CFieldAtom(f; branch=FieldBranch.Forward, indices=SymIndex[idxs...])
end
function Base.getindex(f::CFieldFamily, ::typeof(-), idxs::SymIndex...)
    return CFieldAtom(f; branch=FieldBranch.Backward, indices=SymIndex[idxs...])
end
function Base.getindex(a::CFieldAtom, idxs::SymIndex...)
    return CFieldAtom(
        a.family,
        a.orientation,
        a.branch,
        vcat(a.indices, SymIndex[idxs...]),
        a.coord,
        a.deriv,
    )
end
(f::CFieldFamily)(c::CoordExpr) = CFieldAtom(f; coord=c)
function (a::CFieldAtom)(c::CoordExpr)
    return CFieldAtom(a.family, a.orientation, a.branch, copy(a.indices), c, a.deriv)
end

function Base.show(io::IO, a::CFieldAtom)
    for axis in derivative_axes(a.deriv)
        write(io, "∂_", string(axis), " ")
    end
    a.orientation === Orientation.Barred && write(io, "bar(")
    write(io, string(a.family.name))
    if a.branch === FieldBranch.Forward
        write(io, "[+]")
    elseif a.branch === FieldBranch.Backward
        write(io, "[-]")
    elseif a.branch === FieldBranch.First
        write(io, "_q")
    elseif a.branch === FieldBranch.Second
        write(io, "_c")
    end
    if !isempty(a.indices)
        write(io, "[")
        for (i, idx) in enumerate(a.indices)
            i > 1 && write(io, ",")
            show(io, idx)
        end
        write(io, "]")
    end
    if !is_local_coord(a.coord)
        write(io, "(")
        show(io, a.coord)
        write(io, ")")
    end
    a.orientation === Orientation.Barred && write(io, ")")
    return nothing
end

#########################
#      FieldAtom
#########################

"""
Concrete frontend quantum field atom carrying statistics, self-conjugacy, U(1) charge,
orientation, contour branch, symbolic internal indices, spacetime coordinate, Trotter
regularisation, and coordinate derivatives.
"""
struct FieldAtom
    name::Symbol
    stats::FieldStatistics.T
    real::Bool
    charge::Int16
    family_indices::FieldIndices
    orientation::Orientation.T
    branch::FieldBranch.T
    indices::Vector{SymIndex}
    coord::CoordExpr
    reg::Regularisation.T
    deriv::DerivativeMultiIndex
end

function field_atom(
    f::FieldFamily;
    orientation::Orientation.T=Orientation.Unbarred,
    branch::FieldBranch.T=FieldBranch.Unbranched,
    indices::Vector{SymIndex}=SymIndex[],
    coord::CoordExpr=LOCAL_COORD,
    reg::Regularisation.T=Regularisation.Zero,
    deriv::DerivativeMultiIndex=DerivativeMultiIndex(),
)::FieldAtom
    canon_o = is_self_conjugate(f) ? Orientation.Unbarred : orientation
    return FieldAtom(
        name(f),
        field_statistics(f),
        is_self_conjugate(f),
        Int16(field_charge(f)),
        field_indices(f),
        canon_o,
        branch,
        indices,
        coord,
        reg,
        deriv,
    )
end

function field_atom(
    f::Field;
    indices::Vector{SymIndex}=SymIndex[],
    coord::CoordExpr=LOCAL_COORD,
    reg::Regularisation.T=regularisation(f),
)::FieldAtom
    fam = field_family(f)
    return FieldAtom(
        name(fam),
        field_statistics(fam),
        is_self_conjugate(fam),
        Int16(field_charge(fam)),
        field_indices(fam),
        orientation(f),
        _contour_branch(keldysh_index(f)),
        indices,
        coord,
        reg,
        derivative_multiindex(f),
    )
end

@inline is_bosonic(a::FieldAtom) = a.stats === FieldStatistics.Bosonic
@inline is_fermionic(a::FieldAtom) = a.stats === FieldStatistics.Fermionic
@inline is_self_conjugate(a::FieldAtom) = a.real
@inline field_charge(a::FieldAtom) = Int(a.charge)
@inline signed_charge(a::FieldAtom) =
    a.orientation === Orientation.Unbarred ? Int(a.charge) : -Int(a.charge)

function reconstruct_atom(
    a::FieldAtom;
    orientation::Orientation.T=a.orientation,
    branch::FieldBranch.T=a.branch,
    indices::Vector{SymIndex}=copy(a.indices),
    coord::CoordExpr=a.coord,
    reg::Regularisation.T=a.reg,
    deriv::DerivativeMultiIndex=a.deriv,
)::FieldAtom
    canon_o = a.real ? Orientation.Unbarred : orientation
    return FieldAtom(
        a.name,
        a.stats,
        a.real,
        a.charge,
        a.family_indices,
        canon_o,
        branch,
        indices,
        coord,
        reg,
        deriv,
    )
end

function Base.isequal(a::FieldAtom, b::FieldAtom)::Bool
    return a.name === b.name &&
           a.stats === b.stats &&
           a.real == b.real &&
           a.charge == b.charge &&
           isequal(a.family_indices, b.family_indices) &&
           a.orientation === b.orientation &&
           a.branch === b.branch &&
           isequal(a.indices, b.indices) &&
           isequal(a.coord, b.coord) &&
           a.reg === b.reg &&
           isequal(a.deriv, b.deriv)
end
Base.:(==)(a::FieldAtom, b::FieldAtom) = isequal(a, b)
function Base.hash(a::FieldAtom, h::UInt)
    return hash(
        FieldAtom,
        hash(
            a.deriv,
            hash(
                a.reg,
                hash(
                    a.coord,
                    hash(
                        a.indices,
                        hash(
                            a.branch,
                            hash(
                                a.orientation,
                                hash(
                                    a.family_indices,
                                    hash(
                                        a.charge,
                                        hash(a.real, hash(a.stats, hash(a.name, h))),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
end

function Base.isless(a::FieldAtom, b::FieldAtom)::Bool
    a.orientation === b.orientation || return Int(a.orientation) < Int(b.orientation)
    a.branch === b.branch || return Int(a.branch) < Int(b.branch)
    a.name === b.name || return isless(a.name, b.name)
    a.reg === b.reg || return Int(a.reg) < Int(b.reg)
    isequal(a.coord, b.coord) || return isless(a.coord, b.coord)
    na, nb = length(a.indices), length(b.indices)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.indices[i], b.indices[i]) || return isless(a.indices[i], b.indices[i])
    end
    na == nb || return na < nb
    isequal(a.family_indices, b.family_indices) ||
        return isless(a.family_indices, b.family_indices)
    isequal(a.deriv, b.deriv) || return isless(a.deriv, b.deriv)
    a.stats === b.stats || return Int(a.stats) < Int(b.stats)
    a.real == b.real || return a.real < b.real
    return a.charge < b.charge
end

function bar(a::FieldAtom)::FieldAtom
    a.real && return a
    o = a.orientation === Orientation.Unbarred ? Orientation.Barred : Orientation.Unbarred
    return reconstruct_atom(a; orientation=o)
end
bar(f::FieldFamily)::FieldAtom = bar(field_atom(f))

function Base.adjoint(a::FieldAtom)::FieldAtom
    if is_fermionic(a) &&
        !a.real &&
        (a.branch === FieldBranch.First || a.branch === FieldBranch.Second)
        dual_b = a.branch === FieldBranch.First ? FieldBranch.Second : FieldBranch.First
        o = if a.orientation === Orientation.Unbarred
            Orientation.Barred
        else
            Orientation.Unbarred
        end
        return reconstruct_atom(a; orientation=o, branch=dual_b)
    end
    return bar(a)
end
Base.adjoint(f::FieldFamily)::FieldAtom = bar(f)
function Base.adjoint(f::Field{S})::Field{S} where {S<:Statistics}
    if is_fermionic(f) && !is_self_conjugate(f)
        k = keldysh_index(f)
        dual_k = if k === One
            Two
        elseif k === Two
            One
        else
            k
        end
        b = bar(f)
        return Field(
            field_family(b),
            orientation(b),
            dual_k,
            position(b),
            regularisation(b),
            b.derivative,
        )
    end
    return bar(f)
end

function _coord_axis_symbol(c::CoordExpr)::Symbol
    length(c.terms) == 1 && c.terms[1][2] == 1 || throw(
        ArgumentError(
            "partial derivative axis must be a single coordinate variable, got $c"
        ),
    )
    return c.terms[1][1]
end

function partial(a::FieldAtom, axis::Symbol)::FieldAtom
    return reconstruct_atom(a; deriv=append_derivative(a.deriv, axis))
end
partial(f::FieldFamily, axis::Symbol)::FieldAtom = partial(field_atom(f), axis)
partial(a::Union{FieldAtom,FieldFamily}, c::CoordExpr)::FieldAtom =
    partial(a, _coord_axis_symbol(c))
function partial(a::Union{FieldFamily,FieldAtom}, axis::Symbol, n::Integer)::FieldAtom
    n < 0 && throw(ArgumentError("derivative order must be non-negative, got $n"))
    derivative_axis_slot(axis)
    out = a isa FieldAtom ? a : field_atom(a)
    for _ in 1:n
        out = partial(out, axis)
    end
    return out
end
partial(a::Union{FieldFamily,FieldAtom}, c::CoordExpr, n::Integer)::FieldAtom =
    partial(a, _coord_axis_symbol(c), n)
partial(a::Union{CFieldAtom,CFieldFamily}, c::CoordExpr)::CFieldAtom =
    partial(a, _coord_axis_symbol(c))

# Indexing `[...]` binds contour branch and/or internal indices.
Base.getindex(f::FieldFamily, ::typeof(+)) = field_atom(f; branch=FieldBranch.Forward)
Base.getindex(f::FieldFamily, ::typeof(-)) = field_atom(f; branch=FieldBranch.Backward)
function Base.getindex(f::FieldFamily, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, k::KeldyshIndex.T, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=_contour_branch(k), indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, ::typeof(+), idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=FieldBranch.Forward, indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, ::typeof(-), idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=FieldBranch.Backward, indices=SymIndex[idx, rest...])
end

function Base.getindex(f::Field, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; indices=SymIndex[idx, rest...])
end

function Base.getindex(a::FieldAtom, idx::SymIndex, rest::SymIndex...)
    return reconstruct_atom(a; indices=vcat(a.indices, SymIndex[idx, rest...]))
end
function Base.getindex(a::FieldAtom, k::KeldyshIndex.T, idxs::SymIndex...)
    return reconstruct_atom(
        a; branch=_contour_branch(k), indices=vcat(a.indices, SymIndex[idxs...])
    )
end
function Base.getindex(a::FieldAtom, ::typeof(+), idxs::SymIndex...)
    return reconstruct_atom(
        a; branch=FieldBranch.Forward, indices=vcat(a.indices, SymIndex[idxs...])
    )
end
function Base.getindex(a::FieldAtom, ::typeof(-), idxs::SymIndex...)
    return reconstruct_atom(
        a; branch=FieldBranch.Backward, indices=vcat(a.indices, SymIndex[idxs...])
    )
end

# Calling `(...)` binds spacetime coordinates and/or Trotter regularisation.
(f::FieldFamily)(c::CoordExpr) = field_atom(f; coord=c)
(f::FieldFamily)(reg::Regularisation.T) = field_atom(f; reg=reg)
(f::FieldFamily)(c::CoordExpr, reg::Regularisation.T) = field_atom(f; coord=c, reg=reg)

(f::Field)(c::CoordExpr) = field_atom(f; coord=c)
(f::Field)(c::CoordExpr, reg::Regularisation.T) = field_atom(f; coord=c, reg=reg)

(a::FieldAtom)(c::CoordExpr) = reconstruct_atom(a; coord=c)
(a::FieldAtom)(reg::Regularisation.T) = reconstruct_atom(a; reg=reg)
(a::FieldAtom)(c::CoordExpr, reg::Regularisation.T) = reconstruct_atom(a; coord=c, reg=reg)

function Base.show(io::IO, a::FieldAtom)
    for axis in derivative_axes(a.deriv)
        write(io, "∂_", string(axis), " ")
    end
    a.orientation === Orientation.Barred && write(io, "bar(")
    write(io, string(a.name))
    if a.branch === FieldBranch.Forward
        write(io, "[+]")
    elseif a.branch === FieldBranch.Backward
        write(io, "[-]")
    elseif a.branch === FieldBranch.First
        write(io, is_bosonic(a) ? "_q" : "_1")
    elseif a.branch === FieldBranch.Second
        write(io, is_bosonic(a) ? "_c" : "_2")
    end
    if !isempty(a.indices)
        write(io, "[")
        for (i, idx) in enumerate(a.indices)
            i > 1 && write(io, ",")
            show(io, idx)
        end
        write(io, "]")
    end
    if !is_local_coord(a.coord) || a.reg !== Regularisation.Zero
        write(io, "(")
        has_c = !is_local_coord(a.coord)
        has_c && show(io, a.coord)
        if a.reg !== Regularisation.Zero
            has_c && write(io, ", ")
            write(io, a.reg === Regularisation.Plus ? "+" : "-")
        end
        write(io, ")")
    end
    a.orientation === Orientation.Barred && write(io, ")")
    return nothing
end
