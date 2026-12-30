# Symbolic atoms of the expression-first Keldysh algebra:
# - Discrete spacetime site coordinates & non-local / bilocal kernels (`CoordExpr`, `@coords`, `Kernel`, `BilocalKernel`, `@kernels`, `KernelAtom`)
# - Coupling parameters (`@params`, `ParamFactor`)
# - Background / probe c-number fields (`CFieldFamily`, `CFieldAtom`, `@cfields`)
# - Quantum field atoms (`FieldAtom`) carrying unified `BranchId`, `FieldKindTag`,
#   symbolic internal/Lorentz indices, fixed + indexed derivatives (`partial(ψ, μ)`),
#   and `TermInterface` v2 virtual derivative nodes.

#########################
#   Spacetime Coordinates
#########################

"""Exact integer linear combination of discrete spacetime coordinates (`x`, `y`, `x - y`)."""
struct CoordExpr
    terms::Vector{Pair{Symbol,Int8}}
end

function _normalize_coord_terms(raw::Vector{Pair{Symbol,Int8}})::Vector{Pair{Symbol,Int8}}
    isempty(raw) && return Pair{Symbol,Int8}[]
    sorted = stable_sort_by(raw, first)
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

CoordExpr(c::CoordExpr) = c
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

Declare discrete spacetime site coordinates as `CoordExpr` bindings for non-local
interaction kernels `V(x - y)`.
"""
macro coords(syms...)
    raw = if length(syms) == 1 && syms[1] isa Expr && syms[1].head === :block
        filter(x -> !(x isa LineNumberNode), syms[1].args)
    else
        collect(Any, syms)
    end
    defs = map(raw) do s
        s isa Symbol ||
            throw(ArgumentError("@coords expects bare variable symbols, got $s"))
        return :($(esc(s)) = CoordExpr($(QuoteNode(s))))
    end
    names = map(esc, raw)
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
#  Non-local & Bilocal Kernels
#########################

"""
    BilocalKernel(name::Symbol; symmetric=false, retarded=false)
    Kernel(name::Symbol; symmetric=false, retarded=false)

Symbolic non-local or retarded double-contour interaction kernel callable on discrete
coordinates (`V(x - y)` or `U(x, y, z)`). When `retarded=true`, the kernel represents a
double-contour influence kernel `V_C(x, y)` (with components `V^R`, `V^A`, `V^K` satisfying
`V^R(x, y) = V^A(y, x)`) and must be used inside [`influence_action`](@ref).
"""
struct Kernel
    name::Symbol
    symmetric::Bool
    retarded::Bool
end

function Kernel(name::Symbol; symmetric::Bool=false, retarded::Bool=false)
    return Kernel(name, symmetric, retarded)
end
Kernel(name::Symbol, symmetric::Bool) = Kernel(name, symmetric, false)

const BilocalKernel = Kernel

function Base.isequal(a::Kernel, b::Kernel)
    return a.name === b.name && a.symmetric == b.symmetric && a.retarded == b.retarded
end
Base.:(==)(a::Kernel, b::Kernel) = isequal(a, b)
function Base.hash(k::Kernel, h::UInt)
    return hash(Kernel, hash(k.retarded, hash(k.symmetric, hash(k.name, h))))
end

"""
    @kernels V W ...
    @kernels V::Symmetric W::Retarded ...

Declare symbolic interaction `Kernel` bindings.
"""
macro kernels(ks...)
    raw = if length(ks) == 1 && ks[1] isa Expr && ks[1].head === :block
        filter(x -> !(x isa LineNumberNode), ks[1].args)
    else
        collect(Any, ks)
    end
    defs = map(raw) do k
        if k isa Symbol
            return :($(esc(k)) = Kernel($(QuoteNode(k))))
        elseif k isa Expr && k.head === :(::) && length(k.args) == 2
            kname, kspec = k.args
            kname isa Symbol ||
                throw(ArgumentError("@kernels name must be a symbol, got $kname"))
            if kspec === :Symmetric
                return :($(esc(kname)) = Kernel($(QuoteNode(kname)); symmetric=true))
            elseif kspec === :Retarded
                return :(
                    $(esc(kname)) = Kernel(
                        $(QuoteNode(kname)); symmetric=true, retarded=true
                    )
                )
            else
                throw(
                    ArgumentError(
                        "@kernels annotation must be Symmetric or Retarded, got $kspec"
                    ),
                )
            end
        elseif k isa Expr && k.head === :call && length(k.args) >= 1 && k.args[1] isa Symbol
            kname = k.args[1]
            kws = Expr[]
            for arg in k.args[2:end]
                if arg isa Expr && arg.head === :kw
                    push!(kws, arg)
                elseif arg isa Expr && arg.head === :(=)
                    push!(kws, Expr(:kw, arg.args[1], esc(arg.args[2])))
                else
                    throw(ArgumentError("invalid @kernels option: $arg"))
                end
            end
            return :($(esc(kname)) = Kernel($(QuoteNode(kname)); $(kws...)))
        else
            throw(ArgumentError("invalid @kernels declaration: $k"))
        end
    end
    names = map(k -> esc(k isa Symbol ? k : k.args[1]), raw)
    return Expr(:block, defs..., :(tuple($(names...))))
end

@enumx KernelComponent::UInt8 begin
    Static = 1
    Contour = 2
    Retarded = 3
    Advanced = 4
    Keldysh = 5
    PlusPlus = 6
    PlusMinus = 7
    MinusPlus = 8
    MinusMinus = 9
end

function _kernel_component_label(c::KernelComponent.T)::String
    c === KernelComponent.Retarded && return "R"
    c === KernelComponent.Advanced && return "A"
    c === KernelComponent.Keldysh && return "K"
    c === KernelComponent.PlusPlus && return "pp"
    c === KernelComponent.PlusMinus && return "pm"
    c === KernelComponent.MinusPlus && return "mp"
    c === KernelComponent.MinusMinus && return "mm"
    return ""
end

"""Concrete non-local or retarded kernel evaluation `V(x - y)` / `V^R(x - y)` inside `WeightExpr` and `QExpr`."""
struct KernelAtom
    name::Symbol
    args::Vector{CoordExpr}
    symmetric::Bool
    retarded::Bool
    component::KernelComponent.T
    mom_args::Vector{LinearMomentum}
end

const EMPTY_MOM_ARGS = LinearMomentum[]

function KernelAtom(name::Symbol, args::Vector{CoordExpr}, symmetric::Bool)
    return KernelAtom(name, args, symmetric, false, KernelComponent.Static, EMPTY_MOM_ARGS)
end

function (k::Kernel)(args::CoordExpr...)::KernelAtom
    isempty(args) &&
        throw(ArgumentError("Kernel $(k.name) requires at least one coordinate argument"))
    vargs = CoordExpr[
        if (k.symmetric && !k.retarded && length(args) == 1)
            _canonical_symmetric_coord(a)
        else
            a
        end for a in args
    ]
    comp = k.retarded ? KernelComponent.Contour : KernelComponent.Static
    return KernelAtom(k.name, vargs, k.symmetric, k.retarded, comp, EMPTY_MOM_ARGS)
end

"""Canonicalize a retarded kernel under causal transposition `V^A(x - y) == V^R(y - x)`."""
function _canonicalize_kernel_atom(k::KernelAtom)::KernelAtom
    if k.retarded && k.component === KernelComponent.Advanced && length(k.args) == 1
        # Enforce V^A(x - y) == V^R(y - x)
        return KernelAtom(
            k.name,
            CoordExpr[-k.args[1]],
            k.symmetric,
            true,
            KernelComponent.Retarded,
            k.mom_args,
        )
    elseif k.retarded &&
        k.component === KernelComponent.Keldysh &&
        k.symmetric &&
        length(k.args) == 1
        return KernelAtom(
            k.name,
            CoordExpr[_canonical_symmetric_coord(k.args[1])],
            true,
            true,
            KernelComponent.Keldysh,
            k.mom_args,
        )
    end
    return k
end

function Base.isequal(a::KernelAtom, b::KernelAtom)::Bool
    return a.name === b.name &&
           a.symmetric == b.symmetric &&
           a.retarded == b.retarded &&
           a.component === b.component &&
           isequal(a.args, b.args) &&
           isequal(a.mom_args, b.mom_args)
end
Base.:(==)(a::KernelAtom, b::KernelAtom) = isequal(a, b)
function Base.hash(k::KernelAtom, h::UInt)
    return hash(
        KernelAtom,
        hash(
            k.mom_args,
            hash(
                k.component,
                hash(k.retarded, hash(k.symmetric, hash(k.args, hash(k.name, h)))),
            ),
        ),
    )
end
function Base.isless(a::KernelAtom, b::KernelAtom)::Bool
    a.name === b.name || return isless(a.name, b.name)
    a.component === b.component || return isless(a.component, b.component)
    a.retarded == b.retarded || return a.retarded < b.retarded
    a.symmetric == b.symmetric || return a.symmetric < b.symmetric
    na, nb = length(a.args), length(b.args)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.args[i], b.args[i]) || return isless(a.args[i], b.args[i])
    end
    na == nb || return na < nb
    ma, mb = length(a.mom_args), length(b.mom_args)
    m = min(ma, mb)
    @inbounds for i in 1:m
        isequal(a.mom_args[i], b.mom_args[i]) ||
            return _lm_isless(a.mom_args[i], b.mom_args[i])
    end
    return ma < mb
end

function Base.show(io::IO, k::KernelAtom)
    write(io, string(k.name))
    if k.retarded &&
        k.component !== KernelComponent.Static &&
        k.component !== KernelComponent.Contour
        write(io, "^", _kernel_component_label(k.component))
    end
    write(io, "(")
    for (i, a) in enumerate(k.args)
        i > 1 && write(io, ", ")
        show(io, a)
    end
    write(io, ")")
    return nothing
end

#########################
#   C-Number Backgrounds & Probe Fields
#########################

"""
    CFieldFamily(name::Symbol; real=false, charge=real ? 0 : 1)

Uniform or spatially dependent c-number background or external probe field (such as a Bose
condensate `φ` or electromagnetic probe `A_μ`).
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

Declare c-number background/probe `CFieldFamily` bindings for condensate shifts, external
gauge/probe sources, and 1PI equations of motion.
"""
macro cfields(cs...)
    raw = if length(cs) == 1 && cs[1] isa Expr && cs[1].head === :block
        filter(x -> !(x isa LineNumberNode), cs[1].args)
    else
        collect(Any, cs)
    end
    defs = map(raw) do c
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
    names = map(c -> esc(c isa Symbol ? c : c.args[1]), raw)
    return Expr(:block, defs..., :(tuple($(names...))))
end

"""Concrete c-number field occurrence carrying orientation, unified `BranchId`, indices, coord, momentum, and derivatives."""
struct CFieldAtom
    family::CFieldFamily
    orientation::Orientation.T
    branch::BranchId
    indices::Vector{SymIndex}
    coord::CoordExpr
    deriv::DerivativeMultiIndex
    indexed_derivs::Vector{SymIndex}
    momentum::LinearMomentum
end

function CFieldAtom(
    family::CFieldFamily,
    orientation::Orientation.T,
    branch::BranchId,
    indices::Vector{SymIndex},
    coord::CoordExpr,
    deriv::DerivativeMultiIndex,
)
    canon_o = family.real ? Orientation.Unbarred : orientation
    return CFieldAtom(
        family, canon_o, branch, indices, coord, deriv, EMPTY_SYM_INDICES, ZERO_MOMENTUM
    )
end

function CFieldAtom(
    family::CFieldFamily;
    orientation::Orientation.T=Orientation.Unbarred,
    branch::BranchId=UNBRANCHED_BRANCH,
    indices::Vector{SymIndex}=SymIndex[],
    coord::CoordExpr=LOCAL_COORD,
    deriv::DerivativeMultiIndex=DerivativeMultiIndex(),
    indexed_derivs::Vector{SymIndex}=SymIndex[],
    momentum::LinearMomentum=ZERO_MOMENTUM,
)
    canon_o = family.real ? Orientation.Unbarred : orientation
    idvs = isempty(indexed_derivs) ? EMPTY_SYM_INDICES : stable_sort(indexed_derivs)
    return CFieldAtom(family, canon_o, branch, indices, coord, deriv, idvs, momentum)
end

function Base.isequal(a::CFieldAtom, b::CFieldAtom)::Bool
    return isequal(a.family, b.family) &&
           a.orientation === b.orientation &&
           isequal(a.branch, b.branch) &&
           isequal(a.indices, b.indices) &&
           isequal(a.coord, b.coord) &&
           isequal(a.deriv, b.deriv) &&
           isequal(a.indexed_derivs, b.indexed_derivs) &&
           isequal(a.momentum, b.momentum)
end
Base.:(==)(a::CFieldAtom, b::CFieldAtom) = isequal(a, b)
function Base.hash(a::CFieldAtom, h::UInt)
    return hash(
        CFieldAtom,
        hash(
            a.momentum,
            hash(
                a.indexed_derivs,
                hash(
                    a.deriv,
                    hash(
                        a.coord,
                        hash(
                            a.indices,
                            hash(a.branch, hash(a.orientation, hash(a.family, h))),
                        ),
                    ),
                ),
            ),
        ),
    )
end
function Base.isless(a::CFieldAtom, b::CFieldAtom)::Bool
    isequal(a.family, b.family) || return isless(a.family, b.family)
    a.orientation === b.orientation || return Int(a.orientation) < Int(b.orientation)
    isequal(a.branch, b.branch) || return isless(a.branch, b.branch)
    isequal(a.coord, b.coord) || return isless(a.coord, b.coord)
    na, nb = length(a.indices), length(b.indices)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.indices[i], b.indices[i]) || return isless(a.indices[i], b.indices[i])
    end
    na == nb || return na < nb
    isequal(a.deriv, b.deriv) || return isless(a.deriv, b.deriv)
    ia, ib = length(a.indexed_derivs), length(b.indexed_derivs)
    ni = min(ia, ib)
    @inbounds for i in 1:ni
        isequal(a.indexed_derivs[i], b.indexed_derivs[i]) ||
            return isless(a.indexed_derivs[i], b.indexed_derivs[i])
    end
    ia == ib || return ia < ib
    return _lm_isless(a.momentum, b.momentum)
end

function bar(a::CFieldAtom)::CFieldAtom
    a.family.real && return a
    o = a.orientation === Orientation.Unbarred ? Orientation.Barred : Orientation.Unbarred
    return CFieldAtom(
        a.family,
        o,
        a.branch,
        copy(a.indices),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
bar(f::CFieldFamily)::CFieldAtom = bar(CFieldAtom(f))
Base.:(==)(a::CFieldAtom, f::CFieldFamily)::Bool = isequal(a, CFieldAtom(f))
Base.:(==)(f::CFieldFamily, a::CFieldAtom)::Bool = isequal(CFieldAtom(f), a)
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
        copy(a.indexed_derivs),
        a.momentum,
    )
end
partial(f::CFieldFamily, axis::Symbol)::CFieldAtom = partial(CFieldAtom(f), axis)
function partial(a::CFieldAtom, μ::SymIndex)::CFieldAtom
    idvs = stable_sort!(vcat(a.indexed_derivs, SymIndex[μ]))
    return CFieldAtom(
        a.family,
        a.orientation,
        a.branch,
        copy(a.indices),
        a.coord,
        a.deriv,
        idvs,
        a.momentum,
    )
end
partial(f::CFieldFamily, μ::SymIndex)::CFieldAtom = partial(CFieldAtom(f), μ)
function partial(a::Union{CFieldFamily,CFieldAtom}, axis::Symbol, n::Integer)::CFieldAtom
    n < 0 && throw(ArgumentError("derivative order must be non-negative, got $n"))
    derivative_axis_slot(axis)
    out = a isa CFieldAtom ? a : CFieldAtom(a)
    for _ in 1:n
        out = partial(out, axis)
    end
    return out
end

"""Bind a c-number field or atom to a specific contour [`BranchId`](@ref) (optionally on `fold`)."""
function at_branch(
    a::CFieldAtom, b::BranchId; fold::Union{Nothing,Integer}=nothing
)::CFieldAtom
    tb = fold === nothing ? b : BranchId(b; fold=fold)
    return CFieldAtom(
        a.family,
        a.orientation,
        tb,
        copy(a.indices),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
function at_branch(
    f::CFieldFamily, b::BranchId; fold::Union{Nothing,Integer}=nothing
)::CFieldAtom
    return CFieldAtom(f; branch=fold === nothing ? b : BranchId(b; fold=fold))
end
function at_branch(
    f::Union{CFieldFamily,CFieldAtom},
    k::Union{KeldyshIndex.T,BosonIndex.T};
    fold::Integer=1,
)::CFieldAtom
    return at_branch(f, branch_id(k; fold=fold))
end
function at_branch(f::Union{CFieldFamily,CFieldAtom}, i::Integer; fold::Integer=1)
    return throw(
        ArgumentError(
            "Classical c-fields use `Classical` / `Quantum`, not integer Larkin-Ovchinnikov indices 1 / 2",
        ),
    )
end

function Base.getindex(
    f::CFieldFamily, k::Union{KeldyshIndex.T,BosonIndex.T}; fold::Integer=1
)
    return CFieldAtom(f; branch=branch_id(k; fold=fold))
end
function Base.getindex(
    f::CFieldFamily, k::Union{KeldyshIndex.T,BosonIndex.T}, fold::Integer, idxs::SymIndex...
)
    return CFieldAtom(f; branch=branch_id(k; fold=fold), indices=SymIndex[idxs...])
end
function Base.getindex(f::CFieldFamily, ::Integer, args...; kwargs...)
    return throw(
        ArgumentError(
            "Classical c-fields use `$(f.name)[Classical]` / `$(f.name)[Quantum]`, not integer Larkin-Ovchinnikov indices 1 / 2",
        ),
    )
end
function Base.getindex(f::CFieldFamily, b::BranchId; fold::Union{Nothing,Integer}=nothing)
    return CFieldAtom(f; branch=fold === nothing ? b : BranchId(b; fold=fold))
end
function Base.getindex(f::CFieldFamily, b::BranchId, fold::Integer, idxs::SymIndex...)
    return CFieldAtom(f; branch=BranchId(b; fold=fold), indices=SymIndex[idxs...])
end
Base.getindex(f::CFieldFamily, ::typeof(+)) = CFieldAtom(f; branch=Forward)
Base.getindex(f::CFieldFamily, ::typeof(-)) = CFieldAtom(f; branch=Backward)
Base.getindex(f::CFieldFamily, idxs::SymIndex...) = CFieldAtom(f; indices=SymIndex[idxs...])
function Base.getindex(
    f::CFieldFamily, k::Union{KeldyshIndex.T,BosonIndex.T}, idxs::SymIndex...
)
    return CFieldAtom(f; branch=branch_id(k), indices=SymIndex[idxs...])
end
function Base.getindex(f::CFieldFamily, b::BranchId, idxs::SymIndex...)
    return CFieldAtom(f; branch=b, indices=SymIndex[idxs...])
end
function Base.getindex(f::CFieldFamily, ::typeof(+), idxs::SymIndex...)
    return CFieldAtom(f; branch=Forward, indices=SymIndex[idxs...])
end
function Base.getindex(f::CFieldFamily, ::typeof(-), idxs::SymIndex...)
    return CFieldAtom(f; branch=Backward, indices=SymIndex[idxs...])
end
function Base.getindex(a::CFieldAtom, idxs::SymIndex...)
    return CFieldAtom(
        a.family,
        a.orientation,
        a.branch,
        vcat(a.indices, SymIndex[idxs...]),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
function Base.getindex(a::CFieldAtom, b::BranchId; fold::Union{Nothing,Integer}=nothing)
    return CFieldAtom(
        a.family,
        a.orientation,
        fold === nothing ? b : BranchId(b; fold=fold),
        copy(a.indices),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
function Base.getindex(a::CFieldAtom, b::BranchId, fold::Integer, idxs::SymIndex...)
    return CFieldAtom(
        a.family,
        a.orientation,
        BranchId(b; fold=fold),
        vcat(a.indices, SymIndex[idxs...]),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
function Base.getindex(
    a::CFieldAtom, k::Union{KeldyshIndex.T,BosonIndex.T}; fold::Integer=1
)
    return CFieldAtom(
        a.family,
        a.orientation,
        branch_id(k; fold=fold),
        copy(a.indices),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
function Base.getindex(
    a::CFieldAtom, k::Union{KeldyshIndex.T,BosonIndex.T}, fold::Integer, idxs::SymIndex...
)
    return CFieldAtom(
        a.family,
        a.orientation,
        branch_id(k; fold=fold),
        vcat(a.indices, SymIndex[idxs...]),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
function Base.getindex(a::CFieldAtom, b::BranchId, idxs::SymIndex...)
    return CFieldAtom(
        a.family,
        a.orientation,
        b,
        vcat(a.indices, SymIndex[idxs...]),
        a.coord,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end
(f::CFieldFamily)(c::CoordExpr) = CFieldAtom(f; coord=c)
function (a::CFieldAtom)(c::CoordExpr)
    return CFieldAtom(
        a.family,
        a.orientation,
        a.branch,
        copy(a.indices),
        c,
        a.deriv,
        copy(a.indexed_derivs),
        a.momentum,
    )
end

function Base.show(io::IO, a::CFieldAtom)
    for axis in derivative_axes(a.deriv)
        write(io, "∂_", string(axis), " ")
    end
    for idx in a.indexed_derivs
        write(io, "∂_")
        show(io, idx)
        write(io, " ")
    end
    a.orientation === Orientation.Barred && write(io, "bar(")
    write(io, string(a.family.name))
    if a.branch.kind === BranchKind.Contour
        if a.branch.fold == Int16(1)
            write(io, a.branch.slot > 0 ? "[+]" : "[-]")
        else
            write(io, "[", string(Int(a.branch.fold)), a.branch.slot > 0 ? "+" : "-", "]")
        end
    elseif a.branch.kind === BranchKind.Rotated
        write(io, a.branch.slot == Int8(1) ? "_q" : "_c")
        a.branch.fold != Int16(1) && write(io, "[f", string(Int(a.branch.fold)), "]")
    elseif a.branch.kind === BranchKind.Imaginary
        write(io, "[M]")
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
Concrete frontend quantum field atom carrying statistics, field kind tag, self-conjugacy,
U(1) charge, orientation, unified [`BranchId`](@ref), symbolic internal/Lorentz indices,
spacetime coordinate, Trotter regularization, and fixed + indexed coordinate derivatives.
"""
struct FieldAtom
    name::Symbol
    stats::FieldStatistics.T
    kind::FieldKindTag.T
    real::Bool
    charge::Int16
    family_indices::FieldIndices
    orientation::Orientation.T
    branch::BranchId
    indices::Vector{SymIndex}
    coord::CoordExpr
    reg::Regularization.T
    deriv::DerivativeMultiIndex
    indexed_derivs::Vector{SymIndex}
    traits::FieldTraitFlags
end

function FieldAtom(
    name::Symbol,
    stats::FieldStatistics.T,
    kind::FieldKindTag.T,
    real::Bool,
    charge::Int16,
    family_indices::FieldIndices,
    orientation::Orientation.T,
    branch::BranchId,
    indices::Vector{SymIndex},
    coord::CoordExpr,
    reg::Regularization.T,
    deriv::DerivativeMultiIndex,
    indexed_derivs::Vector{SymIndex},
)
    return FieldAtom(
        name,
        stats,
        kind,
        real,
        charge,
        family_indices,
        orientation,
        branch,
        indices,
        coord,
        reg,
        deriv,
        indexed_derivs,
        _default_field_traits(kind),
    )
end

function field_atom(
    f::FieldFamily;
    orientation::Orientation.T=Orientation.Unbarred,
    branch::BranchId=UNBRANCHED_BRANCH,
    indices::Vector{SymIndex}=SymIndex[],
    coord::CoordExpr=LOCAL_COORD,
    reg::Regularization.T=Regularization.Zero,
    deriv::DerivativeMultiIndex=DerivativeMultiIndex(),
    indexed_derivs::Vector{SymIndex}=SymIndex[],
)::FieldAtom
    canon_o = is_self_conjugate(f) ? Orientation.Unbarred : orientation
    idvs = isempty(indexed_derivs) ? EMPTY_SYM_INDICES : stable_sort(indexed_derivs)
    return FieldAtom(
        name(f),
        field_statistics(f),
        field_kind_tag(f),
        is_self_conjugate(f),
        Int16(field_charge(f)),
        field_indices(f),
        canon_o,
        branch,
        indices,
        coord,
        reg,
        deriv,
        idvs,
        f.traits,
    )
end

function field_atom(
    f::Field;
    indices::Vector{SymIndex}=SymIndex[],
    coord::CoordExpr=LOCAL_COORD,
    reg::Regularization.T=regularization(f),
)::FieldAtom
    fam = field_family(f)
    return FieldAtom(
        name(fam),
        field_statistics(fam),
        field_kind_tag(fam),
        is_self_conjugate(fam),
        Int16(field_charge(fam)),
        field_indices(fam),
        orientation(f),
        branch_id(keldysh_index(f)),
        indices,
        coord,
        reg,
        derivative_multiindex(f),
        EMPTY_SYM_INDICES,
        fam.traits,
    )
end

@inline is_bosonic(a::FieldAtom) = a.stats === FieldStatistics.Bosonic
@inline is_fermionic(a::FieldAtom) = a.stats === FieldStatistics.Fermionic
@inline is_self_conjugate(a::FieldAtom) = a.real
@inline field_charge(a::FieldAtom) = Int(a.charge)
@inline signed_charge(a::FieldAtom) =
    a.orientation === Orientation.Unbarred ? Int(a.charge) : -Int(a.charge)
@inline field_kind_tag(a::FieldAtom) = a.kind
@inline indexed_derivatives(a::FieldAtom) = a.indexed_derivs

@inline function exchange_statistics(a::FieldAtom)
    return a.stats === FieldStatistics.Fermionic ? GrassmannExchange() : CommutingExchange()
end

@inline causal_structure(a::FieldAtom) = causal_structure(a.traits)

@inline function conjugation_structure(a::FieldAtom)
    return a.real ? RealConjugation() : ComplexConjugation()
end

@inline kms_statistics(a::FieldAtom) = kms_statistics(a.traits)

function reconstruct_atom(
    a::FieldAtom;
    orientation::Orientation.T=a.orientation,
    branch::BranchId=a.branch,
    indices::Vector{SymIndex}=copy(a.indices),
    coord::CoordExpr=a.coord,
    reg::Regularization.T=a.reg,
    deriv::DerivativeMultiIndex=a.deriv,
    indexed_derivs::Vector{SymIndex}=copy(a.indexed_derivs),
)::FieldAtom
    canon_o = a.real ? Orientation.Unbarred : orientation
    idvs = isempty(indexed_derivs) ? EMPTY_SYM_INDICES : stable_sort(indexed_derivs)
    return FieldAtom(
        a.name,
        a.stats,
        a.kind,
        a.real,
        a.charge,
        a.family_indices,
        canon_o,
        branch,
        indices,
        coord,
        reg,
        deriv,
        idvs,
        a.traits,
    )
end

function Base.isequal(a::FieldAtom, b::FieldAtom)::Bool
    return a.name === b.name &&
           a.stats === b.stats &&
           a.kind === b.kind &&
           a.real == b.real &&
           a.charge == b.charge &&
           isequal(a.family_indices, b.family_indices) &&
           a.orientation === b.orientation &&
           isequal(a.branch, b.branch) &&
           isequal(a.indices, b.indices) &&
           isequal(a.coord, b.coord) &&
           a.reg === b.reg &&
           isequal(a.deriv, b.deriv) &&
           isequal(a.indexed_derivs, b.indexed_derivs) &&
           isequal(a.traits, b.traits)
end
Base.:(==)(a::FieldAtom, b::FieldAtom) = isequal(a, b)
function Base.hash(a::FieldAtom, h::UInt)
    return hash(
        FieldAtom,
        hash(
            a.traits,
            hash(
                a.indexed_derivs,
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
                                                hash(
                                                    a.real,
                                                    hash(
                                                        a.kind,
                                                        hash(a.stats, hash(a.name, h)),
                                                    ),
                                                ),
                                            ),
                                        ),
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
    isequal(a.branch, b.branch) || return isless(a.branch, b.branch)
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
    ia, ib = length(a.indexed_derivs), length(b.indexed_derivs)
    ni = min(ia, ib)
    @inbounds for i in 1:ni
        isequal(a.indexed_derivs[i], b.indexed_derivs[i]) ||
            return isless(a.indexed_derivs[i], b.indexed_derivs[i])
    end
    ia == ib || return ia < ib
    a.stats === b.stats || return Int(a.stats) < Int(b.stats)
    a.kind === b.kind || return Int(a.kind) < Int(b.kind)
    a.real == b.real || return a.real < b.real
    a.charge == b.charge || return a.charge < b.charge
    return isless(a.traits, b.traits)
end

function bar(a::FieldAtom)::FieldAtom
    a.real && return a
    o = a.orientation === Orientation.Unbarred ? Orientation.Barred : Orientation.Unbarred
    return reconstruct_atom(a; orientation=o)
end
bar(f::FieldFamily)::FieldAtom = bar(field_atom(f))
Base.:(==)(a::FieldAtom, f::FieldFamily)::Bool = isequal(a, field_atom(f))
Base.:(==)(f::FieldFamily, a::FieldAtom)::Bool = isequal(field_atom(f), a)

function Base.adjoint(a::FieldAtom)::FieldAtom
    if is_fermionic(a) && !a.real && a.branch.kind === BranchKind.Rotated
        dual_slot = a.branch.slot == Int8(1) ? Int8(2) : Int8(1)
        dual_b = BranchId(BranchKind.Rotated, a.branch.fold, dual_slot)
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
            regularization(b),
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
function partial(a::FieldAtom, μ::SymIndex)::FieldAtom
    return reconstruct_atom(a; indexed_derivs=vcat(a.indexed_derivs, SymIndex[μ]))
end
partial(f::FieldFamily, μ::SymIndex)::FieldAtom = partial(field_atom(f), μ)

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
partial(f::Field, c::CoordExpr)::FieldAtom = partial(field_atom(f), c)
partial(f::Field, c::CoordExpr, n::Integer)::FieldAtom = partial(field_atom(f), c, n)
partial(f::Field, μ::SymIndex)::FieldAtom = partial(field_atom(f), μ)
partial(a::Union{CFieldAtom,CFieldFamily}, c::CoordExpr)::CFieldAtom =
    partial(a, _coord_axis_symbol(c))

"""Bind a quantum field family or atom to a specific contour [`BranchId`](@ref) (optionally on `fold`)."""
function at_branch(
    a::FieldAtom, b::BranchId; fold::Union{Nothing,Integer}=nothing
)::FieldAtom
    return reconstruct_atom(a; branch=fold === nothing ? b : BranchId(b; fold=fold))
end
function at_branch(
    f::FieldFamily, b::BranchId; fold::Union{Nothing,Integer}=nothing
)::FieldAtom
    return field_atom(f; branch=fold === nothing ? b : BranchId(b; fold=fold))
end
function at_branch(
    f::Union{FieldFamily,FieldAtom}, k::KeldyshIndex.T; fold::Integer=1
)::FieldAtom
    return at_branch(f, branch_id(k; fold=fold))
end
function at_branch(
    f::Union{FieldFamily,FieldAtom}, k::BosonIndex.T; fold::Integer=1
)::FieldAtom
    is_fermionic(f) && throw(
        ArgumentError(
            "Fermionic fields use Larkin-Ovchinnikov indices `1` / `2`, not `Classical` / `Quantum`",
        ),
    )
    return at_branch(f, branch_id(k; fold=fold))
end
function at_branch(f::Union{FieldFamily,FieldAtom}, i::Integer; fold::Integer=1)::FieldAtom
    is_fermionic(f) || throw(
        ArgumentError(
            "Bosonic fields use `Classical` / `Quantum`, not integer Larkin-Ovchinnikov indices 1 / 2",
        ),
    )
    return at_branch(f, branch_id(fermion_lo_keldysh_index(i); fold=fold))
end

# Indexing `[...]` binds contour branch and/or internal indices.
function Base.getindex(f::FieldFamily, b::BranchId; fold::Union{Nothing,Integer}=nothing)
    return field_atom(f; branch=fold === nothing ? b : BranchId(b; fold=fold))
end
function Base.getindex(f::FieldFamily, k::KeldyshIndex.T, fold::Integer, idxs::SymIndex...)
    return field_atom(f; branch=branch_id(k; fold=fold), indices=SymIndex[idxs...])
end
function Base.getindex(f::FieldFamily, k::BosonIndex.T, fold::Integer, idxs::SymIndex...)
    is_fermionic(f) && throw(
        ArgumentError(
            "Fermionic fields use Larkin-Ovchinnikov indices `$(name(f))[1]` / `$(name(f))[2]` (and `at_branch($(name(f)), 1; fold=$fold)` for multi-fold contours), not `Classical` / `Quantum`",
        ),
    )
    return field_atom(f; branch=branch_id(k; fold=fold), indices=SymIndex[idxs...])
end
function Base.getindex(f::FieldFamily, i::Integer, fold::Integer, idxs::SymIndex...)
    is_fermionic(f) || throw(
        ArgumentError(
            "Bosonic fields use `$(name(f))[Classical, $fold]` / `$(name(f))[Quantum, $fold]`, not integer Larkin-Ovchinnikov indices",
        ),
    )
    return throw(
        ArgumentError(
            "Ambiguous positional fold on integer Larkin-Ovchinnikov index; write `at_branch($(name(f)), $i; fold=$fold)`",
        ),
    )
end
function Base.getindex(
    f::FieldFamily, i::Integer, idx::SymIndex, rest::SymIndex...; fold::Integer=1
)
    is_fermionic(f) || throw(
        ArgumentError(
            "Bosonic fields use `$(name(f))[Classical, ...]` / `$(name(f))[Quantum, ...]`, not integer Larkin-Ovchinnikov indices 1 / 2",
        ),
    )
    return field_atom(
        f;
        branch=branch_id(fermion_lo_keldysh_index(i); fold=fold),
        indices=SymIndex[idx, rest...],
    )
end
function Base.getindex(f::FieldFamily, b::BranchId, fold::Integer, idxs::SymIndex...)
    return field_atom(f; branch=BranchId(b; fold=fold), indices=SymIndex[idxs...])
end
function Base.getindex(f::FieldFamily, ::typeof(+); fold::Integer=1)
    return field_atom(f; branch=BranchId(BranchKind.Contour, Int16(fold), Int8(1)))
end
function Base.getindex(f::FieldFamily, ::typeof(+), fold::Integer, idxs::SymIndex...)
    return field_atom(
        f;
        branch=BranchId(BranchKind.Contour, Int16(fold), Int8(1)),
        indices=SymIndex[idxs...],
    )
end
function Base.getindex(f::FieldFamily, ::typeof(-); fold::Integer=1)
    return field_atom(f; branch=BranchId(BranchKind.Contour, Int16(fold), Int8(-1)))
end
function Base.getindex(f::FieldFamily, ::typeof(-), fold::Integer, idxs::SymIndex...)
    return field_atom(
        f;
        branch=BranchId(BranchKind.Contour, Int16(fold), Int8(-1)),
        indices=SymIndex[idxs...],
    )
end
function Base.getindex(f::FieldFamily, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, k::KeldyshIndex.T, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=branch_id(k), indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, k::BosonIndex.T, idx::SymIndex, rest::SymIndex...)
    is_fermionic(f) && throw(
        ArgumentError(
            "Fermionic fields use Larkin-Ovchinnikov indices `$(name(f))[1, ...]` / `$(name(f))[2, ...]`, not `Classical` / `Quantum`",
        ),
    )
    return field_atom(f; branch=branch_id(k), indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, b::BranchId, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=b, indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, ::typeof(+), idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=Forward, indices=SymIndex[idx, rest...])
end
function Base.getindex(f::FieldFamily, ::typeof(-), idx::SymIndex, rest::SymIndex...)
    return field_atom(f; branch=Backward, indices=SymIndex[idx, rest...])
end

function Base.getindex(f::Field, idx::SymIndex, rest::SymIndex...)
    return field_atom(f; indices=SymIndex[idx, rest...])
end
function Base.getindex(f::Field, b::BranchId, idxs::SymIndex...)
    return field_atom(f)[b, idxs...]
end
function Base.getindex(f::Field, k::KeldyshIndex.T, idxs::SymIndex...)
    return field_atom(f)[k, idxs...]
end
function Base.getindex(f::Field, k::BosonIndex.T, idxs::SymIndex...)
    return field_atom(f)[k, idxs...]
end
function Base.getindex(f::Field, i::Integer, idxs::SymIndex...; fold::Integer=1)
    return getindex(field_atom(f), i, idxs...; fold=fold)
end
function Base.getindex(f::Field, ::typeof(+), idxs::SymIndex...)
    return field_atom(f)[+, idxs...]
end
function Base.getindex(f::Field, ::typeof(-), idxs::SymIndex...)
    return field_atom(f)[-, idxs...]
end

function Base.getindex(a::FieldAtom, idx::SymIndex, rest::SymIndex...)
    return reconstruct_atom(a; indices=vcat(a.indices, SymIndex[idx, rest...]))
end
function Base.getindex(a::FieldAtom, k::KeldyshIndex.T; fold::Integer=1)
    return reconstruct_atom(a; branch=branch_id(k; fold=fold))
end
function Base.getindex(a::FieldAtom, k::BosonIndex.T; fold::Integer=1)
    is_fermionic(a) && throw(
        ArgumentError(
            "Fermionic fields use Larkin-Ovchinnikov indices `$(a.name)[1]` / `$(a.name)[2]`, not `Classical` / `Quantum`",
        ),
    )
    return reconstruct_atom(a; branch=branch_id(k; fold=fold))
end
function Base.getindex(a::FieldAtom, i::Integer; fold::Integer=1)
    is_fermionic(a) || throw(
        ArgumentError(
            "Bosonic fields use `$(a.name)[Classical]` / `$(a.name)[Quantum]`, not integer Larkin-Ovchinnikov indices 1 / 2",
        ),
    )
    return reconstruct_atom(a; branch=branch_id(fermion_lo_keldysh_index(i); fold=fold))
end
function Base.getindex(a::FieldAtom, k::KeldyshIndex.T, fold::Integer, idxs::SymIndex...)
    return reconstruct_atom(
        a; branch=branch_id(k; fold=fold), indices=vcat(a.indices, SymIndex[idxs...])
    )
end
function Base.getindex(a::FieldAtom, k::BosonIndex.T, fold::Integer, idxs::SymIndex...)
    is_fermionic(a) && throw(
        ArgumentError(
            "Fermionic fields use Larkin-Ovchinnikov indices `$(a.name)[1]` / `$(a.name)[2]` (and `at_branch($(a.name), 1; fold=$fold)` for multi-fold contours), not `Classical` / `Quantum`",
        ),
    )
    return reconstruct_atom(
        a; branch=branch_id(k; fold=fold), indices=vcat(a.indices, SymIndex[idxs...])
    )
end
function Base.getindex(a::FieldAtom, i::Integer, fold::Integer, idxs::SymIndex...)
    is_fermionic(a) || throw(
        ArgumentError(
            "Bosonic fields use `$(a.name)[Classical, $fold]` / `$(a.name)[Quantum, $fold]`, not integer Larkin-Ovchinnikov indices",
        ),
    )
    return throw(
        ArgumentError(
            "Ambiguous positional fold on integer Larkin-Ovchinnikov index; write `at_branch($(a.name), $i; fold=$fold)`",
        ),
    )
end
function Base.getindex(a::FieldAtom, k::KeldyshIndex.T, idx::SymIndex, rest::SymIndex...)
    return reconstruct_atom(
        a; branch=branch_id(k), indices=vcat(a.indices, SymIndex[idx, rest...])
    )
end
function Base.getindex(a::FieldAtom, k::BosonIndex.T, idx::SymIndex, rest::SymIndex...)
    is_fermionic(a) && throw(
        ArgumentError(
            "Fermionic fields use Larkin-Ovchinnikov indices `$(a.name)[1, ...]` / `$(a.name)[2, ...]`, not `Classical` / `Quantum`",
        ),
    )
    return reconstruct_atom(
        a; branch=branch_id(k), indices=vcat(a.indices, SymIndex[idx, rest...])
    )
end
function Base.getindex(
    a::FieldAtom, i::Integer, idx::SymIndex, rest::SymIndex...; fold::Integer=1
)
    is_fermionic(a) || throw(
        ArgumentError(
            "Bosonic fields use `$(a.name)[Classical, ...]` / `$(a.name)[Quantum, ...]`, not integer Larkin-Ovchinnikov indices 1 / 2",
        ),
    )
    return reconstruct_atom(
        a;
        branch=branch_id(fermion_lo_keldysh_index(i); fold=fold),
        indices=vcat(a.indices, SymIndex[idx, rest...]),
    )
end
function Base.getindex(a::FieldAtom, b::BranchId; fold::Union{Nothing,Integer}=nothing)
    return reconstruct_atom(a; branch=fold === nothing ? b : BranchId(b; fold=fold))
end
function Base.getindex(a::FieldAtom, b::BranchId, fold::Integer, idxs::SymIndex...)
    return reconstruct_atom(
        a; branch=BranchId(b; fold=fold), indices=vcat(a.indices, SymIndex[idxs...])
    )
end
function Base.getindex(a::FieldAtom, b::BranchId, idx::SymIndex, rest::SymIndex...)
    return reconstruct_atom(a; branch=b, indices=vcat(a.indices, SymIndex[idx, rest...]))
end
function Base.getindex(a::FieldAtom, ::typeof(+); fold::Integer=1)
    return reconstruct_atom(a; branch=BranchId(BranchKind.Contour, Int16(fold), Int8(1)))
end
function Base.getindex(a::FieldAtom, ::typeof(+), fold::Integer, idxs::SymIndex...)
    return reconstruct_atom(
        a;
        branch=BranchId(BranchKind.Contour, Int16(fold), Int8(1)),
        indices=vcat(a.indices, SymIndex[idxs...]),
    )
end
function Base.getindex(a::FieldAtom, ::typeof(+), idx::SymIndex, rest::SymIndex...)
    return reconstruct_atom(
        a; branch=Forward, indices=vcat(a.indices, SymIndex[idx, rest...])
    )
end
function Base.getindex(a::FieldAtom, ::typeof(-); fold::Integer=1)
    return reconstruct_atom(a; branch=BranchId(BranchKind.Contour, Int16(fold), Int8(-1)))
end
function Base.getindex(a::FieldAtom, ::typeof(-), fold::Integer, idxs::SymIndex...)
    return reconstruct_atom(
        a;
        branch=BranchId(BranchKind.Contour, Int16(fold), Int8(-1)),
        indices=vcat(a.indices, SymIndex[idxs...]),
    )
end
function Base.getindex(a::FieldAtom, ::typeof(-), idx::SymIndex, rest::SymIndex...)
    return reconstruct_atom(
        a; branch=Backward, indices=vcat(a.indices, SymIndex[idx, rest...])
    )
end

# Calling `(...)` binds spacetime coordinates and/or Trotter regularization.
(f::FieldFamily)(c::CoordExpr) = field_atom(f; coord=c)
(f::FieldFamily)(r::Regularization.T) = field_atom(f; reg=r)
(f::FieldFamily)(c::CoordExpr, r::Regularization.T) = field_atom(f; coord=c, reg=r)
(a::FieldAtom)(c::CoordExpr) = reconstruct_atom(a; coord=c)
(a::FieldAtom)(r::Regularization.T) = reconstruct_atom(a; reg=r)
(a::FieldAtom)(c::CoordExpr, r::Regularization.T) = reconstruct_atom(a; coord=c, reg=r)
(f::Field)(c::CoordExpr) = field_atom(f; coord=c)
(f::Field)(c::CoordExpr, r::Regularization.T) = field_atom(f; coord=c, reg=r)

function Base.show(io::IO, a::FieldAtom)
    for axis in derivative_axes(a.deriv)
        write(io, "∂_", string(axis), " ")
    end
    for idx in a.indexed_derivs
        write(io, "∂_")
        show(io, idx)
        write(io, " ")
    end
    a.orientation === Orientation.Barred && write(io, "bar(")
    write(io, string(a.name))
    if a.branch.kind === BranchKind.Contour
        if a.branch.fold == Int16(1)
            write(io, a.branch.slot > 0 ? "[+]" : "[-]")
        else
            write(io, "[", string(Int(a.branch.fold)), a.branch.slot > 0 ? "+" : "-", "]")
        end
    elseif a.branch.kind === BranchKind.Rotated
        if is_bosonic(a)
            write(io, a.branch.slot == Int8(1) ? "_q" : "_c")
        else
            write(io, a.branch.slot == Int8(1) ? "_1" : "_2")
        end
        a.branch.fold != Int16(1) && write(io, "[f", string(Int(a.branch.fold)), "]")
    elseif a.branch.kind === BranchKind.Imaginary
        write(io, "[M]")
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
    if a.reg === Regularization.Plus
        write(io, "⁺")
    elseif a.reg === Regularization.Minus
        write(io, "⁻")
    end
    a.orientation === Orientation.Barred && write(io, ")")
    return nothing
end

# TermInterface v2 on FieldAtom: virtual `partial` call nodes for symbolic rewriting!
function TermInterface.iscall(a::FieldAtom)::Bool
    return !isempty(a.deriv) || !isempty(a.indexed_derivs)
end

function TermInterface.operation(a::FieldAtom)
    TermInterface.iscall(a) && return partial
    return throw(ArgumentError("non-call FieldAtom has no operation"))
end

function _strip_one_fixed_deriv(d::DerivativeMultiIndex)::Tuple{DerivativeMultiIndex,Symbol}
    axes = derivative_axes(d)
    last_ax = pop!(axes)
    return (DerivativeMultiIndex(axes), last_ax)
end

function TermInterface.arguments(a::FieldAtom)
    if !isempty(a.indexed_derivs)
        rem = copy(a.indexed_derivs)
        last_idx = pop!(rem)
        return Any[reconstruct_atom(a; indexed_derivs=rem), last_idx]
    elseif !isempty(a.deriv)
        new_d, last_ax = _strip_one_fixed_deriv(a.deriv)
        return Any[reconstruct_atom(a; deriv=new_d), last_ax]
    end
    return Any[]
end

function TermInterface.maketerm(::Type{FieldAtom}, f, args, metadata=nothing)
    return f(args...)
end
