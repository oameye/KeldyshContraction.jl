# Open index spaces, symbolic indices with UInt16 copy IDs, open AbstractTensor protocol,
# and unified exact tensor contraction engine (Delta, Pauli, Epsilon, SUNGenerator, custom).

#########################
#  AbstractIndexSpace
#########################

"""
    AbstractIndexSpace

Open abstract supertype for internal symmetry index spaces. Subtypes should implement
`space_name(s)::Symbol` and `space_dim(s)::DimPoly`.
"""
abstract type AbstractIndexSpace end

"""
    IndexSpace(name::Symbol, dim)

Concrete internal index space with symbolic or concrete dimension `dim::DimPoly`.
"""
struct IndexSpace <: AbstractIndexSpace
    name::Symbol
    dim::DimPoly
end

IndexSpace(name::Symbol, n::Number) = IndexSpace(name, DimPoly(n))

space_name(s::IndexSpace)::Symbol = s.name
space_dim(s::IndexSpace)::DimPoly = s.dim
as_index_space(s::IndexSpace)::IndexSpace = s
as_index_space(s::AbstractIndexSpace)::IndexSpace = IndexSpace(space_name(s), space_dim(s))
function as_index_space(d::DimPoly)::IndexSpace
    vars = dim_variables(d)
    name = length(vars) == 1 ? only(vars) : Symbol(string(d))
    return IndexSpace(name, d)
end
as_index_space(n::Integer)::IndexSpace = IndexSpace(Symbol(:d, Int(n)), DimPoly(n))

"""Standard 2-dimensional spin-1/2 fundamental space (`dim = 2`)."""
SpinSpace() = IndexSpace(:spin, DimPoly(2))

"""Standard 3-dimensional Pauli / SO(3) adjoint space (`dim = 3`)."""
PauliSpace() = IndexSpace(:pauli, DimPoly(3))

function Base.isequal(a::IndexSpace, b::IndexSpace)::Bool
    return a.name === b.name && isequal(a.dim, b.dim)
end
Base.:(==)(a::IndexSpace, b::IndexSpace) = isequal(a, b)
Base.hash(s::IndexSpace, h::UInt) = hash(IndexSpace, hash(s.dim, hash(s.name, h)))
function Base.isless(a::IndexSpace, b::IndexSpace)::Bool
    a.name === b.name || return isless(a.name, b.name)
    return isless(a.dim, b.dim)
end

function Base.show(io::IO, s::IndexSpace)
    write(io, "IndexSpace(:", string(s.name), ", ")
    show(io, s.dim)
    write(io, ")")
    return nothing
end

#########################
#       SymIndex
#########################

const EXTERNAL_COPY_ID = typemax(UInt16)

"""
    SymIndex(name::Symbol, space::IndexSpace, copy_id::UInt16=UInt16(0))

Symbolic internal index living in `space`. Dummy indices receive vertex-copy IDs
`copy_id = UInt16(v)` during contraction without string allocations; external legs use
`copy_id = typemax(UInt16)`.
"""
struct SymIndex
    name::Symbol
    space::IndexSpace
    copy_id::UInt16
end

function SymIndex(name::Symbol, space::AbstractIndexSpace, copy_id::Integer=0)
    return SymIndex(name, as_index_space(space), UInt16(copy_id))
end

function with_copy_id(idx::SymIndex, copy_id::Integer)
    return SymIndex(idx.name, idx.space, UInt16(copy_id))
end

function Base.isequal(a::SymIndex, b::SymIndex)::Bool
    return a.name === b.name && a.copy_id == b.copy_id && isequal(a.space, b.space)
end
Base.:(==)(a::SymIndex, b::SymIndex) = isequal(a, b)
function Base.hash(idx::SymIndex, h::UInt)
    return hash(SymIndex, hash(idx.copy_id, hash(idx.space, hash(idx.name, h))))
end
function Base.isless(a::SymIndex, b::SymIndex)::Bool
    isequal(a.space, b.space) || return isless(a.space, b.space)
    a.copy_id == b.copy_id || return a.copy_id < b.copy_id
    return isless(a.name, b.name)
end

function Base.show(io::IO, idx::SymIndex)
    write(io, string(idx.name))
    if idx.copy_id != UInt16(0) && idx.copy_id != EXTERNAL_COPY_ID
        write(io, "_", string(Int(idx.copy_id)))
    end
    return nothing
end

"""
    @indices a b :: space
    @indices (a, b) in space
    @indices a in space

Declare symbolic internal indices belonging to `space` (an `AbstractIndexSpace` or `DimPoly`).
Multiple groups can be declared in a single call, e.g. `@indices (a, b) in N σ in SpinSpace()`.
"""
macro indices(args...)
    isempty(args) && throw(ArgumentError("@indices expects at least one index declaration"))
    defs = Expr[]
    all_syms = Symbol[]
    pending = Symbol[]

    function _emit_group!(syms::Vector{Symbol}, space_expr)
        space_var = gensym(:space)
        inits = Expr[:($space_var = as_index_space($(esc(space_expr))))]
        vals = Expr[:(SymIndex($(QuoteNode(s)), $space_var, UInt16(0))) for s in syms]
        lhs = length(syms) == 1 ? esc(syms[1]) : Expr(:tuple, map(esc, syms)...)
        rhs = length(syms) == 1 ? vals[1] : Expr(:tuple, vals...)
        push!(defs, :($lhs = let $(inits...)
            $rhs
        end))
        append!(all_syms, syms)
        return nothing
    end

    for arg in args
        if arg isa Symbol
            push!(pending, arg)
        elseif arg isa Expr && arg.head === :(::) && length(arg.args) == 2
            lhs, space_expr = arg.args[1], arg.args[2]
            group = copy(pending)
            empty!(pending)
            if lhs isa Symbol
                push!(group, lhs)
            elseif lhs isa Expr && lhs.head === :tuple
                for x in lhs.args
                    x isa Symbol || throw(
                        ArgumentError("@indices variable names must be symbols, got $x")
                    )
                    push!(group, x)
                end
            else
                throw(ArgumentError("@indices variable names must be symbols, got $lhs"))
            end
            _emit_group!(group, space_expr)
        elseif arg isa Expr &&
            arg.head === :call &&
            length(arg.args) == 3 &&
            (arg.args[1] === :in || arg.args[1] === :∈)
            lhs, space_expr = arg.args[2], arg.args[3]
            group = copy(pending)
            empty!(pending)
            if lhs isa Symbol
                push!(group, lhs)
            elseif lhs isa Expr && lhs.head === :tuple
                for x in lhs.args
                    x isa Symbol || throw(
                        ArgumentError("@indices variable names must be symbols, got $x")
                    )
                    push!(group, x)
                end
            else
                throw(ArgumentError("@indices variable names must be symbols, got $lhs"))
            end
            _emit_group!(group, space_expr)
        else
            throw(
                ArgumentError(
                    "@indices expects declarations of the form `@indices a b :: space` or `@indices (a, b) in space`, got $arg",
                ),
            )
        end
    end

    isempty(pending) || throw(
        ArgumentError(
            "@indices missing space for $(pending); use `@indices a b :: space` or `@indices (a, b) in space`",
        ),
    )

    names = map(esc, all_syms)
    return Expr(:block, defs..., :(tuple($(names...))))
end

#########################
#    AbstractTensor
#########################

"""
    AbstractTensor

Open abstract supertype for symbolic internal-symmetry tensors.

Subtypes must implement:
- `tensor_indices(t)::Vector{SymIndex}`
- `relabel_indices(t, f)`

Optional overrides:
- `tensor_name(t)::Symbol` (defaults to `nameof(typeof(t))`)
"""
abstract type AbstractTensor end

tensor_name(t::AbstractTensor)::Symbol = nameof(typeof(t))

@enumx TensorKind::UInt8 begin
    Delta = 0
    Epsilon = 1
    Pauli = 2
    SUNGenerator = 3
    Custom = 4
end

"""Concrete storage node for any `AbstractTensor` inside `QExpr` and `TensorExpr`."""
struct TensorAtom
    kind::TensorKind.T
    name::Symbol
    indices::Vector{SymIndex}
end

function Base.isequal(a::TensorAtom, b::TensorAtom)::Bool
    return a.kind === b.kind && a.name === b.name && isequal(a.indices, b.indices)
end
Base.:(==)(a::TensorAtom, b::TensorAtom) = isequal(a, b)
function Base.hash(t::TensorAtom, h::UInt)
    return hash(TensorAtom, hash(t.indices, hash(t.name, hash(t.kind, h))))
end
function Base.isless(a::TensorAtom, b::TensorAtom)::Bool
    a.kind === b.kind || return Int(a.kind) < Int(b.kind)
    a.name === b.name || return isless(a.name, b.name)
    na, nb = length(a.indices), length(b.indices)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.indices[i], b.indices[i]) || return isless(a.indices[i], b.indices[i])
    end
    return na < nb
end

function Base.show(io::IO, t::TensorAtom)
    label = if t.kind === TensorKind.Delta
        "δ"
    elseif t.kind === TensorKind.Epsilon
        "ϵ"
    elseif t.kind === TensorKind.Pauli
        "σ"
    elseif t.kind === TensorKind.SUNGenerator
        "T"
    else
        string(t.name)
    end
    write(io, label, "(")
    for (i, idx) in enumerate(t.indices)
        i > 1 && write(io, ",")
        show(io, idx)
    end
    write(io, ")")
    return nothing
end

"""Symmetric Kronecker delta `δ(a, b)` on a single `IndexSpace`."""
struct Delta <: AbstractTensor
    first::SymIndex
    second::SymIndex

    function Delta(a::SymIndex, b::SymIndex)
        isequal(a.space, b.space) || throw(
            ArgumentError(
                "Delta indices must share an IndexSpace, got $(a.space) and $(b.space)"
            ),
        )
        return isless(b, a) ? new(b, a) : new(a, b)
    end
end

tensor_indices(d::Delta) = SymIndex[d.first, d.second]
relabel_indices(d::Delta, f) = Delta(f(d.first), f(d.second))
tensor_atom(d::Delta) = TensorAtom(TensorKind.Delta, :δ, SymIndex[d.first, d.second])
Base.isequal(a::Delta, b::Delta) = isequal(a.first, b.first) && isequal(a.second, b.second)
Base.:(==)(a::Delta, b::Delta) = isequal(a, b)
Base.hash(d::Delta, h::UInt) = hash(Delta, hash(d.second, hash(d.first, h)))
Base.show(io::IO, d::Delta) = show(io, tensor_atom(d))

"""Three-index totally antisymmetric tensor `ϵ(a, b, c)`."""
struct Epsilon <: AbstractTensor
    first::SymIndex
    second::SymIndex
    third::SymIndex

    function Epsilon(a::SymIndex, b::SymIndex, c::SymIndex)
        (isequal(a.space, b.space) && isequal(b.space, c.space)) ||
            throw(ArgumentError("Epsilon indices must share an IndexSpace"))
        return new(a, b, c)
    end
end

tensor_indices(e::Epsilon) = SymIndex[e.first, e.second, e.third]
relabel_indices(e::Epsilon, f) = Epsilon(f(e.first), f(e.second), f(e.third))
function tensor_atom(e::Epsilon)
    return TensorAtom(TensorKind.Epsilon, :ϵ, SymIndex[e.first, e.second, e.third])
end
function Base.isequal(a::Epsilon, b::Epsilon)
    return isequal(a.first, b.first) &&
           isequal(a.second, b.second) &&
           isequal(a.third, b.third)
end
Base.:(==)(a::Epsilon, b::Epsilon) = isequal(a, b)
function Base.hash(e::Epsilon, h::UInt)
    return hash(Epsilon, hash(e.third, hash(e.second, hash(e.first, h))))
end
Base.show(io::IO, e::Epsilon) = show(io, tensor_atom(e))

"""Spin-1/2 Pauli matrix `σ(μ, α, β)`."""
struct Pauli <: AbstractTensor
    axis::SymIndex
    row::SymIndex
    col::SymIndex

    function Pauli(axis::SymIndex, row::SymIndex, col::SymIndex)
        isequal(row.space, col.space) ||
            throw(ArgumentError("Pauli spin indices must share an IndexSpace"))
        space_dim(axis.space) == DimPoly(3) || throw(
            ArgumentError(
                "Pauli axis index must belong to a 3-dimensional space, got $(space_dim(axis.space))",
            ),
        )
        space_dim(row.space) == DimPoly(2) || throw(
            ArgumentError(
                "Pauli spin indices must belong to a 2-dimensional space, got $(space_dim(row.space))",
            ),
        )
        return new(axis, row, col)
    end
end

tensor_indices(p::Pauli) = SymIndex[p.axis, p.row, p.col]
relabel_indices(p::Pauli, f) = Pauli(f(p.axis), f(p.row), f(p.col))
tensor_atom(p::Pauli) = TensorAtom(TensorKind.Pauli, :σ, SymIndex[p.axis, p.row, p.col])
function Base.isequal(a::Pauli, b::Pauli)
    return isequal(a.axis, b.axis) && isequal(a.row, b.row) && isequal(a.col, b.col)
end
Base.:(==)(a::Pauli, b::Pauli) = isequal(a, b)
Base.hash(p::Pauli, h::UInt) = hash(Pauli, hash(p.col, hash(p.row, hash(p.axis, h))))
Base.show(io::IO, p::Pauli) = show(io, tensor_atom(p))

"""`SU(N)` fundamental generator `T(A, i, j)` normalized by `Tr(T^A T^B) = (1/2) δ^{AB}`."""
struct SUNGenerator <: AbstractTensor
    gen::SymIndex
    row::SymIndex
    col::SymIndex

    function SUNGenerator(gen::SymIndex, row::SymIndex, col::SymIndex)
        isequal(row.space, col.space) || throw(
            ArgumentError("SUNGenerator fundamental indices must share an IndexSpace")
        )
        return new(gen, row, col)
    end
end

tensor_indices(t::SUNGenerator) = SymIndex[t.gen, t.row, t.col]
relabel_indices(t::SUNGenerator, f) = SUNGenerator(f(t.gen), f(t.row), f(t.col))
function tensor_atom(t::SUNGenerator)
    return TensorAtom(TensorKind.SUNGenerator, :T, SymIndex[t.gen, t.row, t.col])
end
function Base.isequal(a::SUNGenerator, b::SUNGenerator)
    return isequal(a.gen, b.gen) && isequal(a.row, b.row) && isequal(a.col, b.col)
end
Base.:(==)(a::SUNGenerator, b::SUNGenerator) = isequal(a, b)
function Base.hash(t::SUNGenerator, h::UInt)
    return hash(SUNGenerator, hash(t.col, hash(t.row, hash(t.gen, h))))
end
Base.show(io::IO, t::SUNGenerator) = show(io, tensor_atom(t))

function tensor_atom(t::AbstractTensor)::TensorAtom
    return TensorAtom(TensorKind.Custom, tensor_name(t), tensor_indices(t))
end

#########################
#      TensorExpr
#########################

function _canonicalize_tensor_atom(t::TensorAtom)::Tuple{Int8,TensorAtom}
    if t.kind === TensorKind.Delta
        a, b = t.indices[1], t.indices[2]
        return if isless(b, a)
            (Int8(1), TensorAtom(t.kind, t.name, SymIndex[b, a]))
        else
            (Int8(1), t)
        end
    elseif t.kind === TensorKind.Epsilon
        a, b, c = t.indices[1], t.indices[2], t.indices[3]
        if isequal(a, b) || isequal(b, c) || isequal(a, c)
            return (Int8(0), t)
        end
        s = Int8(1)
        x, y, z = a, b, c
        if isless(y, x)
            x, y = y, x
            s = -s
        end
        if isless(z, y)
            y, z = z, y
            s = -s
        end
        if isless(y, x)
            x, y = y, x
            s = -s
        end
        return (s, TensorAtom(TensorKind.Epsilon, :ϵ, SymIndex[x, y, z]))
    end
    return (Int8(1), t)
end

function _canonicalize_tensor_list(
    atoms::Vector{TensorAtom}
)::Tuple{Int8,Vector{TensorAtom}}
    isempty(atoms) && return (Int8(1), TensorAtom[])
    sign = Int8(1)
    out = TensorAtom[]
    sizehint!(out, length(atoms))
    for a in atoms
        s, ca = _canonicalize_tensor_atom(a)
        iszero(s) && return (Int8(0), TensorAtom[])
        sign *= s
        push!(out, ca)
    end
    sort!(out)
    return (sign, out)
end

function _tensor_list_isless(a::Vector{TensorAtom}, b::Vector{TensorAtom})::Bool
    na, nb = length(a), length(b)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a[i], b[i]) || return isless(a[i], b[i])
    end
    return na < nb
end

function _normalize_tensor_expr_terms(
    raw::Vector{Pair{Vector{TensorAtom},DimPoly}}
)::Vector{Pair{Vector{TensorAtom},DimPoly}}
    isempty(raw) && return Pair{Vector{TensorAtom},DimPoly}[]
    canon = Pair{Vector{TensorAtom},DimPoly}[]
    sizehint!(canon, length(raw))
    for (atoms, coeff) in raw
        iszero(coeff) && continue
        s, ca = _canonicalize_tensor_list(atoms)
        iszero(s) && continue
        push!(canon, ca => (s == 1 ? coeff : -coeff))
    end
    isempty(canon) && return canon
    sort!(canon; by=first, lt=_tensor_list_isless)
    out = Pair{Vector{TensorAtom},DimPoly}[]
    sizehint!(out, length(canon))
    cur_k = canon[1].first
    cur_v = canon[1].second
    @inbounds for i in 2:length(canon)
        k, v = canon[i]
        if isequal(k, cur_k)
            cur_v = cur_v + v
        else
            !iszero(cur_v) && push!(out, cur_k => cur_v)
            cur_k = k
            cur_v = v
        end
    end
    !iszero(cur_v) && push!(out, cur_k => cur_v)
    return out
end

"""Exact linear combination of products of `TensorAtom`s with `DimPoly` coefficients."""
struct TensorExpr
    terms::Vector{Pair{Vector{TensorAtom},DimPoly}}

    function TensorExpr(terms::Vector{Pair{Vector{TensorAtom},DimPoly}})
        return new(_normalize_tensor_expr_terms(terms))
    end
end

TensorExpr() = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[])
function TensorExpr(p::DimPoly)
    iszero(p) && return TensorExpr()
    return TensorExpr(Pair{Vector{TensorAtom},DimPoly}[TensorAtom[] => p])
end
TensorExpr(c::Number) = TensorExpr(DimPoly(c))
function TensorExpr(t::TensorAtom, coeff::DimPoly=one(DimPoly))
    return TensorExpr(Pair{Vector{TensorAtom},DimPoly}[TensorAtom[t] => coeff])
end
function TensorExpr(t::AbstractTensor, coeff::DimPoly=one(DimPoly))
    return TensorExpr(tensor_atom(t), coeff)
end

Base.zero(::Type{TensorExpr}) = TensorExpr()
Base.zero(::TensorExpr) = TensorExpr()
Base.one(::Type{TensorExpr}) = TensorExpr(one(DimPoly))
Base.one(::TensorExpr) = TensorExpr(one(DimPoly))
Base.iszero(e::TensorExpr) = isempty(e.terms)
function Base.isone(e::TensorExpr)
    return length(e.terms) == 1 && isempty(e.terms[1].first) && isone(e.terms[1].second)
end

Base.isequal(a::TensorExpr, b::TensorExpr) = isequal(a.terms, b.terms)
Base.:(==)(a::TensorExpr, b::TensorExpr) = isequal(a, b)
Base.hash(e::TensorExpr, h::UInt) = hash(TensorExpr, hash(e.terms, h))

function Base.:-(e::TensorExpr)
    return TensorExpr(Pair{Vector{TensorAtom},DimPoly}[k => -v for (k, v) in e.terms])
end
function Base.:+(a::TensorExpr, b::TensorExpr)::TensorExpr
    isempty(a.terms) && return b
    isempty(b.terms) && return a
    raw = Vector{Pair{Vector{TensorAtom},DimPoly}}(undef, length(a.terms) + length(b.terms))
    copyto!(raw, 1, a.terms, 1, length(a.terms))
    copyto!(raw, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return TensorExpr(raw)
end
Base.:-(a::TensorExpr, b::TensorExpr) = a + (-b)
function Base.:*(a::TensorExpr, b::TensorExpr)::TensorExpr
    (iszero(a) || iszero(b)) && return zero(TensorExpr)
    raw = Pair{Vector{TensorAtom},DimPoly}[]
    sizehint!(raw, length(a.terms) * length(b.terms))
    for (ka, va) in a.terms, (kb, vb) in b.terms
        push!(raw, vcat(ka, kb) => (va * vb))
    end
    return TensorExpr(raw)
end

Base.:*(c::Union{Number,DimPoly}, e::TensorExpr) = TensorExpr(c) * e
Base.:*(e::TensorExpr, c::Union{Number,DimPoly}) = e * TensorExpr(c)
Base.:*(t::AbstractTensor, e::TensorExpr) = TensorExpr(t) * e
Base.:*(e::TensorExpr, t::AbstractTensor) = e * TensorExpr(t)
Base.:*(a::AbstractTensor, b::AbstractTensor) = TensorExpr(a) * TensorExpr(b)
Base.:+(a::AbstractTensor, b::AbstractTensor) = TensorExpr(a) + TensorExpr(b)
Base.:-(a::AbstractTensor, b::AbstractTensor) = TensorExpr(a) - TensorExpr(b)
Base.:-(a::AbstractTensor) = -TensorExpr(a)
function Base.:*(c::Union{Number,DimPoly}, t::AbstractTensor)
    return TensorExpr(t, c isa DimPoly ? c : DimPoly(c))
end
Base.:*(t::AbstractTensor, c::Union{Number,DimPoly}) = c * t

#########################
#  Contraction Engine
#########################

function _relabel_tensor_atom(t::TensorAtom, src::SymIndex, dst::SymIndex)::TensorAtom
    new_idxs = SymIndex[isequal(i, src) ? dst : i for i in t.indices]
    return TensorAtom(t.kind, t.name, new_idxs)
end

function _sym_index_count(target::SymIndex, atoms::Vector{TensorAtom})::Int
    cnt = 0
    @inbounds for a in atoms
        for idx in a.indices
            isequal(idx, target) && (cnt += 1)
        end
    end
    return cnt
end

function _sym_index_occurs_elsewhere(
    target::SymIndex, atoms::Vector{TensorAtom}, skip_i::Int
)::Bool
    @inbounds for j in eachindex(atoms)
        j == skip_i && continue
        for idx in atoms[j].indices
            isequal(idx, target) && return true
        end
    end
    return false
end

function _repeated_sym_indices(atoms::Vector{TensorAtom})::Set{SymIndex}
    counts = Dict{SymIndex,Int}()
    for a in atoms
        for idx in a.indices
            counts[idx] = get(counts, idx, 0) + 1
        end
    end
    out = Set{SymIndex}()
    for (idx, cnt) in counts
        cnt >= 2 && push!(out, idx)
    end
    return out
end

function _try_contract_tensor_delta!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    contracted::Set{SymIndex},
)::Bool
    for i in eachindex(atoms)
        a = atoms[i]
        a.kind === TensorKind.Delta || continue
        i1, i2 = a.indices[1], a.indices[2]
        if isequal(i1, i2)
            rem = TensorAtom[atoms[j] for j in eachindex(atoms) if j != i]
            if !(i1 in contracted) || _sym_index_occurs_elsewhere(i1, atoms, i)
                push!(worklist, (rem, c))
                return true
            end
            push!(worklist, (rem, c * space_dim(i1.space)))
            return true
        end
        in1 = i1 in contracted
        in2 = i2 in contracted
        if !(in1 || in2)
            # Deduplicate identical free deltas: δ(a, b) * δ(a, b) = δ(a, b)
            for j in (i + 1):length(atoms)
                if isequal(atoms[j], a)
                    rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != j]
                    push!(worklist, (rem, c))
                    return true
                end
            end
            continue
        end
        src, dst = in2 ? (i2, i1) : (i1, i2)
        rem = TensorAtom[
            _relabel_tensor_atom(atoms[j], src, dst) for j in eachindex(atoms) if j != i
        ]
        push!(worklist, (rem, c))
        return true
    end
    return false
end

function _try_contract_tensor_pauli_fierz!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    contracted::Set{SymIndex},
)::Bool
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.kind === TensorKind.Pauli || continue
        (ai.indices[1] in contracted && _sym_index_count(ai.indices[1], atoms) == 2) ||
            continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.kind === TensorKind.Pauli || continue
            isequal(ai.indices[1], aj.indices[1]) || continue
            rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != i && k != j]
            α, β = ai.indices[2], ai.indices[3]
            γ, δ = aj.indices[2], aj.indices[3]
            t1 = vcat(rem, TensorAtom[tensor_atom(Delta(α, δ)), tensor_atom(Delta(β, γ))])
            t2 = vcat(rem, TensorAtom[tensor_atom(Delta(α, β)), tensor_atom(Delta(γ, δ))])
            push!(worklist, (t1, 2 * c))
            push!(worklist, (t2, -c))
            return true
        end
    end
    return false
end

function _try_contract_tensor_sun_fierz!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    contracted::Set{SymIndex},
)::Bool
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.kind === TensorKind.SUNGenerator || continue
        (ai.indices[1] in contracted && _sym_index_count(ai.indices[1], atoms) == 2) ||
            continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.kind === TensorKind.SUNGenerator || continue
            isequal(ai.indices[1], aj.indices[1]) || continue
            rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != i && k != j]
            r1, c1 = ai.indices[2], ai.indices[3]
            r2, c2 = aj.indices[2], aj.indices[3]
            inv_n = inv(space_dim(r1.space))
            half_c = (1 // 2) * c
            t1 = vcat(
                rem, TensorAtom[tensor_atom(Delta(r1, c2)), tensor_atom(Delta(c1, r2))]
            )
            t2 = vcat(
                rem, TensorAtom[tensor_atom(Delta(r1, c1)), tensor_atom(Delta(r2, c2))]
            )
            push!(worklist, (t1, half_c))
            push!(worklist, (t2, -(half_c * inv_n)))
            return true
        end
    end
    return false
end

function _try_contract_tensor_pauli_spin!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    contracted::Set{SymIndex},
    fresh_id::Base.RefValue{Int},
)::Bool
    # Tr(σ^μ) = 0 and Tr(T^A) = 0 (only when spin/color index does not appear in another tensor)
    for a in atoms
        if (a.kind === TensorKind.Pauli || a.kind === TensorKind.SUNGenerator) &&
            isequal(a.indices[2], a.indices[3]) &&
            (a.indices[2] in contracted) &&
            _sym_index_count(a.indices[2], atoms) == 2
            return true
        end
    end
    # Tr(T^A T^B) = (1/2) δ^{AB}
    for i in eachindex(atoms)
        ai = atoms[i]
        ai.kind === TensorKind.SUNGenerator || continue
        (ai.indices[3] in contracted && _sym_index_count(ai.indices[3], atoms) == 2) ||
            continue
        for j in eachindex(atoms)
            i == j && continue
            aj = atoms[j]
            aj.kind === TensorKind.SUNGenerator || continue
            if isequal(ai.indices[3], aj.indices[2]) &&
                isequal(aj.indices[3], ai.indices[2]) &&
                (ai.indices[2] in contracted) &&
                _sym_index_count(ai.indices[2], atoms) == 2
                rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != i && k != j]
                push!(
                    worklist,
                    (
                        vcat(
                            rem,
                            TensorAtom[tensor_atom(Delta(ai.indices[1], aj.indices[1]))],
                        ),
                        (1 // 2) * c,
                    ),
                )
                return true
            end
        end
    end
    # Pauli matrix chain / trace
    for i in eachindex(atoms)
        ai = atoms[i]
        ai.kind === TensorKind.Pauli || continue
        (ai.indices[3] in contracted && _sym_index_count(ai.indices[3], atoms) == 2) ||
            continue
        for j in eachindex(atoms)
            i == j && continue
            aj = atoms[j]
            aj.kind === TensorKind.Pauli || continue
            isequal(ai.indices[3], aj.indices[2]) || continue
            if isequal(aj.indices[3], ai.indices[2]) &&
                (ai.indices[2] in contracted) &&
                _sym_index_count(ai.indices[2], atoms) == 2
                rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != i && k != j]
                push!(
                    worklist,
                    (
                        vcat(
                            rem,
                            TensorAtom[tensor_atom(Delta(ai.indices[1], aj.indices[1]))],
                        ),
                        2 * c,
                    ),
                )
                return true
            end
            rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != i && k != j]
            # σ^μ_{αβ} σ^ν_{βγ} = δ^{μν} δ_{αγ} + i ϵ^{μνρ} σ^ρ_{αγ}
            d_branch = vcat(
                rem,
                TensorAtom[
                    tensor_atom(Delta(ai.indices[1], aj.indices[1])),
                    tensor_atom(Delta(ai.indices[2], aj.indices[3])),
                ],
            )
            push!(worklist, (d_branch, c))

            fresh_id[] += 1
            fresh_axis = SymIndex(Symbol(:_p, fresh_id[]), ai.indices[1].space, UInt16(0))
            push!(contracted, fresh_axis)
            e_atom = TensorAtom(
                TensorKind.Epsilon, :ϵ, SymIndex[ai.indices[1], aj.indices[1], fresh_axis]
            )
            p_atom = TensorAtom(
                TensorKind.Pauli, :σ, SymIndex[fresh_axis, ai.indices[2], aj.indices[3]]
            )
            push!(
                worklist,
                (vcat(rem, TensorAtom[e_atom, p_atom]), ComplexRationals(0, 1) * c),
            )
            return true
        end
    end
    return false
end

function _cyclic_eps_other_two(
    idxs::Vector{SymIndex}, target::SymIndex
)::Tuple{SymIndex,SymIndex}
    if isequal(idxs[3], target)
        return (idxs[1], idxs[2])
    elseif isequal(idxs[1], target)
        return (idxs[2], idxs[3])
    else
        return (idxs[3], idxs[1])
    end
end

function _try_contract_tensor_epsilon!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    contracted::Set{SymIndex},
)::Bool
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.kind === TensorKind.Epsilon || continue
        space_dim(ai.indices[1].space) == DimPoly(3) || continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.kind === TensorKind.Epsilon || continue
            isequal(ai.indices[1].space, aj.indices[1].space) || continue
            shared = nothing
            for cand in ai.indices
                if (cand in contracted) &&
                    _sym_index_count(cand, atoms) == 2 &&
                    any(x -> isequal(x, cand), aj.indices)
                    shared = cand
                    break
                end
            end
            shared === nothing && continue
            a1, a2 = _cyclic_eps_other_two(ai.indices, shared)
            b1, b2 = _cyclic_eps_other_two(aj.indices, shared)
            rem = TensorAtom[atoms[k] for k in eachindex(atoms) if k != i && k != j]
            t1 = vcat(
                rem, TensorAtom[tensor_atom(Delta(a1, b1)), tensor_atom(Delta(a2, b2))]
            )
            t2 = vcat(
                rem, TensorAtom[tensor_atom(Delta(a1, b2)), tensor_atom(Delta(a2, b1))]
            )
            push!(worklist, (t1, c))
            push!(worklist, (t2, -c))
            return true
        end
    end
    return false
end

"""
    contract_tensors(expr::TensorExpr[, contracted])

Contract internal indices in `expr` via exact `Delta`, `Pauli`, `SUNGenerator`, and
`Epsilon` identities. When `contracted` is omitted, repeated indices within each monomial
are summed automatically (Einstein convention).
"""
function contract_tensors(
    t::AbstractTensor,
    contracted_in::Union{Nothing,AbstractVector{SymIndex},Set{SymIndex}}=nothing,
)::TensorExpr
    return contract_tensors(TensorExpr(t), contracted_in)
end

function contract_tensors(
    expr::TensorExpr,
    contracted_in::Union{Nothing,AbstractVector{SymIndex},Set{SymIndex}}=nothing,
)::TensorExpr
    raw = Pair{Vector{TensorAtom},DimPoly}[]
    for (init_atoms, init_c) in expr.terms
        fresh_id = Ref(0)
        cset = if contracted_in === nothing
            _repeated_sym_indices(init_atoms)
        else
            Set{SymIndex}(contracted_in)
        end
        worklist = Tuple{Vector{TensorAtom},DimPoly}[(init_atoms, init_c)]
        while !isempty(worklist)
            atoms, c = pop!(worklist)
            iszero(c) && continue
            s, catoms = _canonicalize_tensor_list(atoms)
            iszero(s) && continue
            s != 1 && (c = -c)

            _try_contract_tensor_delta!(worklist, catoms, c, cset) && continue
            _try_contract_tensor_pauli_fierz!(worklist, catoms, c, cset) && continue
            _try_contract_tensor_sun_fierz!(worklist, catoms, c, cset) && continue
            _try_contract_tensor_pauli_spin!(worklist, catoms, c, cset, fresh_id) &&
                continue
            _try_contract_tensor_epsilon!(worklist, catoms, c, cset) && continue

            push!(raw, catoms => c)
        end
    end
    return TensorExpr(raw)
end

function _resolve_tensor_large_n_dim(
    e::TensorExpr, dim::Union{Nothing,Symbol,DimPoly}
)::Symbol
    if dim isa Symbol
        return dim
    elseif dim isa DimPoly
        return _bare_dim_variable(dim, "dim argument")
    end
    vars = Symbol[]
    for (_, p) in e.terms
        for v in dim_variables(p)
            v in vars || push!(vars, v)
        end
    end
    sort!(vars)
    isempty(vars) && return :N
    length(vars) == 1 || throw(
        ArgumentError(
            "multivariate TensorExpr with dimensions $vars requires an explicit `dim` keyword",
        ),
    )
    return only(vars)
end

function large_n_order(
    e::TensorExpr; dim::Union{Nothing,Symbol,DimPoly}=nothing
)::Rational{Int}
    isempty(e.terms) && return Rational{Int}(typemin(Int32))
    sym = _resolve_tensor_large_n_dim(e, dim)
    best = Rational{Int}(typemin(Int32))
    for (_, p) in e.terms
        o = large_n_order(p; dim=sym)
        o > best && (best = o)
    end
    return best
end

function filter_large_n(
    e::TensorExpr;
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::TensorExpr
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    isempty(e.terms) && return e
    sym = _resolve_tensor_large_n_dim(e, dim)
    lead = large_n_order(e; dim=sym)
    min_pow = lead - Rational{Int}(max_subleading)
    kept = Pair{Vector{TensorAtom},DimPoly}[]
    for (atoms, p) in e.terms
        tp = truncate_large_n(p, min_pow; dim=sym)
        iszero(tp) || push!(kept, atoms => tp)
    end
    return TensorExpr(kept)
end

function evaluate(e::TensorExpr, subs::Pair...)::TensorExpr
    raw = Pair{Vector{TensorAtom},DimPoly}[
        atoms => evaluate(p, subs...) for (atoms, p) in e.terms
    ]
    return TensorExpr(raw)
end

function Base.show(io::IO, e::TensorExpr)
    if isempty(e.terms)
        write(io, "0")
        return nothing
    end
    for (idx, (atoms, p)) in enumerate(e.terms)
        idx > 1 && write(io, " + ")
        if isempty(atoms)
            show(io, p)
        else
            if !isone(p)
                write(io, "(")
                show(io, p)
                write(io, ")*")
            end
            for (j, a) in enumerate(atoms)
                j > 1 && write(io, "*")
                show(io, a)
            end
        end
    end
    return nothing
end
