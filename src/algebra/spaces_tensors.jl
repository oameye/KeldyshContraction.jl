# Open index spaces, covariant/contravariant symbolic indices with UInt16 copy IDs,
# zero-enum-erasure concrete `TensorAtom`, built-in tensors (Delta, Metric, Epsilon, Pauli,
# SUNGenerator, MomVec, MomDot), and unified open 3-hook tensor contraction engine.

#########################
#  AbstractIndexSpace
#########################

# Index variance tag (SelfDual, Lower, Upper).
@enumx IndexVariance::UInt8 begin
    SelfDual = 0
    Lower = 1
    Upper = 2
end

# Metric signature / structure carried by an IndexSpace.
@enumx MetricKind::UInt8 begin
    None = 0
    Euclidean = 1
    MinkowskiMostlyMinus = 2
    MinkowskiMostlyPlus = 3
    Symplectic = 4
end

"""
    AbstractIndexSpace

Open abstract supertype for internal and spacetime symmetry index spaces. Subtypes should
implement `space_name(s)::Symbol` and `space_dim(s)::DimPoly`.
"""
abstract type AbstractIndexSpace end

"""
    IndexSpace(name, dim; dual_name=name, metric=MetricKind.Euclidean, casimir=0, dynkin=0, default_var=IndexVariance.SelfDual)

Concrete index space with exact symbolic dimension, metric kind, and default variance.

Stores exact `ExactScalars.ExactScalar` dimension, quadratic Casimir `C_R`, Dynkin index
`T_R`, dual representation name, and default [`IndexVariance`](@ref).
"""
struct IndexSpace <: AbstractIndexSpace
    name::Symbol
    dual_name::Symbol
    dim::DimPoly
    metric::MetricKind.T
    casimir::DimPoly
    dynkin::DimPoly
    default_var::IndexVariance.T
end

function IndexSpace(
    name::Symbol,
    dim;
    dual_name::Symbol=name,
    metric::MetricKind.T=MetricKind.Euclidean,
    casimir=zero(DimPoly),
    dynkin=zero(DimPoly),
    default_var::IndexVariance.T=IndexVariance.SelfDual,
)
    d = dim isa DimPoly ? dim : DimPoly(dim)
    c = casimir isa DimPoly ? casimir : DimPoly(casimir)
    t = dynkin isa DimPoly ? dynkin : DimPoly(dynkin)
    return IndexSpace(name, dual_name, d, metric, c, t, default_var)
end

"""
    space_name(s::AbstractIndexSpace) -> Symbol

Return the canonical symbolic name identifying index space `s`.
"""
space_name(s::IndexSpace)::Symbol = s.name
"""
    space_dim(s::AbstractIndexSpace) -> DimPoly

Return the symbolic or integer dimension of index space `s`.
"""
space_dim(s::IndexSpace)::DimPoly = s.dim
"""
    metric_kind(s::AbstractIndexSpace) -> MetricKind.T

Return the metric signature carried by index space `s` (defaults to `MetricKind.Euclidean`).
"""
metric_kind(s::IndexSpace)::MetricKind.T = s.metric
metric_kind(::AbstractIndexSpace)::MetricKind.T = MetricKind.Euclidean
"""
    index_variance(s::AbstractIndexSpace) -> IndexVariance.T

Return the default index variance carried by index space `s` (defaults to `IndexVariance.SelfDual`).
"""
index_variance(s::IndexSpace)::IndexVariance.T = s.default_var
index_variance(::AbstractIndexSpace)::IndexVariance.T = IndexVariance.SelfDual
as_index_space(s::IndexSpace)::IndexSpace = s
function as_index_space(s::AbstractIndexSpace)::IndexSpace
    return IndexSpace(
        space_name(s), space_dim(s); metric=metric_kind(s), default_var=index_variance(s)
    )
end
function as_index_space(d::DimPoly)::IndexSpace
    vars = dim_variables(d)
    name = length(vars) == 1 ? only(vars) : Symbol(string(d))
    return IndexSpace(name, d)
end
as_index_space(n::Integer)::IndexSpace = IndexSpace(Symbol(:d, Int(n)), DimPoly(n))

"""
    Orthogonal(N)

Construct the `O(N)` / `SO(N)` self-dual orthogonal fundamental index space of dimension `N`.
"""
function Orthogonal(N)
    d = N isa DimPoly ? N : DimPoly(N)
    return IndexSpace(
        :ON,
        d;
        dual_name=:ON,
        metric=MetricKind.Euclidean,
        casimir=d - 1,
        dynkin=DimPoly(2),
        default_var=IndexVariance.SelfDual,
    )
end

"""
    FundamentalSpace(N)

Construct the `SU(N)` fundamental index space of dimension `N` (`C_F = (N^2 - 1)/(2N)`, `T_F = 1/2`).
"""
function FundamentalSpace(N)
    d = N isa DimPoly ? N : DimPoly(N)
    cf = (d^2 - 1) / (2 * d)
    return IndexSpace(
        :SUN_fund,
        d;
        dual_name=:SUN_antifund,
        metric=MetricKind.None,
        casimir=cf,
        dynkin=DimPoly(1 // 2),
        default_var=IndexVariance.Lower,
    )
end

"""Alias for [`FundamentalSpace`](@ref) representing the fundamental `U(N)` / `SU(N)` space."""
Unitary(N) = FundamentalSpace(N)

"""
    AdjointSpace(N)

Construct the `SU(N)` adjoint index space of dimension `N^2 - 1` (`C_A = N`, `T_A = N`).
"""
function AdjointSpace(N)
    d = N isa DimPoly ? N : DimPoly(N)
    return IndexSpace(
        :SUN_adj,
        d^2 - 1;
        dual_name=:SUN_adj,
        metric=MetricKind.Euclidean,
        casimir=d,
        dynkin=d,
        default_var=IndexVariance.SelfDual,
    )
end

"""
    LorentzSpace(d=4; metric=MetricKind.MinkowskiMostlyMinus)

Construct a Lorentz vector index space of dimension `d` with the specified metric signature.
"""
function LorentzSpace(d=4; metric::MetricKind.T=MetricKind.MinkowskiMostlyMinus)
    dp = d isa DimPoly ? d : DimPoly(d)
    return IndexSpace(
        :lorentz,
        dp;
        dual_name=:lorentz,
        metric=metric,
        casimir=zero(DimPoly),
        dynkin=zero(DimPoly),
        default_var=IndexVariance.Lower,
    )
end

"""
    SpinorSpace(ds=4)

Construct a Dirac spinor index space of dimension `ds`.
"""
function SpinorSpace(ds=4)
    dp = ds isa DimPoly ? ds : DimPoly(ds)
    return IndexSpace(
        :spinor,
        dp;
        dual_name=:spinor_bar,
        metric=MetricKind.None,
        casimir=zero(DimPoly),
        dynkin=zero(DimPoly),
        default_var=IndexVariance.Lower,
    )
end

"""Standard 2-dimensional spin-1/2 fundamental space (`dim = 2`)."""
SpinSpace() = IndexSpace(:spin, DimPoly(2))

"""Standard 3-dimensional Pauli / SO(3) adjoint space (`dim = 3`)."""
PauliSpace() = IndexSpace(:pauli, DimPoly(3))

function Base.isequal(a::IndexSpace, b::IndexSpace)::Bool
    return a.name === b.name &&
           a.dual_name === b.dual_name &&
           isequal(a.dim, b.dim) &&
           a.metric === b.metric &&
           isequal(a.casimir, b.casimir) &&
           isequal(a.dynkin, b.dynkin) &&
           a.default_var === b.default_var
end
Base.:(==)(a::IndexSpace, b::IndexSpace) = isequal(a, b)
function Base.hash(s::IndexSpace, h::UInt)
    return hash(
        IndexSpace,
        hash(
            s.default_var,
            hash(
                s.dynkin,
                hash(
                    s.casimir,
                    hash(s.metric, hash(s.dim, hash(s.dual_name, hash(s.name, h)))),
                ),
            ),
        ),
    )
end
function Base.isless(a::IndexSpace, b::IndexSpace)::Bool
    a.name === b.name || return isless(a.name, b.name)
    isequal(a.dim, b.dim) || return isless(a.dim, b.dim)
    a.dual_name === b.dual_name || return isless(a.dual_name, b.dual_name)
    a.metric === b.metric || return Int(a.metric) < Int(b.metric)
    a.default_var === b.default_var || return Int(a.default_var) < Int(b.default_var)
    isequal(a.casimir, b.casimir) || return isless(a.casimir, b.casimir)
    return isless(a.dynkin, b.dynkin)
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
    SymIndex(name::Symbol, space::IndexSpace, variance::IndexVariance.T=space.default_var, copy_id::UInt16=UInt16(0))

Symbolic internal or Lorentz index living in `space`.

Dummy indices receive vertex-copy IDs `copy_id = UInt16(v)` during contraction without
string allocations; external legs use `copy_id = typemax(UInt16)`.
"""
struct SymIndex
    name::Symbol
    space::IndexSpace
    variance::IndexVariance.T
    copy_id::UInt16
end

function SymIndex(name::Symbol, space::AbstractIndexSpace, copy_id::Integer=0)
    sp = as_index_space(space)
    return SymIndex(name, sp, sp.default_var, UInt16(copy_id))
end

function SymIndex(
    name::Symbol, space::AbstractIndexSpace, variance::IndexVariance.T, copy_id::Integer=0
)
    return SymIndex(name, as_index_space(space), variance, UInt16(copy_id))
end

"""Return the contravariant (upper) version of `idx`."""
function up(idx::SymIndex)::SymIndex
    idx.space.default_var === IndexVariance.SelfDual && return idx
    return SymIndex(idx.name, idx.space, IndexVariance.Upper, idx.copy_id)
end

"""Return the covariant (lower) version of `idx`."""
function down(idx::SymIndex)::SymIndex
    idx.space.default_var === IndexVariance.SelfDual && return idx
    return SymIndex(idx.name, idx.space, IndexVariance.Lower, idx.copy_id)
end

"""Return the dual-variance version of `idx` (`Lower <-> Upper`; identity for `SelfDual`)."""
function dual(idx::SymIndex)::SymIndex
    if idx.variance === IndexVariance.Lower
        return SymIndex(idx.name, idx.space, IndexVariance.Upper, idx.copy_id)
    elseif idx.variance === IndexVariance.Upper
        return SymIndex(idx.name, idx.space, IndexVariance.Lower, idx.copy_id)
    end
    return idx
end

"""
    same_index_label(a::SymIndex, b::SymIndex) -> Bool

Return `true` when `a` and `b` denote the same logical symbolic index (same name, space,
and copy ID), ignoring covariant/contravariant variance.
"""
@inline function same_index_label(a::SymIndex, b::SymIndex)::Bool
    return a.name === b.name && a.copy_id == b.copy_id && isequal(a.space, b.space)
end

"""Return whether two symbolic indices are compatible for contraction."""
@inline function can_contract(a::SymIndex, b::SymIndex)::Bool
    isequal(a.space, b.space) || return false
    if a.variance === IndexVariance.SelfDual && b.variance === IndexVariance.SelfDual
        return true
    end
    if a.space.metric === MetricKind.MinkowskiMostlyMinus ||
        a.space.metric === MetricKind.MinkowskiMostlyPlus ||
        a.space.metric === MetricKind.Symplectic
        return a.variance !== b.variance
    end
    return true
end

function Base.isequal(a::SymIndex, b::SymIndex)::Bool
    return a.name === b.name &&
           a.copy_id == b.copy_id &&
           a.variance === b.variance &&
           isequal(a.space, b.space)
end
Base.:(==)(a::SymIndex, b::SymIndex) = isequal(a, b)
function Base.hash(idx::SymIndex, h::UInt)
    return hash(
        SymIndex, hash(idx.copy_id, hash(idx.variance, hash(idx.space, hash(idx.name, h))))
    )
end
function Base.isless(a::SymIndex, b::SymIndex)::Bool
    isequal(a.space, b.space) || return isless(a.space, b.space)
    a.copy_id == b.copy_id || return a.copy_id < b.copy_id
    a.name === b.name || return isless(a.name, b.name)
    return Int(a.variance) < Int(b.variance)
end

function Base.show(io::IO, idx::SymIndex)
    idx.variance === IndexVariance.Upper && write(io, "^")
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

Declare symbolic internal or Lorentz indices belonging to `space` (an
[`AbstractIndexSpace`](@ref) or symbolic dimension).

Multiple groups can be declared in one call or inside a `begin ... end` block, e.g.
`@indices (a, b) in N σ in FundamentalSpace(2)`.
"""
macro indices(args...)
    isempty(args) && throw(ArgumentError("@indices expects at least one index declaration"))
    raw = if length(args) == 1 && args[1] isa Expr && args[1].head === :block
        filter(x -> !(x isa LineNumberNode), args[1].args)
    else
        collect(Any, args)
    end
    isempty(raw) && throw(ArgumentError("@indices expects at least one index declaration"))
    defs = Expr[]
    all_syms = Symbol[]
    pending = Symbol[]

    function _resolve_index_space_expr(ex)
        if ex isa Expr && ex.head === :call && length(ex.args) == 2
            fn = ex.args[1]
            arg1 = ex.args[2]
            if fn === :O
                return :(Orthogonal($(esc(arg1))))
            elseif fn === :SU
                return :(FundamentalSpace($(esc(arg1))))
            elseif fn === :Adjoint
                return :(AdjointSpace($(esc(arg1))))
            elseif fn === :Lorentz
                return :(LorentzSpace($(esc(arg1))))
            elseif fn === :Spinor
                return :(SpinorSpace($(esc(arg1))))
            end
        end
        return esc(ex)
    end

    function _emit_group!(syms::Vector{Symbol}, space_expr)
        space_var = gensym(:space)
        inits = Expr[:(
            $space_var = as_index_space($(_resolve_index_space_expr(space_expr)))
        )]
        vals = Expr[
            :(SymIndex($(QuoteNode(s)), $space_var, $space_var.default_var, UInt16(0))) for
            s in syms
        ]
        lhs = length(syms) == 1 ? esc(syms[1]) : Expr(:tuple, map(esc, syms)...)
        rhs = length(syms) == 1 ? vals[1] : Expr(:tuple, vals...)
        push!(defs, :($lhs = let $(inits...)
            $rhs
        end))
        append!(all_syms, syms)
        return nothing
    end

    for arg in raw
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
#    AbstractTensor & Open TensorAtom
#########################

@enumx TensorSpecies::UInt8 begin
    Delta = 1
    Metric = 2
    Epsilon = 3
    Pauli = 4
    SUNGenerator = 5
    DiracGamma = 6
    MomVec = 7
    MomDot = 8
    EdgeProp = 9
    DiagEdge = 10
    Custom = 11
end

"""
    AbstractTensor

Open abstract supertype for symbolic internal-symmetry and spacetime tensors.

Subtypes must implement:
- [`tensor_indices`](@ref)`(t)::Vector{SymIndex}`

Optional overrides:
- [`tensor_name`](@ref)`(t)::Symbol` (defaults to `nameof(typeof(t))`)
- [`to_tensor_atom`](@ref)`(t)::TensorAtom`

Custom contraction identities are registered via the 3-hook protocol
[`contract_custom_atom`](@ref), [`contract_custom_pair`](@ref), and
[`contract_custom_cluster`](@ref).
"""
abstract type AbstractTensor end

"""
    tensor_indices(t::AbstractTensor) -> Vector{SymIndex}

Return the ordered vector of symbolic indices carried by tensor `t`.
"""
function tensor_indices end

tensor_species(t::AbstractTensor)::Symbol = nameof(typeof(t))
"""
    tensor_name(t::AbstractTensor) -> Symbol

Return the display symbol for tensor `t` (defaults to `nameof(typeof(t))`).
"""
tensor_name(t::AbstractTensor)::Symbol = nameof(typeof(t))

const ZERO_MOMENTUM = LinearMomentum(MomentumCoefficient[])
const EMPTY_SYM_INDICES = SymIndex[]

const TENSOR_SYM_NONE = UInt8(0)
const TENSOR_SYM_SYMMETRIC = UInt8(1)
const TENSOR_SYM_ANTISYMMETRIC = UInt8(2)

function _hash_tensor_atom_fields(
    species::TensorSpecies.T,
    custom_species::Symbol,
    name::Symbol,
    indices::Vector{SymIndex},
    edge_id::UInt16,
    mom1::LinearMomentum,
    mom2::LinearMomentum,
    symmetry::UInt8,
)::UInt
    h = hash(TensorAtom)
    h = hash(species, h)
    h = hash(custom_species, h)
    h = hash(name, h)
    h = hash(indices, h)
    h = hash(edge_id, h)
    h = hash(mom1, h)
    h = hash(mom2, h)
    return hash(symmetry, h)
end

"""
    TensorAtom

Concrete storage node for any built-in or custom tensor inside [`TensorExpr`](@ref),
[`QExpr`](@ref), and [`DiagramExpr`](@ref).

Uses a 1-byte [`TensorSpecies.T`](@ref) enum for built-in tensor kinds (`Delta`, `Metric`,
`Epsilon`, `Pauli`, `SUNGenerator`, `DiracGamma`, `MomVec`, `MomDot`, `EdgeProp`,
`DiagEdge`) and `TensorSpecies.Custom` with `custom_species::Symbol` for external
[`AbstractTensorRule`](@ref) tensors hooking into [`contract_tensors`](@ref).
"""
struct TensorAtom
    species::TensorSpecies.T
    custom_species::Symbol
    name::Symbol
    indices::Vector{SymIndex}
    edge_id::UInt16
    mom1::LinearMomentum
    mom2::LinearMomentum
    symmetry::UInt8
    cached_hash::UInt
end

function TensorAtom(
    species::TensorSpecies.T,
    name::Symbol,
    indices::Vector{SymIndex};
    custom_species::Symbol=:_,
    edge_id::UInt16=UInt16(0),
    mom1::LinearMomentum=ZERO_MOMENTUM,
    mom2::LinearMomentum=ZERO_MOMENTUM,
    symmetry::UInt8=TENSOR_SYM_NONE,
)
    h = _hash_tensor_atom_fields(
        species, custom_species, name, indices, edge_id, mom1, mom2, symmetry
    )
    return TensorAtom(
        species, custom_species, name, indices, edge_id, mom1, mom2, symmetry, h
    )
end

function TensorAtom(
    custom_species::Symbol,
    name::Symbol,
    indices::Vector{SymIndex};
    edge_id::UInt16=UInt16(0),
    mom1::LinearMomentum=ZERO_MOMENTUM,
    mom2::LinearMomentum=ZERO_MOMENTUM,
    symmetry::UInt8=TENSOR_SYM_NONE,
)
    return TensorAtom(
        TensorSpecies.Custom, name, indices; custom_species, edge_id, mom1, mom2, symmetry
    )
end

function Base.isequal(a::TensorAtom, b::TensorAtom)::Bool
    a.cached_hash == b.cached_hash || return false
    return a.species === b.species &&
           a.custom_species === b.custom_species &&
           a.name === b.name &&
           a.edge_id == b.edge_id &&
           a.symmetry == b.symmetry &&
           isequal(a.indices, b.indices) &&
           isequal(a.mom1, b.mom1) &&
           isequal(a.mom2, b.mom2)
end
Base.:(==)(a::TensorAtom, b::TensorAtom) = isequal(a, b)
Base.hash(t::TensorAtom, h::UInt) = hash(t.cached_hash, h)

function _lm_isless(a::LinearMomentum, b::LinearMomentum)::Bool
    na, nb = length(a.coefficients), length(b.coefficients)
    n = min(na, nb)
    @inbounds for i in 1:n
        a.coefficients[i] == b.coefficients[i] ||
            return a.coefficients[i] < b.coefficients[i]
    end
    return na < nb
end

function Base.isless(a::TensorAtom, b::TensorAtom)::Bool
    a.species === b.species || return isless(a.species, b.species)
    a.custom_species === b.custom_species ||
        return isless(a.custom_species, b.custom_species)
    a.name === b.name || return isless(a.name, b.name)
    a.edge_id == b.edge_id || return a.edge_id < b.edge_id
    a.symmetry == b.symmetry || return a.symmetry < b.symmetry
    na, nb = length(a.indices), length(b.indices)
    n = min(na, nb)
    @inbounds for i in 1:n
        isequal(a.indices[i], b.indices[i]) || return isless(a.indices[i], b.indices[i])
    end
    na == nb || return na < nb
    isequal(a.mom1, b.mom1) || return _lm_isless(a.mom1, b.mom1)
    return _lm_isless(a.mom2, b.mom2)
end

function Base.show(io::IO, t::TensorAtom)
    if t.species === TensorSpecies.MomVec
        write(io, "MomVec(")
        show(io, t.mom1)
        write(io, ", ")
        show(io, t.indices[1])
        write(io, ")")
        return nothing
    elseif t.species === TensorSpecies.MomDot
        write(io, "(")
        show(io, t.mom1)
        write(io, "·")
        show(io, t.mom2)
        write(io, ")")
        return nothing
    end
    write(io, string(t.name), "(")
    for (i, idx) in enumerate(t.indices)
        i > 1 && write(io, ",")
        show(io, idx)
    end
    write(io, ")")
    return nothing
end

#########################
#  Built-in AbstractTensors
#########################

"""
    Delta(a::SymIndex, b::SymIndex)

Symmetric Kronecker delta `δ(a, b)` on a single [`IndexSpace`](@ref).
"""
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

tensor_species(::Delta) = TensorSpecies.Delta
tensor_name(::Delta) = :δ
tensor_indices(d::Delta) = SymIndex[d.first, d.second]
relabel_indices(d::Delta, f) = Delta(f(d.first), f(d.second))
function to_tensor_atom(d::Delta)::TensorAtom
    return TensorAtom(
        TensorSpecies.Delta, :δ, SymIndex[d.first, d.second]; symmetry=TENSOR_SYM_SYMMETRIC
    )
end
Base.isequal(a::Delta, b::Delta) = isequal(a.first, b.first) && isequal(a.second, b.second)
Base.:(==)(a::Delta, b::Delta) = isequal(a, b)
Base.hash(d::Delta, h::UInt) = hash(Delta, hash(d.second, hash(d.first, h)))
Base.show(io::IO, d::Delta) = show(io, to_tensor_atom(d))

"""
    Metric(a::SymIndex, b::SymIndex)

Symmetric metric tensor `η(μ, ν)` on a metric [`IndexSpace`](@ref) that raises and lowers indices.
"""
struct Metric <: AbstractTensor
    first::SymIndex
    second::SymIndex

    function Metric(a::SymIndex, b::SymIndex)
        isequal(a.space, b.space) || throw(
            ArgumentError(
                "Metric indices must share an IndexSpace, got $(a.space) and $(b.space)"
            ),
        )
        a.space.metric !== MetricKind.None || throw(
            ArgumentError("IndexSpace $(a.space.name) has no metric (MetricKind.None)")
        )
        return isless(b, a) ? new(b, a) : new(a, b)
    end
end

tensor_species(::Metric) = TensorSpecies.Metric
tensor_name(::Metric) = :η
tensor_indices(m::Metric) = SymIndex[m.first, m.second]
relabel_indices(m::Metric, f) = Metric(f(m.first), f(m.second))
function to_tensor_atom(m::Metric)::TensorAtom
    return TensorAtom(
        TensorSpecies.Metric, :η, SymIndex[m.first, m.second]; symmetry=TENSOR_SYM_SYMMETRIC
    )
end
function Base.isequal(a::Metric, b::Metric)
    return isequal(a.first, b.first) && isequal(a.second, b.second)
end
Base.:(==)(a::Metric, b::Metric) = isequal(a, b)
Base.hash(m::Metric, h::UInt) = hash(Metric, hash(m.second, hash(m.first, h)))
Base.show(io::IO, m::Metric) = show(io, to_tensor_atom(m))

"""
    Epsilon(a::SymIndex, b::SymIndex, c::SymIndex)

Three-index totally antisymmetric Levi-Civita tensor `ϵ(a, b, c)`.
"""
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

tensor_species(::Epsilon) = TensorSpecies.Epsilon
tensor_name(::Epsilon) = :ϵ
tensor_indices(e::Epsilon) = SymIndex[e.first, e.second, e.third]
relabel_indices(e::Epsilon, f) = Epsilon(f(e.first), f(e.second), f(e.third))
function to_tensor_atom(e::Epsilon)::TensorAtom
    return TensorAtom(
        TensorSpecies.Epsilon,
        :ϵ,
        SymIndex[e.first, e.second, e.third];
        symmetry=TENSOR_SYM_ANTISYMMETRIC,
    )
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
Base.show(io::IO, e::Epsilon) = show(io, to_tensor_atom(e))

"""
    Pauli(axis::SymIndex, row::SymIndex, col::SymIndex)

Spin-1/2 Pauli matrix `σ(μ, α, β)` mapping a 3-dimensional axis index to two 2-dimensional spin indices.
"""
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

tensor_species(::Pauli) = TensorSpecies.Pauli
tensor_name(::Pauli) = :σ
tensor_indices(p::Pauli) = SymIndex[p.axis, p.row, p.col]
relabel_indices(p::Pauli, f) = Pauli(f(p.axis), f(p.row), f(p.col))
function to_tensor_atom(p::Pauli)::TensorAtom
    return TensorAtom(TensorSpecies.Pauli, :σ, SymIndex[p.axis, p.row, p.col])
end
function Base.isequal(a::Pauli, b::Pauli)
    return isequal(a.axis, b.axis) && isequal(a.row, b.row) && isequal(a.col, b.col)
end
Base.:(==)(a::Pauli, b::Pauli) = isequal(a, b)
Base.hash(p::Pauli, h::UInt) = hash(Pauli, hash(p.col, hash(p.row, hash(p.axis, h))))
Base.show(io::IO, p::Pauli) = show(io, to_tensor_atom(p))

"""
    DiracGamma(lorentz::SymIndex, row::SymIndex, col::SymIndex)

Relativistic Dirac gamma matrix `γ(μ, α, β)` mapping a `d`-dimensional Lorentz vector index
`μ` to two `d_s`-dimensional spinor indices `(α, β)` satisfying `{γ^μ, γ^ν} = 2 η^{μν} I`.
"""
struct DiracGamma <: AbstractTensor
    lorentz::SymIndex
    row::SymIndex
    col::SymIndex

    function DiracGamma(lorentz::SymIndex, row::SymIndex, col::SymIndex)
        isequal(row.space, col.space) ||
            throw(ArgumentError("DiracGamma spinor indices must share an IndexSpace"))
        return new(lorentz, row, col)
    end
end

tensor_species(::DiracGamma) = TensorSpecies.DiracGamma
tensor_name(::DiracGamma) = :γ
tensor_indices(g::DiracGamma) = SymIndex[g.lorentz, g.row, g.col]
relabel_indices(g::DiracGamma, f) = DiracGamma(f(g.lorentz), f(g.row), f(g.col))
function to_tensor_atom(g::DiracGamma)::TensorAtom
    return TensorAtom(TensorSpecies.DiracGamma, :γ, SymIndex[g.lorentz, g.row, g.col])
end
function Base.isequal(a::DiracGamma, b::DiracGamma)
    return isequal(a.lorentz, b.lorentz) && isequal(a.row, b.row) && isequal(a.col, b.col)
end
Base.:(==)(a::DiracGamma, b::DiracGamma) = isequal(a, b)
function Base.hash(g::DiracGamma, h::UInt)
    return hash(DiracGamma, hash(g.col, hash(g.row, hash(g.lorentz, h))))
end
Base.show(io::IO, g::DiracGamma) = show(io, to_tensor_atom(g))

"""
    SUNGenerator(gen::SymIndex, row::SymIndex, col::SymIndex)

Fundamental `SU(N)` generator `T(A, i, j)` normalized by `Tr(T^A T^B) = (1/2) δ^{AB}`.
"""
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

tensor_species(::SUNGenerator) = TensorSpecies.SUNGenerator
tensor_name(::SUNGenerator) = :T
tensor_indices(t::SUNGenerator) = SymIndex[t.gen, t.row, t.col]
relabel_indices(t::SUNGenerator, f) = SUNGenerator(f(t.gen), f(t.row), f(t.col))
function to_tensor_atom(t::SUNGenerator)::TensorAtom
    return TensorAtom(TensorSpecies.SUNGenerator, :T, SymIndex[t.gen, t.row, t.col])
end
function Base.isequal(a::SUNGenerator, b::SUNGenerator)
    return isequal(a.gen, b.gen) && isequal(a.row, b.row) && isequal(a.col, b.col)
end
Base.:(==)(a::SUNGenerator, b::SUNGenerator) = isequal(a, b)
function Base.hash(t::SUNGenerator, h::UInt)
    return hash(SUNGenerator, hash(t.col, hash(t.row, hash(t.gen, h))))
end
Base.show(io::IO, t::SUNGenerator) = show(io, to_tensor_atom(t))

"""Momentum four-/spatial-vector component `p[μ]` carrying a `LinearMomentum` and `SymIndex`."""
struct MomVec <: AbstractTensor
    mom::LinearMomentum
    index::SymIndex
end

Base.getindex(p::LinearMomentum, μ::SymIndex) = MomVec(p, μ)

tensor_species(::MomVec) = TensorSpecies.MomVec
tensor_name(::MomVec) = :p
tensor_indices(m::MomVec) = SymIndex[m.index]
relabel_indices(m::MomVec, f) = MomVec(m.mom, f(m.index))
function to_tensor_atom(m::MomVec)::TensorAtom
    return TensorAtom(TensorSpecies.MomVec, :p, SymIndex[m.index]; mom1=m.mom)
end
Base.isequal(a::MomVec, b::MomVec) = isequal(a.mom, b.mom) && isequal(a.index, b.index)
Base.:(==)(a::MomVec, b::MomVec) = isequal(a, b)
Base.hash(m::MomVec, h::UInt) = hash(MomVec, hash(m.index, hash(m.mom, h)))
Base.show(io::IO, m::MomVec) = show(io, to_tensor_atom(m))

"""
    momentum(name::Symbol)

Construct a symbolic momentum handle supporting Lorentz/spatial indexing `momentum(:q)[down(μ)]`
for Ward-Takahashi reductions (`ward_reduce(momentum(:q)[down(μ)] * Π, :q)`) and tensor weights.
"""
struct MomentumSymbol
    name::Symbol
end
"""
    momentum(sym::Symbol) -> MomentumSymbol
    momentum(x)

Construct an indexed symbolic momentum handle `momentum(:q)[down(μ)]` for Lorentz tensor
contractions and [`ward_reduce`](@ref), or extract the momentum attached to a kinetic atom
or line.
"""
momentum(sym::Symbol) = MomentumSymbol(sym)
function Base.getindex(m::MomentumSymbol, μ::SymIndex)::TensorAtom
    return TensorAtom(TensorSpecies.MomVec, m.name, SymIndex[μ])
end
Base.show(io::IO, m::MomentumSymbol) = print(io, "momentum(:", m.name, ")")

"""Lorentz/Euclidean scalar dot product `p · q` of two `LinearMomentum` vectors."""
struct MomDot <: AbstractTensor
    mom1::LinearMomentum
    mom2::LinearMomentum

    function MomDot(p::LinearMomentum, q::LinearMomentum)
        return _lm_isless(q, p) ? new(q, p) : new(p, q)
    end
end

tensor_species(::MomDot) = TensorSpecies.MomDot
tensor_name(::MomDot) = :dot
tensor_indices(::MomDot) = SymIndex[]
relabel_indices(m::MomDot, _f) = m
function to_tensor_atom(m::MomDot)::TensorAtom
    return TensorAtom(
        TensorSpecies.MomDot,
        :dot,
        EMPTY_SYM_INDICES;
        mom1=m.mom1,
        mom2=m.mom2,
        symmetry=TENSOR_SYM_SYMMETRIC,
    )
end
Base.isequal(a::MomDot, b::MomDot) = isequal(a.mom1, b.mom1) && isequal(a.mom2, b.mom2)
Base.:(==)(a::MomDot, b::MomDot) = isequal(a, b)
Base.hash(m::MomDot, h::UInt) = hash(MomDot, hash(m.mom2, hash(m.mom1, h)))
Base.show(io::IO, m::MomDot) = show(io, to_tensor_atom(m))

"""
    to_tensor_atom(t::AbstractTensor) -> TensorAtom

Lower an [`AbstractTensor`](@ref) into the canonical concrete [`TensorAtom`](@ref) IR
representation.
"""
function to_tensor_atom(t::AbstractTensor)::TensorAtom
    return TensorAtom(tensor_species(t), tensor_name(t), tensor_indices(t))
end
to_tensor_atom(t::TensorAtom)::TensorAtom = t

# TermInterface v2 on TensorAtom
TermInterface.iscall(::TensorAtom) = true
function TermInterface.operation(t::TensorAtom)
    return t.species === TensorSpecies.Custom ? t.custom_species : t.species
end
TermInterface.arguments(t::TensorAtom) = t.indices
function TermInterface.maketerm(
    ::Type{TensorAtom}, f::TensorSpecies.T, args, metadata=nothing
)
    idxs = SymIndex[a for a in args]
    name = if f === TensorSpecies.Delta
        :δ
    elseif f === TensorSpecies.Metric
        :η
    elseif f === TensorSpecies.Epsilon
        :ϵ
    elseif f === TensorSpecies.Pauli
        :σ
    elseif f === TensorSpecies.SUNGenerator
        :T
    elseif f === TensorSpecies.DiracGamma
        :γ
    else
        Symbol(f)
    end
    sym = if (f === TensorSpecies.Delta || f === TensorSpecies.Metric)
        TENSOR_SYM_SYMMETRIC
    elseif f === TensorSpecies.Epsilon
        TENSOR_SYM_ANTISYMMETRIC
    else
        TENSOR_SYM_NONE
    end
    return TensorAtom(f, name, idxs; symmetry=sym)
end
function TermInterface.maketerm(::Type{TensorAtom}, f::Symbol, args, metadata=nothing)
    idxs = SymIndex[a for a in args]
    return TensorAtom(f, f, idxs)
end

#########################
#      TensorExpr
#########################

function _canonicalize_tensor_atom(t::TensorAtom)::Tuple{Int8,TensorAtom}
    if t.species === TensorSpecies.Delta || t.species === TensorSpecies.Metric
        a, b = t.indices[1], t.indices[2]
        return if isless(b, a)
            (
                Int8(1),
                TensorAtom(
                    t.species,
                    t.name,
                    SymIndex[b, a];
                    custom_species=t.custom_species,
                    edge_id=t.edge_id,
                    mom1=t.mom1,
                    mom2=t.mom2,
                    symmetry=t.symmetry,
                ),
            )
        else
            (Int8(1), t)
        end
    elseif t.species === TensorSpecies.MomDot
        if _lm_isless(t.mom2, t.mom1)
            return (
                Int8(1),
                TensorAtom(
                    TensorSpecies.MomDot,
                    t.name,
                    t.indices;
                    custom_species=t.custom_species,
                    edge_id=t.edge_id,
                    mom1=t.mom2,
                    mom2=t.mom1,
                    symmetry=t.symmetry,
                ),
            )
        end
        return (Int8(1), t)
    elseif t.species === TensorSpecies.Epsilon || t.symmetry == TENSOR_SYM_ANTISYMMETRIC
        length(t.indices) == 3 || return (Int8(1), t)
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
        return (
            s,
            TensorAtom(
                t.species,
                t.name,
                SymIndex[x, y, z];
                custom_species=t.custom_species,
                edge_id=t.edge_id,
                mom1=t.mom1,
                mom2=t.mom2,
                symmetry=t.symmetry,
            ),
        )
    elseif t.symmetry == TENSOR_SYM_SYMMETRIC && length(t.indices) >= 2
        idxs = stable_sort(t.indices)
        return (
            Int8(1),
            TensorAtom(
                t.species,
                t.name,
                idxs;
                custom_species=t.custom_species,
                edge_id=t.edge_id,
                mom1=t.mom1,
                mom2=t.mom2,
                symmetry=t.symmetry,
            ),
        )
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
    stable_sort!(out)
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
    stable_sort_by!(canon, first, _tensor_list_isless)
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

"""
    TensorExpr

Exact linear combination of products of [`TensorAtom`](@ref)s with `ExactScalars.ExactScalar`
coefficients.
"""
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
    return TensorExpr(to_tensor_atom(t), coeff)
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
Base.:+(a::TensorExpr, b::AbstractTensor) = a + TensorExpr(b)
Base.:+(a::AbstractTensor, b::TensorExpr) = TensorExpr(a) + b
Base.:-(a::AbstractTensor, b::AbstractTensor) = TensorExpr(a) - TensorExpr(b)
Base.:-(a::TensorExpr, b::AbstractTensor) = a - TensorExpr(b)
Base.:-(a::AbstractTensor, b::TensorExpr) = TensorExpr(a) - b
Base.:-(a::AbstractTensor) = -TensorExpr(a)
function Base.:*(c::Union{Number,DimPoly}, t::AbstractTensor)
    return TensorExpr(t, c isa DimPoly ? c : DimPoly(c))
end
Base.:*(t::AbstractTensor, c::Union{Number,DimPoly}) = c * t

#########################
#  Open 3-Hook Contraction Engine
#########################

"""
    ContractionContext(contracted::Set{SymIndex})

Local, thread-safe contraction state passed to [`apply_tensor_rule!`](@ref) with zero global state.
"""
mutable struct ContractionContext
    fresh_id::Int
    contracted::Set{SymIndex}
end

ContractionContext(contracted::Set{SymIndex}) = ContractionContext(0, contracted)

"""
    fresh_index!(ctx::ContractionContext, space::AbstractIndexSpace) -> SymIndex

Allocate a fresh dummy [`SymIndex`](@ref) in `space` and register it as contracted in `ctx`.
"""
function fresh_index!(ctx::ContractionContext, space::IndexSpace)::SymIndex
    ctx.fresh_id += 1
    idx = SymIndex(Symbol(:_i, ctx.fresh_id), space, space.default_var, UInt16(0))
    push!(ctx.contracted, idx)
    return idx
end
function fresh_index!(ctx::ContractionContext, space::AbstractIndexSpace)::SymIndex
    return fresh_index!(ctx, as_index_space(space))
end

"""
    AbstractTensorRule

Open abstract supertype for compile-time-unrolled tensor contraction rules passed to
[`contract_tensors`](@ref). Custom subtypes implement [`apply_tensor_rule!`](@ref).
"""
abstract type AbstractTensorRule end

struct DeltaRule <: AbstractTensorRule end
struct MetricRule <: AbstractTensorRule end
struct MomContractRule <: AbstractTensorRule end
struct PauliFierzRule <: AbstractTensorRule end
struct SUNFierzRule <: AbstractTensorRule end
struct PauliSpinRule <: AbstractTensorRule end
"""
    DiracTraceRule()

Built-in [`AbstractTensorRule`](@ref) evaluating closed Dirac gamma-matrix spinor traces
and Clifford-algebra contractions (`γ^μ γ_μ = d`, `Tr(γ^μ γ^ν) = d_s η^{μν}`, etc.).
"""
struct DiracTraceRule <: AbstractTensorRule end
struct EpsilonRule <: AbstractTensorRule end
struct CustomHookRule <: AbstractTensorRule end

"""
    DEFAULT_TENSOR_RULES

Default tuple of built-in [`AbstractTensorRule`](@ref) instances applied by [`contract_tensors`](@ref).
"""
const DEFAULT_TENSOR_RULES = (
    DeltaRule(),
    MetricRule(),
    MomContractRule(),
    PauliFierzRule(),
    SUNFierzRule(),
    PauliSpinRule(),
    DiracTraceRule(),
    EpsilonRule(),
    CustomHookRule(),
)

"""
    contract_custom_atom(a::TensorAtom, ctx::ContractionContext)
    contract_custom_atom(::Val{species}, a::TensorAtom, ctx::ContractionContext)

Single-atom contraction hook for custom [`AbstractTensor`](@ref) types. Return `nothing` if
inapplicable, or a `TensorExpr` replacement for `a`.
"""
contract_custom_atom(::TensorAtom, ::ContractionContext) = nothing
function contract_custom_atom(::Val, a::TensorAtom, ctx::ContractionContext)
    return contract_custom_atom(a, ctx)
end

"""
    contract_custom_pair(a::TensorAtom, b::TensorAtom, shared::SymIndex, ctx::ContractionContext)
    contract_custom_pair(::Val{species}, a::TensorAtom, b::TensorAtom, shared::SymIndex, ctx::ContractionContext)

Pairwise contraction hook for custom [`AbstractTensor`](@ref) atoms sharing contracted index
`shared`. Return `nothing` if inapplicable, or a `TensorExpr` replacing `a * b`.
"""
contract_custom_pair(::TensorAtom, ::TensorAtom, ::SymIndex, ::ContractionContext) = nothing
function contract_custom_pair(
    ::Val, a::TensorAtom, b::TensorAtom, shared::SymIndex, ctx::ContractionContext
)
    return contract_custom_pair(a, b, shared, ctx)
end

"""
    contract_custom_cluster(atoms::AbstractVector{TensorAtom}, species::Symbol, ctx::ContractionContext)
    contract_custom_cluster(::Val{species}, atoms::AbstractVector{TensorAtom}, species_sym::Symbol, ctx::ContractionContext)

Multi-atom cluster contraction hook for custom [`AbstractTensor`](@ref) species (e.g.
traces or multi-tensor Fierz identities). Return `nothing` if inapplicable, or a
`TensorExpr` replacing the cluster.
"""
function contract_custom_cluster(
    ::AbstractVector{TensorAtom}, ::Symbol, ::ContractionContext
)
    return nothing
end
function contract_custom_cluster(
    ::Val, atoms::AbstractVector{TensorAtom}, species::Symbol, ctx::ContractionContext
)
    return contract_custom_cluster(atoms, species, ctx)
end

function _relabel_tensor_atom_by_label(
    t::TensorAtom, src::SymIndex, dst::SymIndex
)::TensorAtom
    new_idxs = SymIndex[same_index_label(i, src) ? dst : i for i in t.indices]
    return TensorAtom(
        t.species,
        t.name,
        new_idxs;
        custom_species=t.custom_species,
        edge_id=t.edge_id,
        mom1=t.mom1,
        mom2=t.mom2,
        symmetry=t.symmetry,
    )
end

@inline function _is_contracted_label(idx::SymIndex, contracted::Set{SymIndex})::Bool
    idx in contracted && return true
    dual(idx) in contracted && return true
    return false
end

function _sym_index_count(target::SymIndex, atoms::Vector{TensorAtom})::Int
    cnt = 0
    @inbounds for a in atoms
        for idx in a.indices
            same_index_label(idx, target) && (cnt += 1)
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
            same_index_label(idx, target) && return true
        end
    end
    return false
end

function _repeated_sym_indices(atoms::Vector{TensorAtom})::Set{SymIndex}
    # Group by (name, copy_id, space) ignoring variance so up(μ) + down(μ) counts as 2!
    counts = Dict{SymIndex,Int}()
    for a in atoms
        for idx in a.indices
            key = down(idx)
            counts[key] = get(counts, key, 0) + 1
        end
    end
    out = Set{SymIndex}()
    for (idx, cnt) in counts
        if cnt >= 2
            push!(out, idx)
            push!(out, up(idx))
        end
    end
    return out
end

function atoms_without(atoms::Vector{TensorAtom}, i::Int)::Vector{TensorAtom}
    n = length(atoms)
    rem = Vector{TensorAtom}(undef, n - 1)
    idx = 0
    @inbounds for k in 1:n
        k == i && continue
        idx += 1
        rem[idx] = atoms[k]
    end
    return rem
end

function atoms_without(atoms::Vector{TensorAtom}, i::Int, j::Int)::Vector{TensorAtom}
    n = length(atoms)
    rem = Vector{TensorAtom}(undef, n - 2)
    idx = 0
    @inbounds for k in 1:n
        (k == i || k == j) && continue
        idx += 1
        rem[idx] = atoms[k]
    end
    return rem
end

function apply_tensor_rule!(
    ::DeltaRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    for i in eachindex(atoms)
        a = atoms[i]
        a.species === TensorSpecies.Delta || continue
        i1, i2 = a.indices[1], a.indices[2]
        if same_index_label(i1, i2)
            rem = atoms_without(atoms, i)
            if !_is_contracted_label(i1, contracted) ||
                _sym_index_occurs_elsewhere(i1, atoms, i)
                push!(worklist, (rem, c))
                return true
            end
            push!(worklist, (rem, c * space_dim(i1.space)))
            return true
        end
        in1 = _is_contracted_label(i1, contracted)
        in2 = _is_contracted_label(i2, contracted)
        if !(in1 || in2)
            for j in (i + 1):length(atoms)
                if isequal(atoms[j], a)
                    rem = atoms_without(atoms, j)
                    push!(worklist, (rem, c))
                    return true
                end
            end
            continue
        end
        src, dst = in2 ? (i2, i1) : (i1, i2)
        rem = Vector{TensorAtom}(undef, length(atoms) - 1)
        idx = 0
        @inbounds for j in eachindex(atoms)
            j == i && continue
            idx += 1
            rem[idx] = _relabel_tensor_atom_by_label(atoms[j], src, dst)
        end
        push!(worklist, (rem, c))
        return true
    end
    return false
end

function apply_tensor_rule!(
    ::MetricRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    for i in eachindex(atoms)
        a = atoms[i]
        a.species === TensorSpecies.Metric || continue
        i1, i2 = a.indices[1], a.indices[2]
        # η^μ_μ = d (only when index variances can contract!)
        if same_index_label(i1, i2) && can_contract(i1, i2)
            rem = atoms_without(atoms, i)
            if _is_contracted_label(i1, contracted) &&
                !_sym_index_occurs_elsewhere(i1, atoms, i)
                push!(worklist, (rem, c * space_dim(i1.space)))
                return true
            end
            continue
        end
        # Metric raising/lowering: η^{μν} X_ν = X^μ (or η_{μν} X^ν = X_μ)
        for (src, dst) in ((i2, i1), (i1, i2))
            (_is_contracted_label(src, contracted) && _sym_index_count(src, atoms) == 2) ||
                continue
            rem = TensorAtom[]
            sizehint!(rem, length(atoms) - 1)
            replaced = false
            for j in eachindex(atoms)
                j == i && continue
                aj = atoms[j]
                if !replaced &&
                    any(x -> same_index_label(x, src) && can_contract(x, src), aj.indices)
                    new_idxs = SymIndex[
                        same_index_label(x, src) ? dst : x for x in aj.indices
                    ]
                    push!(
                        rem,
                        TensorAtom(
                            aj.species,
                            aj.name,
                            new_idxs;
                            custom_species=aj.custom_species,
                            edge_id=aj.edge_id,
                            mom1=aj.mom1,
                            mom2=aj.mom2,
                            symmetry=aj.symmetry,
                        ),
                    )
                    replaced = true
                else
                    push!(rem, aj)
                end
            end
            if replaced
                push!(worklist, (rem, c))
                return true
            end
        end
    end
    return false
end

function apply_tensor_rule!(
    ::MomContractRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.species === TensorSpecies.MomVec || continue
        μ = ai.indices[1]
        (_is_contracted_label(μ, contracted) && _sym_index_count(μ, atoms) == 2) || continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.species === TensorSpecies.MomVec || continue
            ν = aj.indices[1]
            (same_index_label(μ, ν) && can_contract(μ, ν)) || continue
            rem = atoms_without(atoms, i, j)
            push!(rem, to_tensor_atom(MomDot(ai.mom1, aj.mom1)))
            push!(worklist, (rem, c))
            return true
        end
    end
    return false
end

function apply_tensor_rule!(
    ::PauliFierzRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.species === TensorSpecies.Pauli || continue
        (
            _is_contracted_label(ai.indices[1], contracted) &&
            _sym_index_count(ai.indices[1], atoms) == 2
        ) || continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.species === TensorSpecies.Pauli || continue
            same_index_label(ai.indices[1], aj.indices[1]) || continue
            rem = atoms_without(atoms, i, j)
            α, β = ai.indices[2], ai.indices[3]
            γ, δ = aj.indices[2], aj.indices[3]
            t1 = vcat(
                rem, TensorAtom[to_tensor_atom(Delta(α, δ)), to_tensor_atom(Delta(β, γ))]
            )
            t2 = vcat(
                rem, TensorAtom[to_tensor_atom(Delta(α, β)), to_tensor_atom(Delta(γ, δ))]
            )
            push!(worklist, (t1, 2 * c))
            push!(worklist, (t2, -c))
            return true
        end
    end
    return false
end

function apply_tensor_rule!(
    ::SUNFierzRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.species === TensorSpecies.SUNGenerator || continue
        (
            _is_contracted_label(ai.indices[1], contracted) &&
            _sym_index_count(ai.indices[1], atoms) == 2
        ) || continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.species === TensorSpecies.SUNGenerator || continue
            same_index_label(ai.indices[1], aj.indices[1]) || continue
            rem = atoms_without(atoms, i, j)
            r1, c1 = ai.indices[2], ai.indices[3]
            r2, c2 = aj.indices[2], aj.indices[3]
            inv_n = inv(space_dim(r1.space))
            half_c = (1 // 2) * c
            t1 = vcat(
                rem,
                TensorAtom[to_tensor_atom(Delta(r1, c2)), to_tensor_atom(Delta(c1, r2))],
            )
            t2 = vcat(
                rem,
                TensorAtom[to_tensor_atom(Delta(r1, c1)), to_tensor_atom(Delta(r2, c2))],
            )
            push!(worklist, (t1, half_c))
            push!(worklist, (t2, -(half_c * inv_n)))
            return true
        end
    end
    return false
end

function apply_tensor_rule!(
    ::PauliSpinRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    for a in atoms
        if (
                a.species === TensorSpecies.Pauli ||
                a.species === TensorSpecies.SUNGenerator
            ) &&
            same_index_label(a.indices[2], a.indices[3]) &&
            _is_contracted_label(a.indices[2], contracted) &&
            _sym_index_count(a.indices[2], atoms) == 2
            return true
        end
    end
    for i in eachindex(atoms)
        ai = atoms[i]
        ai.species === TensorSpecies.SUNGenerator || continue
        (
            _is_contracted_label(ai.indices[3], contracted) &&
            _sym_index_count(ai.indices[3], atoms) == 2
        ) || continue
        for j in eachindex(atoms)
            i == j && continue
            aj = atoms[j]
            aj.species === TensorSpecies.SUNGenerator || continue
            if same_index_label(ai.indices[3], aj.indices[2]) &&
                same_index_label(aj.indices[3], ai.indices[2]) &&
                _is_contracted_label(ai.indices[2], contracted) &&
                _sym_index_count(ai.indices[2], atoms) == 2
                rem = atoms_without(atoms, i, j)
                push!(
                    worklist,
                    (
                        vcat(
                            rem,
                            TensorAtom[to_tensor_atom(Delta(ai.indices[1], aj.indices[1]))],
                        ),
                        (1 // 2) * c,
                    ),
                )
                return true
            end
        end
    end
    for i in eachindex(atoms)
        ai = atoms[i]
        ai.species === TensorSpecies.Pauli || continue
        (
            _is_contracted_label(ai.indices[3], contracted) &&
            _sym_index_count(ai.indices[3], atoms) == 2
        ) || continue
        for j in eachindex(atoms)
            i == j && continue
            aj = atoms[j]
            aj.species === TensorSpecies.Pauli || continue
            same_index_label(ai.indices[3], aj.indices[2]) || continue
            if same_index_label(aj.indices[3], ai.indices[2]) &&
                _is_contracted_label(ai.indices[2], contracted) &&
                _sym_index_count(ai.indices[2], atoms) == 2
                rem = atoms_without(atoms, i, j)
                push!(
                    worklist,
                    (
                        vcat(
                            rem,
                            TensorAtom[to_tensor_atom(Delta(ai.indices[1], aj.indices[1]))],
                        ),
                        2 * c,
                    ),
                )
                return true
            end
            rem = atoms_without(atoms, i, j)
            d_branch = vcat(
                rem,
                TensorAtom[
                    to_tensor_atom(Delta(ai.indices[1], aj.indices[1])),
                    to_tensor_atom(Delta(ai.indices[2], aj.indices[3])),
                ],
            )
            push!(worklist, (d_branch, c))

            fresh_axis = fresh_index!(ctx, ai.indices[1].space)
            e_atom = TensorAtom(
                TensorSpecies.Epsilon,
                :ϵ,
                SymIndex[ai.indices[1], aj.indices[1], fresh_axis];
                symmetry=TENSOR_SYM_ANTISYMMETRIC,
            )
            p_atom = TensorAtom(
                TensorSpecies.Pauli, :σ, SymIndex[fresh_axis, ai.indices[2], aj.indices[3]]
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
    if same_index_label(idxs[3], target)
        return (idxs[1], idxs[2])
    elseif same_index_label(idxs[1], target)
        return (idxs[2], idxs[3])
    else
        return (idxs[3], idxs[1])
    end
end

function apply_tensor_rule!(
    ::EpsilonRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        ai.species === TensorSpecies.Epsilon || continue
        space_dim(ai.indices[1].space) == DimPoly(3) || continue
        for j in (i + 1):n
            aj = atoms[j]
            aj.species === TensorSpecies.Epsilon || continue
            isequal(ai.indices[1].space, aj.indices[1].space) || continue
            shared = nothing
            for cand in ai.indices
                if _is_contracted_label(cand, contracted) &&
                    _sym_index_count(cand, atoms) == 2 &&
                    any(x -> same_index_label(x, cand), aj.indices)
                    shared = cand
                    break
                end
            end
            shared === nothing && continue
            a1, a2 = _cyclic_eps_other_two(ai.indices, shared)
            b1, b2 = _cyclic_eps_other_two(aj.indices, shared)
            rem = atoms_without(atoms, i, j)
            t1 = vcat(
                rem,
                TensorAtom[to_tensor_atom(Delta(a1, b1)), to_tensor_atom(Delta(a2, b2))],
            )
            t2 = vcat(
                rem,
                TensorAtom[to_tensor_atom(Delta(a1, b2)), to_tensor_atom(Delta(a2, b1))],
            )
            push!(worklist, (t1, c))
            push!(worklist, (t2, -c))
            return true
        end
    end
    return false
end

function _dirac_metric_atom(mu::SymIndex, nu::SymIndex)::TensorAtom
    if mu.space.metric === MetricKind.None
        return to_tensor_atom(Delta(mu, nu))
    end
    return to_tensor_atom(Metric(mu, nu))
end

function _expand_dirac_even_trace!(
    out::Vector{Tuple{Vector{TensorAtom},Int}},
    lorentz_idxs::Vector{SymIndex},
    acc::Vector{TensorAtom},
    sgn::Int,
)::Nothing
    k = length(lorentz_idxs)
    if k == 0
        push!(out, (copy(acc), sgn))
        return nothing
    end
    mu1 = lorentz_idxs[1]
    for j in 2:k
        pair_atom = _dirac_metric_atom(mu1, lorentz_idxs[j])
        sub = Vector{SymIndex}(undef, k - 2)
        pos = 0
        for m in 2:k
            m == j && continue
            pos += 1
            sub[pos] = lorentz_idxs[m]
        end
        push!(acc, pair_atom)
        _expand_dirac_even_trace!(out, sub, acc, iseven(j) ? sgn : -sgn)
        pop!(acc)
    end
    return nothing
end

function apply_tensor_rule!(
    ::DiracTraceRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    contracted = ctx.contracted
    gamma_pos = Int[]
    @inbounds for i in eachindex(atoms)
        atoms[i].species === TensorSpecies.DiracGamma && push!(gamma_pos, i)
    end
    isempty(gamma_pos) && return false

    # 1. Single-gamma trace: γ^μ_{αα} = 0 (strictly when α is contracted only inside this γ)
    for idx_pos in gamma_pos
        g = atoms[idx_pos]
        r, col = g.indices[2], g.indices[3]
        if same_index_label(r, col) &&
            _is_contracted_label(r, contracted) &&
            _sym_index_count(r, atoms) == 2
            return true
        end
    end

    # 2. Adjacent Lorentz contraction γ^μ_{αβ} γ_{μ,βγ} = d * δ_{αγ}
    for ia in gamma_pos
        ga = atoms[ia]
        mu1, a_row, a_col = ga.indices[1], ga.indices[2], ga.indices[3]
        _is_contracted_label(mu1, contracted) || continue
        _sym_index_count(mu1, atoms) == 2 || continue
        for ib in gamma_pos
            ib == ia && continue
            gb = atoms[ib]
            mu2, b_row, b_col = gb.indices[1], gb.indices[2], gb.indices[3]
            (same_index_label(mu1, mu2) && can_contract(mu1, mu2)) || continue
            # Check direct spinor adjacency: a_col == b_row (contracted with count 2)
            if same_index_label(a_col, b_row) &&
                _is_contracted_label(a_col, contracted) &&
                _sym_index_count(a_col, atoms) == 2
                d_dim = space_dim(mu1.space)
                rem = atoms_without(atoms, ia, ib)
                push!(rem, to_tensor_atom(Delta(a_row, b_col)))
                push!(worklist, (rem, c * d_dim))
                return true
            end
        end
    end

    # 3. One-intervening Lorentz contraction: γ^μ_{αβ} γ^ν_{βγ} γ_{μ,γδ} = (2 - d) γ^ν_{αδ}
    if length(gamma_pos) >= 3
        for ia in gamma_pos
            ga = atoms[ia]
            mu1, a_row, a_col = ga.indices[1], ga.indices[2], ga.indices[3]
            _is_contracted_label(mu1, contracted) || continue
            _sym_index_count(mu1, atoms) == 2 || continue
            (
                _is_contracted_label(a_col, contracted) &&
                _sym_index_count(a_col, atoms) == 2
            ) || continue
            for ib in gamma_pos
                ib == ia && continue
                gb = atoms[ib]
                nu, b_row, b_col = gb.indices[1], gb.indices[2], gb.indices[3]
                same_index_label(a_col, b_row) || continue
                (
                    _is_contracted_label(b_col, contracted) &&
                    _sym_index_count(b_col, atoms) == 2
                ) || continue
                for ic in gamma_pos
                    (ic == ia || ic == ib) && continue
                    gc = atoms[ic]
                    mu2, c_row, c_col = gc.indices[1], gc.indices[2], gc.indices[3]
                    same_index_label(b_col, c_row) || continue
                    (same_index_label(mu1, mu2) && can_contract(mu1, mu2)) || continue
                    d_dim = space_dim(mu1.space)
                    coeff = DimPoly(2) - d_dim
                    rem = TensorAtom[]
                    sizehint!(rem, length(atoms) - 2)
                    for k in eachindex(atoms)
                        (k == ia || k == ib || k == ic) && continue
                        push!(rem, atoms[k])
                    end
                    push!(rem, to_tensor_atom(DiracGamma(nu, a_row, c_col)))
                    push!(worklist, (rem, c * coeff))
                    return true
                end
            end
        end
    end

    # 3b. Two-intervening Lorentz contraction:
    #     γ^μ_{αβ} γ^ν_{βγ} γ^ρ_{γδ} γ_{μ,δε} = 4 η^{νρ} δ_{αε} + (d - 4) γ^ν_{αγ} γ^ρ_{γε}
    if length(gamma_pos) >= 4
        for ia in gamma_pos
            ga = atoms[ia]
            mu1, a_row, a_col = ga.indices[1], ga.indices[2], ga.indices[3]
            _is_contracted_label(mu1, contracted) || continue
            _sym_index_count(mu1, atoms) == 2 || continue
            (
                _is_contracted_label(a_col, contracted) &&
                _sym_index_count(a_col, atoms) == 2
            ) || continue
            for ib in gamma_pos
                ib == ia && continue
                gb = atoms[ib]
                nu, b_row, b_col = gb.indices[1], gb.indices[2], gb.indices[3]
                same_index_label(a_col, b_row) || continue
                (
                    _is_contracted_label(b_col, contracted) &&
                    _sym_index_count(b_col, atoms) == 2
                ) || continue
                for ic in gamma_pos
                    (ic == ia || ic == ib) && continue
                    gc = atoms[ic]
                    rho, c_row, c_col = gc.indices[1], gc.indices[2], gc.indices[3]
                    same_index_label(b_col, c_row) || continue
                    (
                        _is_contracted_label(c_col, contracted) &&
                        _sym_index_count(c_col, atoms) == 2
                    ) || continue
                    for id in gamma_pos
                        (id == ia || id == ib || id == ic) && continue
                        gd = atoms[id]
                        mu2, d_row, d_col = gd.indices[1], gd.indices[2], gd.indices[3]
                        same_index_label(c_col, d_row) || continue
                        (same_index_label(mu1, mu2) && can_contract(mu1, mu2)) || continue
                        d_dim = space_dim(mu1.space)
                        base_rem = TensorAtom[]
                        sizehint!(base_rem, length(atoms) - 2)
                        for k in eachindex(atoms)
                            (k == ia || k == ib || k == ic || k == id) && continue
                            push!(base_rem, atoms[k])
                        end
                        # Term 1: 4 η^{νρ} δ_{αε}
                        rem1 = copy(base_rem)
                        push!(rem1, to_tensor_atom(Metric(nu, rho)))
                        push!(rem1, to_tensor_atom(Delta(a_row, d_col)))
                        push!(worklist, (rem1, c * DimPoly(4)))
                        # Term 2: (d - 4) γ^ν_{αγ} γ^ρ_{γε}
                        c2 = c * (d_dim - DimPoly(4))
                        if !iszero(c2)
                            rem2 = copy(base_rem)
                            push!(rem2, to_tensor_atom(DiracGamma(nu, a_row, b_col)))
                            push!(rem2, to_tensor_atom(DiracGamma(rho, b_col, d_col)))
                            push!(worklist, (rem2, c2))
                        end
                        return true
                    end
                end
            end
        end
    end

    # 4. Closed spinor trace cycle: γ^{μ_1}_{α_1 α_2} ... γ^{μ_k}_{α_k α_1}
    # Walk from each gamma following contracted spinor links (col -> next row).
    for start_pos in gamma_pos
        chain = Int[start_pos]
        visited = Set{Int}(chain)
        cur = start_pos
        closed = false
        while true
            col_idx = atoms[cur].indices[3]
            if !(
                _is_contracted_label(col_idx, contracted) &&
                _sym_index_count(col_idx, atoms) == 2
            )
                break
            end
            # Check if closes back to start_pos.row
            if same_index_label(col_idx, atoms[start_pos].indices[2])
                closed = true
                break
            end
            next_pos = 0
            for cand in gamma_pos
                cand in visited && continue
                if same_index_label(col_idx, atoms[cand].indices[2])
                    next_pos = cand
                    break
                end
            end
            next_pos == 0 && break
            push!(chain, next_pos)
            push!(visited, next_pos)
            cur = next_pos
        end
        closed || continue

        k = length(chain)
        if isodd(k)
            # Odd trace of Dirac gammas vanishes identically in every dimension!
            return true
        end
        # Even trace: Tr(γ^{μ_1} ... γ^{μ_k}) = d_s * Σ (-1)^π ∏ η^{μ_a μ_b}
        ds_dim = space_dim(atoms[start_pos].indices[2].space)
        lorentz_idxs = SymIndex[atoms[p].indices[1] for p in chain]
        chain_set = Set{Int}(chain)
        rem = TensorAtom[]
        sizehint!(rem, length(atoms) - k)
        for i in eachindex(atoms)
            i in chain_set || push!(rem, atoms[i])
        end
        terms_out = Tuple{Vector{TensorAtom},Int}[]
        _expand_dirac_even_trace!(terms_out, lorentz_idxs, TensorAtom[], 1)
        for (metric_atoms, sgn) in terms_out
            push!(worklist, (vcat(rem, metric_atoms), c * ds_dim * DimPoly(sgn)))
        end
        return true
    end

    return false
end

@inline function _is_builtin_tensor_species(sp::TensorSpecies.T)::Bool
    return sp !== TensorSpecies.Custom
end

function _push_replacement!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    rem::Vector{TensorAtom},
    c::DimPoly,
    repl::TensorExpr,
)::Bool
    for (r_atoms, r_c) in repl.terms
        push!(worklist, (vcat(rem, r_atoms), c * r_c))
    end
    return true
end

function _push_replacement!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    rem::Vector{TensorAtom},
    c::DimPoly,
    repl::DimPoly,
)::Bool
    !iszero(repl) && push!(worklist, (rem, c * repl))
    return true
end

function _push_replacement!(
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    rem::Vector{TensorAtom},
    c::DimPoly,
    repl::Number,
)::Bool
    dp = DimPoly(repl)
    !iszero(dp) && push!(worklist, (rem, c * dp))
    return true
end

function apply_tensor_rule!(
    ::CustomHookRule,
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    # Zero overhead on built-in-only contractions
    has_custom = false
    @inbounds for a in atoms
        if !_is_builtin_tensor_species(a.species)
            has_custom = true
            break
        end
    end
    has_custom || return false

    contracted = ctx.contracted
    # 1. Single-atom custom contraction (e.g. Tr(γ^μ) = 0)
    for i in eachindex(atoms)
        a = atoms[i]
        _is_builtin_tensor_species(a.species) && continue
        repl = contract_custom_atom(Val(a.custom_species), a, ctx)
        if repl !== nothing
            rem = atoms_without(atoms, i)
            return _push_replacement!(worklist, rem, c, repl)
        end
    end

    # 2. Custom cluster contraction grouped by species (e.g. 4-gamma Dirac trace cycles!)
    seen_species = Symbol[]
    for a in atoms
        _is_builtin_tensor_species(a.species) && continue
        a.custom_species in seen_species && continue
        push!(seen_species, a.custom_species)
        cluster = TensorAtom[]
        for k in eachindex(atoms)
            atoms[k].species === TensorSpecies.Custom &&
                atoms[k].custom_species === a.custom_species &&
                push!(cluster, atoms[k])
        end
        repl = contract_custom_cluster(
            Val(a.custom_species), cluster, a.custom_species, ctx
        )
        if repl !== nothing
            rem = TensorAtom[]
            sizehint!(rem, length(atoms) - length(cluster))
            for k in eachindex(atoms)
                !(
                    atoms[k].species === TensorSpecies.Custom &&
                    atoms[k].custom_species === a.custom_species
                ) && push!(rem, atoms[k])
            end
            return _push_replacement!(worklist, rem, c, repl)
        end
    end

    # 3. Pairwise custom contraction on any shared contracted index
    n = length(atoms)
    for i in 1:(n - 1)
        ai = atoms[i]
        _is_builtin_tensor_species(ai.species) && continue
        for j in (i + 1):n
            aj = atoms[j]
            for cand in ai.indices
                _is_contracted_label(cand, contracted) || continue
                any(x -> same_index_label(x, cand) && can_contract(x, cand), aj.indices) ||
                    continue
                repl = contract_custom_pair(Val(ai.custom_species), ai, aj, cand, ctx)
                if repl !== nothing
                    rem = atoms_without(atoms, i, j)
                    return _push_replacement!(worklist, rem, c, repl)
                end
            end
        end
    end
    return false
end

# Compile-time tuple unrolling over AbstractTensorRule instances (0 dynamic dispatch!)
@inline function _apply_rules_tuple!(
    ::Tuple{},
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    return false
end

@inline function _apply_rules_tuple!(
    rules::Tuple{AbstractTensorRule,Vararg{AbstractTensorRule}},
    worklist::Vector{Tuple{Vector{TensorAtom},DimPoly}},
    atoms::Vector{TensorAtom},
    c::DimPoly,
    ctx::ContractionContext,
)::Bool
    apply_tensor_rule!(first(rules), worklist, atoms, c, ctx) && return true
    return _apply_rules_tuple!(Base.tail(rules), worklist, atoms, c, ctx)
end

"""
    contract_tensors(expr[, contracted]; rules=DEFAULT_TENSOR_RULES)

Contract internal and Lorentz indices in a [`TensorExpr`](@ref), [`AbstractTensor`](@ref),
[`TensorAtom`](@ref), or [`QExpr`](@ref) using `rules`.

Applies built-in `Delta`, `Metric`, momentum-vector, `Pauli`, `SUNGenerator`, and `Epsilon`
rules alongside any custom [`AbstractTensorRule`](@ref) subtypes. When `contracted` is
omitted, repeated indices within each monomial are summed automatically (Einstein convention).
"""
function contract_tensors(
    t::Union{AbstractTensor,TensorAtom},
    contracted_in::Union{Nothing,AbstractVector{SymIndex},Set{SymIndex}}=nothing;
    rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES,
)::TensorExpr
    return contract_tensors(TensorExpr(t), contracted_in; rules)
end

function contract_tensors(
    expr::TensorExpr,
    contracted_in::Union{Nothing,AbstractVector{SymIndex},Set{SymIndex}}=nothing;
    rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES,
)::TensorExpr
    raw = Pair{Vector{TensorAtom},DimPoly}[]
    for (init_atoms, init_c) in expr.terms
        cset = if contracted_in === nothing
            _repeated_sym_indices(init_atoms)
        else
            Set{SymIndex}(contracted_in)
        end
        ctx = ContractionContext(cset)
        worklist = Tuple{Vector{TensorAtom},DimPoly}[(init_atoms, init_c)]
        while !isempty(worklist)
            atoms, c = pop!(worklist)
            iszero(c) && continue
            s, catoms = _canonicalize_tensor_list(atoms)
            iszero(s) && continue
            s != 1 && (c = -c)

            _apply_rules_tuple!(rules, worklist, catoms, c, ctx) && continue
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
    stable_sort!(vars)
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
