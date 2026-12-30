# Unified exact weight ring (`FactorKey`, `WeightExpr`, 0 type parameters) powered by
# `ExactScalars.ExactScalar`, plus universal `AbstractWeightedSum{K}` protocol shared by
# `QExpr` and `DiagramExpr{Rep, Role}`.

#########################
#  FactorKey Sentinels & Struct
#########################

const EMPTY_CFIELDS = CFieldAtom[]
const EMPTY_KERNELS = KernelAtom[]
const EMPTY_TENSORS = TensorAtom[]
const ONE_MOM_MONOMIAL = MomentumMonomial()

function _hash_factor_key(
    cfields::Vector{CFieldAtom},
    kernels::Vector{KernelAtom},
    tensors::Vector{TensorAtom},
    mom_monomial::MomentumMonomial,
)::UInt
    h = hash(FactorKey)
    h = hash(cfields, h)
    h = hash(kernels, h)
    h = hash(tensors, h)
    return hash(mom_monomial, h)
end

"""
    FactorKey

Concrete commuting non-scalar monomial key inside a [`WeightExpr`](@ref): c-number
background/probe fields, non-local/bilocal kernels, internal/Lorentz tensors, and routed
momentum monomial. All scalar numbers, coupling parameters, dimensions, radicals, and
Floquet unit phases (`expim`) live directly in the paired `ExactScalars.ExactScalar`.
"""
struct FactorKey
    cfields::Vector{CFieldAtom}
    kernels::Vector{KernelAtom}
    tensors::Vector{TensorAtom}
    mom_monomial::MomentumMonomial
    cached_hash::UInt
end

function FactorKey(
    cfields::Vector{CFieldAtom}=EMPTY_CFIELDS,
    kernels::Vector{KernelAtom}=EMPTY_KERNELS,
    tensors::Vector{TensorAtom}=EMPTY_TENSORS,
    mom_monomial::MomentumMonomial=ONE_MOM_MONOMIAL,
)
    cf = isempty(cfields) ? EMPTY_CFIELDS : cfields
    ks = isempty(kernels) ? EMPTY_KERNELS : kernels
    ts = isempty(tensors) ? EMPTY_TENSORS : tensors
    h = _hash_factor_key(cf, ks, ts, mom_monomial)
    return FactorKey(cf, ks, ts, mom_monomial, h)
end

const ONE_FACTOR_KEY = FactorKey()

@inline function is_unit_factor_key(k::FactorKey)::Bool
    return isempty(k.cfields) &&
           isempty(k.kernels) &&
           isempty(k.tensors) &&
           isempty(k.mom_monomial)
end

function Base.isequal(a::FactorKey, b::FactorKey)::Bool
    a.cached_hash == b.cached_hash || return false
    return isequal(a.cfields, b.cfields) &&
           isequal(a.kernels, b.kernels) &&
           isequal(a.tensors, b.tensors) &&
           isequal(a.mom_monomial, b.mom_monomial)
end
Base.:(==)(a::FactorKey, b::FactorKey) = isequal(a, b)
Base.hash(k::FactorKey, h::UInt) = hash(k.cached_hash, h)

function Base.isless(a::FactorKey, b::FactorKey)::Bool
    isequal(a.cfields, b.cfields) || return _vec_isless(a.cfields, b.cfields)
    isequal(a.kernels, b.kernels) || return _vec_isless(a.kernels, b.kernels)
    isequal(a.tensors, b.tensors) || return _vec_isless(a.tensors, b.tensors)
    return isless(a.mom_monomial, b.mom_monomial)
end

function _mul_factor_keys(a::FactorKey, b::FactorKey)::Tuple{Int8,FactorKey}
    is_unit_factor_key(a) && return (Int8(1), b)
    is_unit_factor_key(b) && return (Int8(1), a)
    cfields = if isempty(a.cfields)
        b.cfields
    elseif isempty(b.cfields)
        a.cfields
    else
        stable_sort!(vcat(a.cfields, b.cfields))
    end
    kernels = if isempty(a.kernels)
        b.kernels
    elseif isempty(b.kernels)
        a.kernels
    else
        stable_sort!(
            KernelAtom[_canonicalize_kernel_atom(k) for k in vcat(a.kernels, b.kernels)]
        )
    end
    tsign, tensors = if isempty(a.tensors) && isempty(b.tensors)
        (Int8(1), EMPTY_TENSORS)
    elseif isempty(a.tensors)
        _canonicalize_tensor_list(b.tensors)
    elseif isempty(b.tensors)
        _canonicalize_tensor_list(a.tensors)
    else
        _canonicalize_tensor_list(vcat(a.tensors, b.tensors))
    end
    iszero(tsign) && return (Int8(0), ONE_FACTOR_KEY)
    mm = if isempty(a.mom_monomial)
        b.mom_monomial
    elseif isempty(b.mom_monomial)
        a.mom_monomial
    else
        a.mom_monomial * b.mom_monomial
    end
    return (tsign, FactorKey(cfields, kernels, tensors, mm))
end

function _conj_tensor_atom(t::TensorAtom)::TensorAtom
    if (t.species === TensorSpecies.Pauli || t.species === TensorSpecies.SUNGenerator) &&
        length(t.indices) == 3
        return TensorAtom(
            t.species,
            t.name,
            SymIndex[t.indices[1], t.indices[3], t.indices[2]];
            custom_species=t.custom_species,
            edge_id=t.edge_id,
            mom1=t.mom1,
            mom2=t.mom2,
            symmetry=t.symmetry,
        )
    end
    return t
end

function _conj_kernel_atom(k::KernelAtom)::Tuple{Int8,KernelAtom}
    # In real-time coordinates, a real bath's retarded/advanced response kernels are real
    # ((V^R)^* = +V^R, (V^A)^* = +V^A) while the Keldysh kernel is purely imaginary
    # ((V^K)^* = -V^K), ensuring `is_keldysh_real(influence_action(...)) == true`.
    if k.retarded && k.component === KernelComponent.Keldysh
        return (Int8(-1), k)
    end
    return (Int8(1), k)
end

function _conj_factor_key(k::FactorKey)::Tuple{Int8,FactorKey}
    is_unit_factor_key(k) && return (Int8(1), ONE_FACTOR_KEY)
    cfields = if isempty(k.cfields)
        EMPTY_CFIELDS
    else
        stable_sort!(CFieldAtom[bar(c) for c in k.cfields])
    end
    ksign = Int8(1)
    kernels = if isempty(k.kernels)
        EMPTY_KERNELS
    else
        ks = Vector{KernelAtom}(undef, length(k.kernels))
        for i in eachindex(k.kernels)
            si, ki = _conj_kernel_atom(k.kernels[i])
            ksign *= si
            ks[i] = ki
        end
        stable_sort!(ks)
    end
    tsign, tensors = if isempty(k.tensors)
        (Int8(1), EMPTY_TENSORS)
    else
        _canonicalize_tensor_list(TensorAtom[_conj_tensor_atom(t) for t in k.tensors])
    end
    net_sign = Int8(ksign * tsign)
    iszero(net_sign) && return (Int8(0), ONE_FACTOR_KEY)
    return (net_sign, FactorKey(cfields, kernels, tensors, k.mom_monomial))
end

#########################
#       WeightExpr
#########################

function _normalize_weight_terms(
    raw::Vector{Pair{FactorKey,Coeff}}
)::Vector{Pair{FactorKey,Coeff}}
    isempty(raw) && return Pair{FactorKey,Coeff}[]
    canon = Pair{FactorKey,Coeff}[]
    sizehint!(canon, length(raw))
    for (fk, c) in raw
        iszero(c) && continue
        tsign, ts = _canonicalize_tensor_list(fk.tensors)
        iszero(tsign) && continue
        ks = if isempty(fk.kernels)
            EMPTY_KERNELS
        else
            stable_sort!(KernelAtom[_canonicalize_kernel_atom(k) for k in fk.kernels])
        end
        cfk = FactorKey(fk.cfields, ks, ts, fk.mom_monomial)
        push!(canon, cfk => (tsign == 1 ? c : -c))
    end
    isempty(canon) && return canon
    stable_sort_by!(canon, first)
    out = Pair{FactorKey,Coeff}[]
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
    WeightExpr

Unified 0-parameter exact commuting weight ring shared by [`QExpr`](@ref) and `DiagramExpr`.
Represents a canonical sorted sum of `FactorKey => ExactScalars.ExactScalar` pairs.
"""
struct WeightExpr
    terms::Vector{Pair{FactorKey,Coeff}}

    WeightExpr() = new(Pair{FactorKey,Coeff}[])
    function WeightExpr(c::Coeff)
        iszero(c) && return new(Pair{FactorKey,Coeff}[])
        return new(Pair{FactorKey,Coeff}[ONE_FACTOR_KEY => c])
    end
    function WeightExpr(terms::Vector{Pair{FactorKey,Coeff}})
        return new(_normalize_weight_terms(terms))
    end
end

WeightExpr(c::Number) = WeightExpr(to_cnum(c))
WeightExpr(c::SymbolicUtils.BasicSymbolic) = WeightExpr(to_cnum(c))
function WeightExpr(fk::FactorKey, c::Coeff=one(Coeff))
    iszero(c) && return WeightExpr()
    return WeightExpr(Pair{FactorKey,Coeff}[fk => c])
end
function WeightExpr(cf::CFieldAtom)
    return WeightExpr(FactorKey(CFieldAtom[cf]))
end
WeightExpr(cf::CFieldFamily) = WeightExpr(CFieldAtom(cf))
function WeightExpr(k::KernelAtom)
    return WeightExpr(FactorKey(EMPTY_CFIELDS, KernelAtom[k]))
end
function WeightExpr(t::TensorAtom)
    return WeightExpr(FactorKey(EMPTY_CFIELDS, EMPTY_KERNELS, TensorAtom[t]))
end
WeightExpr(t::AbstractTensor) = WeightExpr(to_tensor_atom(t))
function WeightExpr(te::TensorExpr)
    iszero(te) && return WeightExpr()
    raw = Pair{FactorKey,Coeff}[
        FactorKey(EMPTY_CFIELDS, EMPTY_KERNELS, copy(atoms)) => dp for
        (atoms, dp) in te.terms
    ]
    return WeightExpr(raw)
end

Base.zero(::Type{WeightExpr}) = WeightExpr()
Base.zero(::WeightExpr) = WeightExpr()
Base.one(::Type{WeightExpr}) = WeightExpr(one(Coeff))
Base.one(::WeightExpr) = WeightExpr(one(Coeff))
Base.iszero(w::WeightExpr) = isempty(w.terms)
Base.isempty(w::WeightExpr) = isempty(w.terms)
Base.iterate(w::WeightExpr) = iterate(w.terms)
Base.iterate(w::WeightExpr, state) = iterate(w.terms, state)
function Base.isone(w::WeightExpr)::Bool
    return length(w.terms) == 1 &&
           is_unit_factor_key(w.terms[1].first) &&
           isone(w.terms[1].second)
end
Base.length(w::WeightExpr) = length(w.terms)

Base.isequal(a::WeightExpr, b::WeightExpr) = isequal(a.terms, b.terms)
Base.:(==)(a::WeightExpr, b::WeightExpr) = isequal(a, b)
Base.:(==)(a::WeightExpr, b::Union{Number,Coeff}) = isequal(a, WeightExpr(b))
Base.:(==)(a::Union{Number,Coeff}, b::WeightExpr) = b == a
Base.hash(w::WeightExpr, h::UInt) = hash(WeightExpr, hash(w.terms, h))

function Base.:-(w::WeightExpr)::WeightExpr
    return WeightExpr(Pair{FactorKey,Coeff}[k => -v for (k, v) in w.terms])
end

function Base.:+(a::WeightExpr, b::WeightExpr)::WeightExpr
    isempty(a.terms) && return b
    isempty(b.terms) && return a
    raw = Vector{Pair{FactorKey,Coeff}}(undef, length(a.terms) + length(b.terms))
    copyto!(raw, 1, a.terms, 1, length(a.terms))
    copyto!(raw, length(a.terms) + 1, b.terms, 1, length(b.terms))
    return WeightExpr(raw)
end
Base.:-(a::WeightExpr, b::WeightExpr) = a + (-b)

function Base.:*(a::WeightExpr, b::WeightExpr)::WeightExpr
    (iszero(a) || iszero(b)) && return zero(WeightExpr)
    isone(a) && return b
    isone(b) && return a
    raw = Pair{FactorKey,Coeff}[]
    sizehint!(raw, length(a.terms) * length(b.terms))
    for (ka, va) in a.terms
        for (kb, vb) in b.terms
            s, k = _mul_factor_keys(ka, kb)
            iszero(s) && continue
            v = va * vb
            push!(raw, k => (s == 1 ? v : -v))
        end
    end
    return WeightExpr(raw)
end

for Other in (
    Number,
    Coeff,
    SymbolicUtils.BasicSymbolic,
    CFieldFamily,
    CFieldAtom,
    KernelAtom,
    TensorAtom,
    AbstractTensor,
    TensorExpr,
)
    @eval begin
        Base.:+(a::WeightExpr, b::$Other) = a + WeightExpr(b)
        Base.:+(a::$Other, b::WeightExpr) = WeightExpr(a) + b
        Base.:-(a::WeightExpr, b::$Other) = a - WeightExpr(b)
        Base.:-(a::$Other, b::WeightExpr) = WeightExpr(a) - b
        Base.:*(a::WeightExpr, b::$Other) = a * WeightExpr(b)
        Base.:*(a::$Other, b::WeightExpr) = WeightExpr(a) * b
    end
end

Base.:/(w::WeightExpr, c::Union{Number,Coeff}) = w * WeightExpr(inv(to_cnum(c)))
Base.://(w::WeightExpr, c::Number) = w / c

function Base.:^(w::WeightExpr, n::Integer)::WeightExpr
    k = Int(n)
    k < 0 && throw(DomainError(k, "negative powers of WeightExpr are not supported"))
    k == 0 && return one(WeightExpr)
    acc = one(WeightExpr)
    base = w
    while k > 0
        isodd(k) && (acc = acc * base)
        k >>= 1
        k > 0 && (base = base * base)
    end
    return acc
end

function Base.conj(w::WeightExpr)::WeightExpr
    raw = Pair{FactorKey,Coeff}[]
    sizehint!(raw, length(w.terms))
    for (fk, c) in w.terms
        s, cfk = _conj_factor_key(fk)
        iszero(s) && continue
        cc = conj(c)
        push!(raw, cfk => (s == 1 ? cc : -cc))
    end
    return WeightExpr(raw)
end
bar(w::WeightExpr) = conj(w)
Base.adjoint(w::WeightExpr) = conj(w)

#########################
#  CAS Operations on WeightExpr (powered by ExactScalars)
#########################

function _to_coeff_pattern(m)::Coeff
    m isa Coeff && return m
    m isa Symbol && return param_var(m)
    m isa Number && return to_cnum(m)
    m isa SymbolicUtils.BasicSymbolic && return to_cnum(m)
    if m isa WeightExpr
        length(m.terms) == 1 && is_unit_factor_key(m.terms[1].first) ||
            throw(ArgumentError("expected a pure scalar/parameter monomial, got $m"))
        return m.terms[1].second
    elseif m isa QExpr
        length(m.terms) == 1 && isempty(m.terms[1].first.fields) ||
            throw(ArgumentError("expected a pure scalar/parameter monomial, got $m"))
        return _to_coeff_pattern(m.terms[1].second)
    elseif m isa ParameterMonomial
        acc = one(Coeff)
        for p in m.powers
            acc = acc * (param_var(p.name)^p.exponent)
        end
        return acc
    end
    return throw(ArgumentError("unsupported parameter monomial selector: $(typeof(m))"))
end

"""
    sector(w::WeightExpr, m; vars=nothing)
    w[m]

Return the sub-expression of `w` matching the exact parameter powers of `m`, preserving `m`
so `w == sum(w[m] for m in ...)`.
"""
function sector(w::WeightExpr, m; vars=nothing)::WeightExpr
    pat = _to_coeff_pattern(m)
    kept = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        sc = ExactScalars.coeff(c, pat; vars) * pat
        iszero(sc) || push!(kept, fk => sc)
    end
    return WeightExpr(kept)
end

"""
    coeff(w::WeightExpr, m; vars=nothing)

Extract the coefficient multiplying parameter monomial `m` in `w`, stripping `m`.
"""
function coeff(w::WeightExpr, m; vars=nothing)::WeightExpr
    pat = _to_coeff_pattern(m)
    kept = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        cc = ExactScalars.coeff(c, pat; vars)
        iszero(cc) || push!(kept, fk => cc)
    end
    return WeightExpr(kept)
end

function Base.getindex(w::WeightExpr, m::Union{Coeff,Num,WeightExpr,ParameterMonomial})
    return sector(w, m)
end

"""
    map_coefficients(f, x)

Apply scalar transformation `f` to every exact scalar coefficient in `x` (dropping any zero
results and maintaining canonical form). Works uniformly across `WeightExpr`, `QExpr`,
`Action`, `DiagramExpr`, `NambuSelfEnergy`, and `CollisionKernel`.
"""
function map_coefficients(f, w::WeightExpr)::WeightExpr
    kept = Pair{FactorKey,Coeff}[]
    sizehint!(kept, length(w.terms))
    for (fk, c) in w.terms
        nc = to_cnum(f(c))
        iszero(nc) || push!(kept, fk => nc)
    end
    return WeightExpr(kept)
end

"""Keep terms in `w` whose power in `p` is at most `max_order` (or within `orders`)."""
function series(w::WeightExpr, p, max_order::Integer)::WeightExpr
    kept = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        tc = ExactScalars.truncate_order(c, p; max=max_order)
        iszero(tc) || push!(kept, fk => tc)
    end
    return WeightExpr(kept)
end

function series(w::WeightExpr, p, orders::UnitRange{<:Integer})::WeightExpr
    kept = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        tc = ExactScalars.truncate_order(c, p; min=first(orders), max=last(orders))
        iszero(tc) || push!(kept, fk => tc)
    end
    return WeightExpr(kept)
end

function contract_tensors(
    w::WeightExpr,
    contracted_in::Union{Nothing,AbstractVector{SymIndex},Set{SymIndex}}=nothing;
    rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES,
)::WeightExpr
    raw = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        if isempty(fk.tensors)
            push!(raw, fk => c)
            continue
        end
        te = contract_tensors(
            TensorExpr(Pair{Vector{TensorAtom},Coeff}[fk.tensors => c]),
            contracted_in;
            rules,
        )
        for (atoms, c_dp) in te.terms
            new_fk = FactorKey(fk.cfields, fk.kernels, atoms, fk.mom_monomial)
            push!(raw, new_fk => c_dp)
        end
    end
    return WeightExpr(raw)
end

"""Relabel repeated dummy `SymIndex` names inside each tensor product to canonical names."""
function canonicalize_indices(w::WeightExpr)::WeightExpr
    raw = Pair{FactorKey,Coeff}[]
    for (fk, c) in w.terms
        if isempty(fk.tensors)
            push!(raw, fk => c)
            continue
        end
        rep = _repeated_sym_indices(fk.tensors)
        if isempty(rep)
            push!(raw, fk => c)
            continue
        end
        mapping = Dict{Tuple{Symbol,UInt16,IndexSpace},SymIndex}()
        counter = 0
        new_atoms = TensorAtom[]
        for a in fk.tensors
            new_idxs = SymIndex[]
            for idx in a.indices
                if _is_contracted_label(idx, rep)
                    key = (idx.name, idx.copy_id, idx.space)
                    base_idx = get(mapping, key, nothing)
                    if base_idx === nothing
                        counter += 1
                        base_idx = SymIndex(
                            Symbol(:_d, counter),
                            idx.space,
                            idx.space.default_var,
                            UInt16(0),
                        )
                        mapping[key] = base_idx
                    end
                    push!(
                        new_idxs,
                        SymIndex(base_idx.name, idx.space, idx.variance, UInt16(0)),
                    )
                else
                    push!(new_idxs, idx)
                end
            end
            push!(
                new_atoms,
                TensorAtom(
                    a.species,
                    a.name,
                    new_idxs;
                    custom_species=a.custom_species,
                    edge_id=a.edge_id,
                    mom1=a.mom1,
                    mom2=a.mom2,
                    symmetry=a.symmetry,
                ),
            )
        end
        new_fk = FactorKey(fk.cfields, fk.kernels, new_atoms, fk.mom_monomial)
        push!(raw, new_fk => c)
    end
    return WeightExpr(raw)
end

function _resolve_weight_large_n_dim(
    w::WeightExpr, dim::Union{Nothing,Symbol,Coeff}
)::Symbol
    if dim isa Symbol
        return dim
    elseif dim isa Coeff
        return _bare_dim_variable(dim, "dim argument")
    end
    vars = Symbol[]
    for (_, p) in w.terms
        for v in dim_variables(p)
            v in vars || push!(vars, v)
        end
    end
    stable_sort!(vars)
    isempty(vars) && return :N
    length(vars) == 1 || throw(
        ArgumentError(
            "multivariate WeightExpr with dimensions $vars requires an explicit `dim` keyword",
        ),
    )
    return only(vars)
end

function large_n_order(
    w::WeightExpr; dim::Union{Nothing,Symbol,Coeff}=nothing
)::Rational{Int}
    isempty(w.terms) && return Rational{Int}(typemin(Int32))
    sym = _resolve_weight_large_n_dim(w, dim)
    best = Rational{Int}(typemin(Int32))
    for (_, p) in w.terms
        o = large_n_order(p; dim=sym)
        o > best && (best = o)
    end
    return best
end

function _to_weight_rhs(v)::WeightExpr
    v isa WeightExpr && return v
    v isa QExpr && begin
        isempty(v.terms) && return zero(WeightExpr)
        length(v.terms) == 1 && isempty(v.terms[1].first.fields) || throw(
            ArgumentError("cannot substitute non-scalar QExpr $v into a WeightExpr")
        )
        return v.terms[1].second
    end
    return WeightExpr(v)
end

function _is_scalar_sub_rhs(v)::Bool
    return v isa Coeff || v isa Number || v isa SymbolicUtils.BasicSymbolic
end

function _validate_weight_sub_rule(lhs, rhs)::Bool
    if (
        lhs isa Coeff ||
        lhs isa Num ||
        lhs isa SymbolicUtils.BasicSymbolic ||
        lhs isa Symbol
    ) && _is_scalar_sub_rhs(rhs)
        return true
    elseif lhs isa CFieldAtom || lhs isa CFieldFamily || lhs isa Kernel
        return true
    end
    return false
end

function substitute(w::WeightExpr, rules::Pair...)::WeightExpr
    isempty(rules) && return w
    scalar_pairs = Pair{Any,Any}[]
    for (lhs, rhs) in rules
        if (
            lhs isa Coeff ||
            lhs isa Num ||
            lhs isa SymbolicUtils.BasicSymbolic ||
            lhs isa Symbol
        ) && _is_scalar_sub_rhs(rhs)
            push!(scalar_pairs, (lhs isa Symbol ? dim_var(lhs) : lhs) => rhs)
        elseif !_validate_weight_sub_rule(lhs, rhs)
            throw(
                ArgumentError(
                    "unsupported substitution rule `$(lhs) => $(rhs)` for WeightExpr"
                ),
            )
        end
    end
    acc = zero(WeightExpr)
    for (fk, c) in w.terms
        sc = isempty(scalar_pairs) ? c : SymbolicUtils.substitute(c, scalar_pairs...)
        iszero(sc) && continue
        term_acc = WeightExpr(sc)
        for cf in fk.cfields
            replaced = false
            for (lhs, rhs) in rules
                if lhs isa CFieldAtom && isequal(lhs, cf)
                    term_acc = term_acc * _to_weight_rhs(rhs)
                    replaced = true
                    break
                end
            end
            if !replaced
                for (lhs, rhs) in rules
                    if lhs isa CFieldFamily && isequal(lhs, cf.family)
                        val = _to_weight_rhs(rhs)
                        val = cf.orientation === Orientation.Barred ? conj(val) : val
                        term_acc = term_acc * val
                        replaced = true
                        break
                    end
                end
            end
            if !replaced
                term_acc = term_acc * WeightExpr(cf)
            end
        end
        if !isempty(fk.kernels) || !isempty(fk.tensors) || !isempty(fk.mom_monomial)
            new_kernels = KernelAtom[]
            for ka in fk.kernels
                k_rep = ka
                for (lhs, rhs) in rules
                    if lhs isa Kernel && lhs.name === ka.name
                        rhs isa Kernel || throw(
                            ArgumentError("kernel substitution requires Kernel on RHS")
                        )
                        if !lhs.retarded && rhs.retarded
                            throw(
                                ArgumentError(
                                    "cannot substitute static kernel $(lhs.name) with retarded dynamic kernel $(rhs.name); rebuild the action with `influence_action` so retarded/Keldysh components are generated",
                                ),
                            )
                        end
                        k_rep = KernelAtom(
                            rhs.name,
                            ka.args,
                            rhs.symmetric,
                            rhs.retarded,
                            ka.component,
                            ka.mom_args,
                        )
                        break
                    end
                end
                push!(new_kernels, k_rep)
            end
            rem_fk = FactorKey(EMPTY_CFIELDS, new_kernels, fk.tensors, fk.mom_monomial)
            term_acc = term_acc * WeightExpr(rem_fk)
        end
        acc = acc + term_acc
    end
    return acc
end

simplify(w::WeightExpr; rules=DEFAULT_TENSOR_RULES)::WeightExpr =
    canonicalize_indices(contract_tensors(w; rules))

function Base.show(io::IO, w::WeightExpr)
    if isempty(w.terms)
        write(io, "0")
        return nothing
    end
    for (idx, (fk, c)) in enumerate(w.terms)
        idx > 1 && write(io, " + ")
        if is_unit_factor_key(fk)
            show(io, c)
        else
            wrote = false
            if !isone(c)
                if c == -one(Coeff)
                    write(io, "-")
                elseif length(ExactScalars.terms(c)) > 1
                    write(io, "(")
                    show(io, c)
                    write(io, ")*")
                else
                    show(io, c)
                    write(io, "*")
                end
            end
            for k in fk.kernels
                wrote && write(io, "*")
                show(io, k)
                wrote = true
            end
            for t in fk.tensors
                wrote && write(io, "*")
                show(io, t)
                wrote = true
            end
            for cf in fk.cfields
                wrote && write(io, "*")
                show(io, cf)
                wrote = true
            end
        end
    end
    return nothing
end

# TermInterface v2 on WeightExpr
function TermInterface.iscall(w::WeightExpr)::Bool
    isempty(w.terms) && return false
    length(w.terms) > 1 && return true
    fk, c = w.terms[1]
    n_factors =
        (isone(c) ? 0 : 1) + length(fk.cfields) + length(fk.kernels) + length(fk.tensors)
    return n_factors > 1
end

function TermInterface.operation(w::WeightExpr)
    length(w.terms) > 1 && return (+)
    return (*)
end

function TermInterface.arguments(w::WeightExpr)
    if length(w.terms) > 1
        return WeightExpr[WeightExpr(Pair{FactorKey,Coeff}[pair]) for pair in w.terms]
    end
    fk, c = w.terms[1]
    out = Any[]
    !isone(c) && push!(out, c)
    for cf in fk.cfields
        push!(out, cf)
    end
    for k in fk.kernels
        push!(out, k)
    end
    for t in fk.tensors
        push!(out, t)
    end
    return out
end

function TermInterface.maketerm(::Type{WeightExpr}, f, args, metadata=nothing)
    return f(args...)
end

#########################
#  Universal AbstractWeightedSum{K} Protocol
#########################

"""
    AbstractWeightedSum{K}

Universal linear-combination protocol shared by [`QExpr`](@ref) (`K = FieldMonomial`) and
`DiagramExpr{Rep, Role}` (`K = DiagramKey{Rep}`).

Subtypes implement 2 internal methods:
- `weighted_pairs(x)` -> iterable of `K => WeightExpr` pairs
- `rebuild_sum(template, pairs::Vector{Pair{K, WeightExpr}})`

Every universal CAS verb (`sector`, `coeff`, `x[m]`, `collect_terms`, `filter_terms`,
`series`, `simplify`, `contract_tensors`, `canonicalize_indices`, `large_n_order`) is
defined once on `AbstractWeightedSum{K}`.
"""
abstract type AbstractWeightedSum{K} end

function sector(x::AbstractWeightedSum{K}, m; vars=nothing) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        sw = sector(w, m; vars)
        iszero(sw) || push!(out, k => sw)
    end
    return rebuild_sum(x, out)
end

function coeff(x::AbstractWeightedSum{K}, m; vars=nothing) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        cw = coeff(w, m; vars)
        iszero(cw) || push!(out, k => cw)
    end
    return rebuild_sum(x, out)
end

function Base.getindex(
    x::AbstractWeightedSum, m::Union{Coeff,Num,WeightExpr,ParameterMonomial}
)
    return sector(x, m)
end

function map_coefficients(f, x::AbstractWeightedSum{K}) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        nw = map_coefficients(f, w)
        iszero(nw) || push!(out, k => nw)
    end
    return rebuild_sum(x, out)
end

Base.firstindex(::AbstractWeightedSum) = 1
function Base.iterate(x::AbstractWeightedSum)
    ps = weighted_pairs(x)
    isempty(ps) && return nothing
    return (ps[1], (ps, 2))
end
function Base.iterate(::AbstractWeightedSum, state)
    ps, idx = state
    idx > length(ps) && return nothing
    return (ps[idx], (ps, idx + 1))
end

function Base.filter(pred, x::AbstractWeightedSum{K}) where {K}
    out = Pair{K,WeightExpr}[]
    for p in weighted_pairs(x)
        pred(p) && push!(out, p)
    end
    return rebuild_sum(x, out)
end

function Base.map(f, x::AbstractWeightedSum{K}) where {K}
    ps = weighted_pairs(x)
    isempty(ps) && return rebuild_sum(x, Pair{K,WeightExpr}[])
    mapped = [f(p) for p in ps]
    if all(v -> v isa Pair{K,WeightExpr}, mapped)
        out = Pair{K,WeightExpr}[v for v in mapped if !iszero(v.second)]
        return rebuild_sum(x, out)
    elseif all(v -> v isa typeof(x), mapped)
        acc = rebuild_sum(x, Pair{K,WeightExpr}[])
        for v in mapped
            acc = acc + v
        end
        return acc
    end
    return mapped
end

function filter_terms(pred, x::AbstractWeightedSum{K}) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        pred(k, w) && push!(out, k => w)
    end
    return rebuild_sum(x, out)
end

function collect_terms(x::AbstractWeightedSum{K}; by=nothing) where {K}
    if by === nothing
        return rebuild_sum(x, Pair{K,WeightExpr}[k => w for (k, w) in weighted_pairs(x)])
    end
    groups = Dict{Any,Vector{Pair{K,WeightExpr}}}()
    for (k, w) in weighted_pairs(x)
        for (fk, c) in w.terms
            gkey = by(k, fk, c)
            vec = get!(groups, gkey) do
                return Pair{K,WeightExpr}[]
            end
            push!(vec, k => WeightExpr(fk, c))
        end
    end
    return Dict(g => rebuild_sum(x, v) for (g, v) in groups)
end

function series(
    x::AbstractWeightedSum{K}, p, order::Union{Integer,UnitRange{<:Integer}}
) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        sw = series(w, p, order)
        iszero(sw) || push!(out, k => sw)
    end
    return rebuild_sum(x, out)
end

function contract_tensors(
    x::AbstractWeightedSum{K},
    contracted_in::Union{Nothing,AbstractVector{SymIndex},Set{SymIndex}}=nothing;
    rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES,
) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        cw = contract_tensors(w, contracted_in; rules)
        iszero(cw) || push!(out, k => cw)
    end
    return rebuild_sum(x, out)
end

function contract_dirac_traces(
    w::WeightExpr; rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES
)::WeightExpr
    return contract_tensors(w; rules=rules)
end

function contract_dirac_traces(
    x::AbstractWeightedSum{K}; rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES
) where {K}
    return contract_tensors(x; rules=rules)
end

function canonicalize_indices(x::AbstractWeightedSum{K}) where {K}
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        cw = canonicalize_indices(w)
        iszero(cw) || push!(out, k => cw)
    end
    return rebuild_sum(x, out)
end

function simplify(
    x::AbstractWeightedSum{K}; rules::Tuple{Vararg{AbstractTensorRule}}=DEFAULT_TENSOR_RULES
) where {K}
    return canonicalize_indices(contract_tensors(x; rules))
end

#########################
#  Curried `|>` Pipeline Combinators
#########################

struct ComponentSelector{C<:AbstractComponent}
    which::C
end
(sel::ComponentSelector)(x) = component(x, sel.which)

"""
    component(which)

Curried `|>` pipeline combinator returning `x -> component(x, which)` (e.g.
`Σ |> component(Retarded)`).
"""
component(which::ComponentArg) = ComponentSelector(as_component(which))

struct SectorSelector{M,V}
    mono::M
    vars::V
end
function (sel::SectorSelector)(x)
    return sel.vars === nothing ? sector(x, sel.mono) : sector(x, sel.mono; vars=sel.vars)
end

"""
    sector(mono; vars=nothing)

Curried `|>` pipeline combinator returning `x -> sector(x, mono; vars=vars)` (e.g. `C |> sector(g^2)`).
"""
sector(mono; vars=nothing) = SectorSelector(mono, vars)

struct MomentumShifter{R<:Tuple{Vararg{Pair}}}
    rules::R
end
(sh::MomentumShifter)(d) = foldl(shift_momentum, sh.rules; init=d)

"""
    shift_momentum(r1::Pair, rest::Pair...)

Curried `|>` pipeline combinator returning `d -> foldl(shift_momentum, (r1, rest...); init=d)`
(e.g. `Π |> shift_momentum(:l1 => :(l1 - q))`).
"""
shift_momentum(r1::Pair, rest::Pair...) = MomentumShifter((r1, rest...))

struct LargeNTruncator{O<:Union{Integer,Rational},D}
    min_power::O
    dim::D
end
(tr::LargeNTruncator)(x) = truncate_large_n(x, tr.min_power; dim=tr.dim)

"""
    truncate_large_n(min_power::Union{Integer,Rational}; dim=nothing)

Curried `|>` pipeline combinator returning `x -> truncate_large_n(x, min_power; dim=dim)`
(retaining all terms of order `>= min_power` in `dim`).
"""
function truncate_large_n(min_power::Union{Integer,Rational}; dim=nothing)
    return LargeNTruncator(min_power, dim)
end

function _resolve_weighted_sum_dim(
    x::AbstractWeightedSum, dim::Union{Nothing,Symbol,Coeff}
)::Symbol
    if dim isa Symbol
        return dim
    elseif dim isa Coeff
        return _bare_dim_variable(dim, "dim argument")
    end
    vars = Symbol[]
    for (_, w) in weighted_pairs(x)
        for (_, p) in w.terms
            for v in dim_variables(p)
                v in vars || push!(vars, v)
            end
        end
    end
    stable_sort!(vars)
    isempty(vars) && return :N
    length(vars) == 1 || throw(
        ArgumentError(
            "multivariate expression with dimensions $vars requires an explicit `dim` keyword",
        ),
    )
    return only(vars)
end

function large_n_order(
    x::AbstractWeightedSum; dim::Union{Nothing,Symbol,Coeff}=nothing
)::Rational{Int}
    best = Rational{Int}(typemin(Int32))
    has_any = false
    for _ in weighted_pairs(x)
        has_any = true
        break
    end
    has_any || return best
    sym = _resolve_weighted_sum_dim(x, dim)
    for (_, w) in weighted_pairs(x)
        o = large_n_order(w; dim=sym)
        o > best && (best = o)
    end
    return best
end

function truncate_large_n(
    w::WeightExpr,
    max_order::Union{Integer,Rational};
    dim::Union{Nothing,Symbol,Coeff}=nothing,
)::WeightExpr
    sym = if dim isa Symbol
        dim
    elseif dim isa Coeff
        _bare_dim_variable(dim, "dim argument")
    else
        vars = Symbol[]
        for (_, p) in w.terms
            for v in dim_variables(p)
                v in vars || push!(vars, v)
            end
        end
        if isempty(vars)
            :N
        elseif length(vars) == 1
            only(vars)
        else
            throw(
                ArgumentError(
                    "multivariate WeightExpr with dimensions $(stable_sort!(vars)) requires an explicit `dim` keyword",
                ),
            )
        end
    end
    out = Pair{FactorKey,Coeff}[]
    for (fk, p) in w.terms
        tp = truncate_large_n(p, max_order; dim=sym)
        iszero(tp) || push!(out, fk => tp)
    end
    return WeightExpr(out)
end

function truncate_large_n(
    x::AbstractWeightedSum{K},
    max_order::Union{Integer,Rational};
    dim::Union{Nothing,Symbol,Coeff}=nothing,
) where {K}
    sym = _resolve_weighted_sum_dim(x, dim)
    out = Pair{K,WeightExpr}[]
    for (k, w) in weighted_pairs(x)
        tw = truncate_large_n(w, max_order; dim=sym)
        iszero(tw) || push!(out, k => tw)
    end
    return rebuild_sum(x, out)
end
