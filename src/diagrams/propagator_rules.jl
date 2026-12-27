# Composable `PropagatorRule` open protocol, non-diagonal `EdgeTensor` emission,
# and explicit propagator handles `G`, `G0`, `F`, `Fbar` for functional calculus (`δ`).

#########################
#  Open AbstractPropagatorRule Protocol
#########################

"""
    AbstractPropagatorRule

Open protocol governing which pairs of fields can contract, what `PropagatorLineSpec`
their propagator edge receives, and what index tensor (diagonal `Delta` vs non-diagonal
`EdgeTensor`) accompanies the edge.

Custom subtypes implement:
- `can_contract(rule, f1::FieldSpec, f2::FieldSpec)::Bool`
- `propagator_spec(rule, f1::FieldSpec, f2::FieldSpec, contour::AbstractContour, basis::AbstractContourBasis)::PropagatorLineSpec`
- `edge_index_tensor(rule, f1::FieldSpec, f2::FieldSpec, idx1::Vector{SymIndex}, idx2::Vector{SymIndex}, edge_id::UInt16)::Vector{TensorAtom}`
"""
abstract type AbstractPropagatorRule end

#########################
#  PropagatorRule
#########################

"""
    PropagatorRule(; anomalous=false, matrix=false, mixing=false,
                     anomalous_pairs=(), matrix_families=(), bare_action=nothing)

Composable, concrete propagator-contraction rule supporting:
- Normal Keldysh / contour propagators (default)
- Anomalous propagators (`anomalous=true` for BEC `⟨ψψ⟩`, or `anomalous_pairs=[(ψ_up, ψ_dn)]`
  for spin-singlet BCS!)
- Matrix / non-diagonal propagators (`matrix=true` or `matrix_families=[ψ]` for Dirac spinor,
  multi-band, spin-orbit, or gauge propagators emitting `EdgeTensor` instead of `Delta`)
- Cross-family mixing propagators (`mixing=true`)
- Optional `bare_action` `S0::QExpr` metadata
"""
struct PropagatorRule <: AbstractPropagatorRule
    anomalous::Bool
    matrix::Bool
    mixing::Bool
    anomalous_pairs::Vector{Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}}
    matrix_families::Vector{FieldFamily{Mixed}}
    bare_action::QExpr
end

function _normalize_family_pair(p)::Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}
    a, b = p
    fa = promote_family(Mixed, a isa FieldFamily ? a : field_family(a))
    fb = promote_family(Mixed, b isa FieldFamily ? b : field_family(b))
    return isless(fa, fb) ? (fa, fb) : (fb, fa)
end

function PropagatorRule(;
    anomalous::Bool=false,
    matrix::Bool=false,
    mixing::Bool=false,
    anomalous_pairs=(),
    matrix_families=(),
    bare_action::Union{Nothing,QExpr}=nothing,
)
    ap = Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}[
        _normalize_family_pair(p) for p in anomalous_pairs
    ]
    mf = FieldFamily{Mixed}[
        promote_family(Mixed, f isa FieldFamily ? f : field_family(f)) for
        f in matrix_families
    ]
    ba = bare_action === nothing ? zero(QExpr) : bare_action
    return PropagatorRule(anomalous, matrix, mixing, ap, mf, ba)
end

DefaultPropagatorRule() = PropagatorRule()
function AnomalousPropagatorRule(; anomalous_pairs=())
    return PropagatorRule(; anomalous=isempty(anomalous_pairs), anomalous_pairs)
end
function MatrixPropagatorRule(families...)
    return PropagatorRule(; matrix=isempty(families), matrix_families=collect(families))
end
MixingPropagatorRule() = PropagatorRule(; mixing=true)
BareCorrelator(S0::QExpr) = PropagatorRule(; bare_action=S0)

function Base.:|(a::PropagatorRule, b::PropagatorRule)::PropagatorRule
    ap = copy(a.anomalous_pairs)
    for p in b.anomalous_pairs
        p in ap || push!(ap, p)
    end
    mf = copy(a.matrix_families)
    for f in b.matrix_families
        f in mf || push!(mf, f)
    end
    ba = isempty(b.bare_action) ? a.bare_action : b.bare_action
    return PropagatorRule(
        a.anomalous || b.anomalous, a.matrix || b.matrix, a.mixing || b.mixing, ap, mf, ba
    )
end

function _is_anomalous_pair(
    rule::PropagatorRule, f1::FieldFamily{Mixed}, f2::FieldFamily{Mixed}
)::Bool
    rule.anomalous && isequal(f1, f2) && return true
    pair = isless(f1, f2) ? (f1, f2) : (f2, f1)
    return pair in rule.anomalous_pairs
end

function _is_matrix_family(rule::PropagatorRule, f::FieldFamily{Mixed})::Bool
    rule.matrix && return true
    return f in rule.matrix_families
end

function can_contract(rule::PropagatorRule, f1::FieldSpec, f2::FieldSpec)::Bool
    # Must match exchange statistics (no boson-fermion contraction)
    f1.family.stats === f2.family.stats || return false
    # Quenched disorder only contracts with quenched disorder
    (f1.family.kind === FieldKindTag.QuenchedDisorder) ==
    (f2.family.kind === FieldKindTag.QuenchedDisorder) || return false

    same_fam = isequal(f1.family, f2.family)
    if f1.family.self_conjugate && f2.family.self_conjugate
        return same_fam || rule.mixing
    end
    if same_fam
        # Normal contraction: opposite orientations (Unbarred with Barred)
        f1.orientation !== f2.orientation && return true
        # Anomalous contraction: same orientation (Unbarred-Unbarred or Barred-Barred)
        return _is_anomalous_pair(rule, f1.family, f2.family)
    else
        # Cross-family anomalous (e.g. BCS spin-singlet ⟨ψ_up ψ_dn⟩)
        if f1.orientation === f2.orientation &&
            _is_anomalous_pair(rule, f1.family, f2.family)
            return true
        end
        # Cross-family mixing (opposite orientations)
        return rule.mixing && f1.orientation !== f2.orientation
    end
end

function _classify_keldysh_component(
    b1::BranchId, b2::BranchId, contour::AbstractContour, basis::AbstractContourBasis
)::Tuple{Symbol,CausalDirection.T,Bool}
    if b1.kind === BranchKind.Rotated && b2.kind === BranchKind.Rotated
        if b1.fold == b2.fold
            s1, s2 = b1.slot, b2.slot
            if s1 == Int8(2) && s2 == Int8(1)
                return (:R, CausalDirection.Forward, false)
            elseif s1 == Int8(1) && s2 == Int8(2)
                return (:A, CausalDirection.Backward, false)
            elseif s1 == Int8(2) && s2 == Int8(2)
                return (:K, CausalDirection.NonCausal, true)
            else
                return (:formal, CausalDirection.NonCausal, true)
            end
        end
    elseif b1.kind === BranchKind.Imaginary && b2.kind === BranchKind.Imaginary
        return (:M, CausalDirection.NonCausal, false)
    elseif b1.kind === BranchKind.Imaginary || b2.kind === BranchKind.Imaginary
        comp = b1.kind === BranchKind.Imaginary ? :lm : :rm
        return (comp, CausalDirection.NonCausal, false)
    elseif b1.kind === BranchKind.Contour && b2.kind === BranchKind.Contour
        ord = contour_order(contour, b1, b2)
        if b1.fold == b2.fold
            if b1.slot == Int8(1) && b2.slot == Int8(1)
                return (:T, CausalDirection.NonCausal, false)
            elseif b1.slot == Int8(-1) && b2.slot == Int8(-1)
                return (:Ttilde, CausalDirection.NonCausal, false)
            elseif b1.slot == Int8(1) && b2.slot == Int8(-1)
                return (:lesser, CausalDirection.NonCausal, false)
            else
                return (:greater, CausalDirection.NonCausal, false)
            end
        else
            lbl = Symbol(
                :G_f,
                Int(b1.fold),
                b1.slot > 0 ? :p : :m,
                :_f,
                Int(b2.fold),
                b2.slot > 0 ? :p : :m,
            )
            causal = if ord == 0
                CausalDirection.NonCausal
            elseif ord < 0
                CausalDirection.Forward
            else
                CausalDirection.Backward
            end
            return (lbl, causal, false)
        end
    end
    return (:G, CausalDirection.NonCausal, false)
end

function propagator_spec(
    rule::PropagatorRule,
    f1::FieldSpec,
    f2::FieldSpec,
    contour::AbstractContour,
    basis::AbstractContourBasis;
    role::LineRole.T=LineRole.Bare,
)::PropagatorLineSpec
    is_static = f1.family.kind === FieldKindTag.QuenchedDisorder
    if is_static
        return PropagatorLineSpec(
            :D_imp,
            LineRole.Disorder,
            :static,
            CausalDirection.NonCausal,
            true,
            !_is_matrix_family(rule, f1.family),
            true,
        )
    end
    is_anomalous =
        !(f1.family.self_conjugate && f2.family.self_conjugate) &&
        f1.orientation === f2.orientation
    comp, causal, is_sym = _classify_keldysh_component(f1.branch, f2.branch, contour, basis)
    base_name = if is_anomalous
        if f1.orientation === Orientation.Unbarred
            role === LineRole.Full ? :F : :F0
        else
            role === LineRole.Full ? :Fbar : :F0bar
        end
    else
        if f1.family.stats === FieldStatistics.Fermionic
            role === LineRole.Full ? :G : :G0
        else
            role === LineRole.Full ? :G : :G0
        end
    end
    is_diag = !_is_matrix_family(rule, f1.family) && !_is_matrix_family(rule, f2.family)
    return PropagatorLineSpec(base_name, role, comp, causal, is_sym, is_diag, false)
end

"""
    edge_index_tensor(rule, f1, f2, idx1, idx2, edge_id) -> Vector{TensorAtom}

Emit index tensors associated with a contracted propagator edge:
- Diagonal families: Kronecker `Delta(i1, i2)` (or `Metric` for Lorentz indices)
- Non-diagonal matrix families (`MatrixPropagatorRule`): `TensorAtom(:edge_prop, ...)`
  so spinor/band/Lorentz matrix chains stay uncontracted and ordered along the loop!
"""
function edge_index_tensor(
    rule::PropagatorRule,
    f1::FieldSpec,
    f2::FieldSpec,
    idx1::Vector{SymIndex},
    idx2::Vector{SymIndex},
    edge_id::UInt16,
)::Vector{TensorAtom}
    isempty(idx1) && isempty(idx2) && return TensorAtom[]
    length(idx1) == length(idx2) || throw(
        ArgumentError(
            "contracted field endpoints have mismatched index ranks: $(length(idx1)) vs $(length(idx2))",
        ),
    )
    is_mat = _is_matrix_family(rule, f1.family) || _is_matrix_family(rule, f2.family)
    out = TensorAtom[]
    for k in eachindex(idx1)
        i1, i2 = idx1[k], idx2[k]
        if is_mat || i1.space.kind === MetricKind.Minkowski
            # Non-diagonal matrix propagator tensor S_0(edge_id)_{i1, i2}
            push!(
                out,
                TensorAtom(
                    :edge_prop,
                    :G_mat,
                    SymIndex[i1, i2];
                    edge_id=edge_id,
                    symmetry=TENSOR_SYM_NONE,
                ),
            )
        else
            # Diagonal Kronecker Delta connecting endpoint indices
            push!(out, to_tensor_atom(Delta(i1, i2)))
        end
    end
    return out
end

#########################
#  Propagator Handles for Functional Calculus (`G`, `G0`, `F`, `Fbar`)
#########################

"""Kind of propagator handle passed to `δ(Γ₂, handle)` or `dyson_resum(handle, Σ)`."""
@enumx HandleKind::UInt8 begin
    Normal = 0
    BareNormal = 1
    Anomalous = 2
    AnomalousBar = 3
end

"""
    PropagatorHandle(kind, family1, family2)

Explicit propagator target for functional differentiation `δ(Γ₂, G(ψ))`, `δ(Γ₂, F(ψ))`,
`δ(Γ₂, F(ψ_up, ψ_dn))`, `δ(Γ₂, Fbar(ψ))`, and resummation `dyson_resum(G0(χ), Ω)`.
"""
struct PropagatorHandle
    kind::HandleKind.T
    family1::FieldFamily{Mixed}
    family2::FieldFamily{Mixed}
end

function _to_mixed_fam(x)::FieldFamily{Mixed}
    x isa FieldFamily && return promote_family(Mixed, x)
    x isa Field && return promote_family(Mixed, field_family(x))
    x isa FieldAtom && return FieldFamily{Mixed}(
        x.name, x.family_indices, x.stats, x.real, Int(x.charge), x.kind
    )
    return throw(
        ArgumentError(
            "expected FieldFamily or field in propagator handle, got $(typeof(x))"
        ),
    )
end

G(f) = (m=_to_mixed_fam(f); PropagatorHandle(HandleKind.Normal, m, m))
G(f1, f2) = PropagatorHandle(HandleKind.Normal, _to_mixed_fam(f1), _to_mixed_fam(f2))
G0(f) = (m=_to_mixed_fam(f); PropagatorHandle(HandleKind.BareNormal, m, m))
G0(f1, f2) = PropagatorHandle(HandleKind.BareNormal, _to_mixed_fam(f1), _to_mixed_fam(f2))
F(f) = (m=_to_mixed_fam(f); PropagatorHandle(HandleKind.Anomalous, m, m))
F(f1, f2) = PropagatorHandle(HandleKind.Anomalous, _to_mixed_fam(f1), _to_mixed_fam(f2))
Fbar(f) = (m=_to_mixed_fam(f); PropagatorHandle(HandleKind.AnomalousBar, m, m))
function Fbar(f1, f2)
    return PropagatorHandle(HandleKind.AnomalousBar, _to_mixed_fam(f1), _to_mixed_fam(f2))
end

function Base.isequal(a::PropagatorHandle, b::PropagatorHandle)::Bool
    return a.kind === b.kind &&
           isequal(a.family1, b.family1) &&
           isequal(a.family2, b.family2)
end
Base.:(==)(a::PropagatorHandle, b::PropagatorHandle) = isequal(a, b)
function Base.hash(x::PropagatorHandle, h::UInt)
    return hash(PropagatorHandle, hash(x.family2, hash(x.family1, hash(x.kind, h))))
end

function _edge_matches_handle(e::PropagatorEdge, h::PropagatorHandle)::Bool
    e.spec.role === LineRole.Kernel && return false
    e.spec.role === LineRole.Disorder && return false
    f1, f2 = e.src_field.family, e.dst_field.family
    o1, o2 = e.src_field.orientation, e.dst_field.orientation
    if h.kind === HandleKind.Normal || h.kind === HandleKind.BareNormal
        if h.family1.self_conjugate && h.family2.self_conjugate
            return isequal(f1, h.family1) && isequal(f2, h.family2)
        end
        return (o1 !== o2) && (
            (isequal(f1, h.family1) && isequal(f2, h.family2)) ||
            (isequal(f1, h.family2) && isequal(f2, h.family1))
        )
    elseif h.kind === HandleKind.Anomalous
        return o1 === Orientation.Unbarred &&
               o2 === Orientation.Unbarred &&
               (
                   (isequal(f1, h.family1) && isequal(f2, h.family2)) ||
                   (isequal(f1, h.family2) && isequal(f2, h.family1))
               )
    else # AnomalousBar
        return o1 === Orientation.Barred &&
               o2 === Orientation.Barred &&
               (
                   (isequal(f1, h.family1) && isequal(f2, h.family2)) ||
                   (isequal(f1, h.family2) && isequal(f2, h.family1))
               )
    end
end
