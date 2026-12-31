# Composable `PropagatorRule` open protocol, non-diagonal `EdgeTensor` emission,
# and explicit lines `G`, `G0`, `F`, `Fbar` for functional calculus (`δ`).

#########################
#  Open AbstractPropagatorRule Protocol
#########################

"""
    AbstractPropagatorRule

Open protocol governing which field pairs contract, what [`PropagatorLineSpec`](@ref) each
edge receives, and what index tensor accompanies the edge.

Custom subtypes implement:
- `can_contract(rule, f1::FieldSpec, f2::FieldSpec)::Bool`
- `propagator_spec(rule, f1::FieldSpec, f2::FieldSpec, contour::AbstractContour, basis::AbstractContourBasis)::PropagatorLineSpec`
  (constructing `PropagatorLineSpec(name, role, component, ...)` with any [`AbstractComponent`](@ref) such as `Retarded`, `Advanced`, `Keldysh`, or `Formal`)
- `edge_index_tensor(rule, f1::FieldSpec, f2::FieldSpec, idx1::Vector{SymIndex}, idx2::Vector{SymIndex}, edge_id::UInt16)`
  returning a vector of [`AbstractTensor`](@ref) (such as `Delta(idx1[r], idx2[r])`) or [`TensorAtom`](@ref)
"""
abstract type AbstractPropagatorRule end

#########################
#  PropagatorRule
#########################

"""A field family together with whether it is barred. Real fields are never barred."""
const BarredFamily = Tuple{FieldFamily{Mixed},Bool}

"""
    PropagatorRule(; anomalous=false, matrix=false, mixing=false,
                     anomalous_pairs=(), matrix_families=(), coupled=())

Composable, concrete propagator-contraction rule for Wick contractions.

Supports:
- Normal Keldysh / contour propagators (default)
- Anomalous propagators (`anomalous=true` for BEC `⟨ψψ⟩`, or `anomalous_pairs=[(ψ_up, ψ_dn)]`
  for spin-singlet BCS)
- Matrix / non-diagonal propagators (`matrix=true` or `matrix_families=[ψ]` for Dirac spinor,
  multi-band, spin-orbit, or gauge propagators)
- Cross-family mixing propagators (`mixing=true`)
- Lines that a quadratic action allows (`coupled`), see [`contraction_rule`](@ref)
"""
struct PropagatorRule <: AbstractPropagatorRule
    anomalous::Bool
    matrix::Bool
    mixing::Bool
    anomalous_pairs::Vector{Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}}
    matrix_families::Vector{FieldFamily{Mixed}}
    coupled::Vector{Vector{BarredFamily}}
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
    spin_singlet=nothing,
    matrix_families=(),
    coupled::Vector{Vector{BarredFamily}}=Vector{BarredFamily}[],
)
    ap = Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}[
        _normalize_family_pair(p) for p in anomalous_pairs
    ]
    if spin_singlet !== nothing
        p = _normalize_family_pair(spin_singlet)
        p in ap || push!(ap, p)
    end
    mf = FieldFamily{Mixed}[
        promote_family(Mixed, f isa FieldFamily ? f : field_family(f)) for
        f in matrix_families
    ]
    return PropagatorRule(anomalous, matrix, mixing, ap, mf, coupled)
end

"""
    MatrixPropagatorRule(families...) -> PropagatorRule

Construct a [`PropagatorRule`](@ref) enabling non-diagonal matrix-valued propagators
(preserving endpoint index structure rather than collapsing to Kronecker deltas) for the
specified `families` (or all families if none are given).
"""
function MatrixPropagatorRule(families...)
    return PropagatorRule(; matrix=isempty(families), matrix_families=collect(families))
end

"""
    contraction_rule(S::Action) -> PropagatorRule

The lines that `S₀` and the `pairing` of the action allow. A term `X Y` of `S₀` makes `X`
transform like the conjugate of `Y`. The line ``⟨X Y⟩`` exists if and only if `X` transforms
like the conjugate of `Y`: `āb` gives a line from `a` to `b`, `ψψ` gives anomalous lines.
"""
function contraction_rule(S::Action)::PropagatorRule
    classes = Vector{BarredFamily}[]
    for (mono, _) in S.S0.terms
        length(mono) == 2 || continue
        x, y = barred_family.(mono.fields)
        join_classes!(classes, x, conjugate(y))
        join_classes!(classes, conjugate(x), y)
    end
    for (f, g) in S.pairing
        join_classes!(classes, (f, false), conjugate((g, false)))
        join_classes!(classes, conjugate((f, false)), (g, false))
    end
    return PropagatorRule(; coupled=classes)
end

function barred_family(a::FieldAtom)::BarredFamily
    family = _to_mixed_fam(a)
    return (family, !family.self_conjugate && a.orientation === Orientation.Barred)
end
function barred_family(f::FieldSpec)::BarredFamily
    return (f.family, !f.family.self_conjugate && f.orientation === Orientation.Barred)
end
conjugate((f, barred)::BarredFamily)::BarredFamily = (f, !f.self_conjugate && !barred)

function join_classes!(
    classes::Vector{Vector{BarredFamily}}, x::BarredFamily, y::BarredFamily
)
    x == y && return classes
    i = findfirst(c -> x in c, classes)
    j = findfirst(c -> y in c, classes)
    if i === nothing && j === nothing
        push!(classes, BarredFamily[x, y])
    elseif i === nothing
        push!(classes[j], x)
    elseif j === nothing
        push!(classes[i], y)
    elseif i != j
        append!(classes[i], classes[j])
        deleteat!(classes, j)
    end
    return classes
end

function is_coupled(rule::PropagatorRule, f1::FieldSpec, f2::FieldSpec)::Bool
    x, y = barred_family(f1), conjugate(barred_family(f2))
    return any(c -> x in c && y in c, rule.coupled)
end

function Base.isequal(a::PropagatorRule, b::PropagatorRule)::Bool
    return a.anomalous == b.anomalous &&
           a.matrix == b.matrix &&
           a.mixing == b.mixing &&
           isequal(a.anomalous_pairs, b.anomalous_pairs) &&
           isequal(a.matrix_families, b.matrix_families) &&
           isequal(a.coupled, b.coupled)
end
Base.:(==)(a::PropagatorRule, b::PropagatorRule) = isequal(a, b)
function Base.hash(r::PropagatorRule, h::UInt)
    h = hash(PropagatorRule, h)
    h = hash(r.anomalous, h)
    h = hash(r.matrix, h)
    h = hash(r.mixing, h)
    h = hash(r.anomalous_pairs, h)
    h = hash(r.matrix_families, h)
    return hash(r.coupled, h)
end

function Base.:|(a::PropagatorRule, b::PropagatorRule)::PropagatorRule
    ap = copy(a.anomalous_pairs)
    for p in b.anomalous_pairs
        p in ap || push!(ap, p)
    end
    mf = copy(a.matrix_families)
    for f in b.matrix_families
        f in mf || push!(mf, f)
    end
    return PropagatorRule(
        a.anomalous || b.anomalous,
        a.matrix || b.matrix,
        a.mixing || b.mixing,
        ap,
        mf,
        vcat(a.coupled, b.coupled),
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
    # Static disorder only contracts with static disorder, and is purely classical
    # (V_imp^+ = V_imp^- => V_imp^q ≡ 0, so D^R = D^A = 0).
    is_dis1 = causal_structure(f1.family) isa StaticDisorderCausal
    is_dis2 = causal_structure(f2.family) isa StaticDisorderCausal
    is_dis1 == is_dis2 || return false
    if is_dis1
        if f1.branch.kind === BranchKind.Rotated && f1.branch.slot != Int8(2)
            return false
        end
        if f2.branch.kind === BranchKind.Rotated && f2.branch.slot != Int8(2)
            return false
        end
        return isequal(f1.family, f2.family)
    end

    is_coupled(rule, f1, f2) && return true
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
    f1::FieldSpec, f2::FieldSpec, contour::AbstractContour, basis::AbstractContourBasis
)::Tuple{PropagatorComponent.T,CausalDirection.T,Bool,Tuple{Int16,Int16}}
    b1, b2 = f1.branch, f2.branch
    is_fermion = f1.family.stats === FieldStatistics.Fermionic
    is_real = f1.family.self_conjugate && f2.family.self_conjugate
    if b1.kind === BranchKind.Rotated && b2.kind === BranchKind.Rotated
        if b1.fold == b2.fold
            s1, s2 = b1.slot, b2.slot
            if !is_fermion
                # Bosonic RAK: slot 1 = q, slot 2 = c.
                # Only self-conjugate bosons have symmetric G^K(x,y) = G^K(y,x);
                # complex bosons carry U(1) arrow src(Unbarred) -> dst(Barred).
                if s1 == Int8(2) && s2 == Int8(1)
                    return (
                        PropagatorComponent.Retarded,
                        CausalDirection.Forward,
                        false,
                        ZERO_FOLD_PAIR,
                    )
                elseif s1 == Int8(1) && s2 == Int8(2)
                    return (
                        PropagatorComponent.Advanced,
                        CausalDirection.Backward,
                        false,
                        ZERO_FOLD_PAIR,
                    )
                elseif s1 == Int8(2) && s2 == Int8(2)
                    return (
                        PropagatorComponent.Keldysh,
                        CausalDirection.NonCausal,
                        is_real,
                        ZERO_FOLD_PAIR,
                    )
                else
                    return (
                        PropagatorComponent.Formal,
                        CausalDirection.NonCausal,
                        is_real,
                        ZERO_FOLD_PAIR,
                    )
                end
            elseif is_real || _is_majorana_basis(basis)
                # Majorana RAK: (1,1)=K, (1,2)=R, (2,1)=A, (2,2)=formal.
                # Antisymmetric Grassmann G^K(y,x) = -G^K(x,y), so is_symmetric = false!
                if s1 == Int8(1) && s2 == Int8(2)
                    return (
                        PropagatorComponent.Retarded,
                        CausalDirection.Forward,
                        false,
                        ZERO_FOLD_PAIR,
                    )
                elseif s1 == Int8(2) && s2 == Int8(1)
                    return (
                        PropagatorComponent.Advanced,
                        CausalDirection.Backward,
                        false,
                        ZERO_FOLD_PAIR,
                    )
                elseif s1 == Int8(1) && s2 == Int8(1)
                    return (
                        PropagatorComponent.Keldysh,
                        CausalDirection.NonCausal,
                        false,
                        ZERO_FOLD_PAIR,
                    )
                else
                    return (
                        PropagatorComponent.Formal,
                        CausalDirection.NonCausal,
                        false,
                        ZERO_FOLD_PAIR,
                    )
                end
            else
                # Larkin-Ovchinnikov complex fermions:
                # Normal ⟨ψ ψ̄⟩ (Unbarred, Barred): (1,1)=R, (1,2)=K, (2,2)=A, (2,1)=formal.
                # Anomalous F = ⟨ψ ψ⟩ (Unbarred, Unbarred): (1,2)=R, (2,1)=A, (1,1)=K, (2,2)=formal.
                # Anomalous Fbar = ⟨ψ̄ ψ̄⟩ (Barred, Barred): (2,1)=R, (1,2)=A, (2,2)=K, (1,1)=formal.
                if f1.orientation === f2.orientation
                    if f1.orientation === Orientation.Unbarred
                        if s1 == Int8(1) && s2 == Int8(2)
                            return (
                                PropagatorComponent.Retarded,
                                CausalDirection.Forward,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        elseif s1 == Int8(2) && s2 == Int8(1)
                            return (
                                PropagatorComponent.Advanced,
                                CausalDirection.Backward,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        elseif s1 == Int8(1) && s2 == Int8(1)
                            return (
                                PropagatorComponent.Keldysh,
                                CausalDirection.NonCausal,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        else
                            return (
                                PropagatorComponent.Formal,
                                CausalDirection.NonCausal,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        end
                    else
                        if s1 == Int8(2) && s2 == Int8(1)
                            return (
                                PropagatorComponent.Retarded,
                                CausalDirection.Forward,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        elseif s1 == Int8(1) && s2 == Int8(2)
                            return (
                                PropagatorComponent.Advanced,
                                CausalDirection.Backward,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        elseif s1 == Int8(2) && s2 == Int8(2)
                            return (
                                PropagatorComponent.Keldysh,
                                CausalDirection.NonCausal,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        else
                            return (
                                PropagatorComponent.Formal,
                                CausalDirection.NonCausal,
                                false,
                                ZERO_FOLD_PAIR,
                            )
                        end
                    end
                else
                    if s1 == Int8(1) && s2 == Int8(1)
                        return (
                            PropagatorComponent.Retarded,
                            CausalDirection.Forward,
                            false,
                            ZERO_FOLD_PAIR,
                        )
                    elseif s1 == Int8(1) && s2 == Int8(2)
                        return (
                            PropagatorComponent.Keldysh,
                            CausalDirection.NonCausal,
                            false,
                            ZERO_FOLD_PAIR,
                        )
                    elseif s1 == Int8(2) && s2 == Int8(2)
                        return (
                            PropagatorComponent.Advanced,
                            CausalDirection.Backward,
                            false,
                            ZERO_FOLD_PAIR,
                        )
                    else
                        return (
                            PropagatorComponent.Formal,
                            CausalDirection.NonCausal,
                            false,
                            ZERO_FOLD_PAIR,
                        )
                    end
                end
            end
        else
            # Algebraic inter-fold RAK causal pruning on multi-fold (OTOC) contours:
            # Since fold f1 != f2 is strictly ordered along the contour independently of the
            # local (+/-) branch signs within each fold, every inter-fold contraction
            # involving a quantum (`q`) component cancels identically (leaving only the
            # classical-classical Wightman propagator `W_f{f1}_f{f2}`).
            s1, s2 = b1.slot, b2.slot
            is_cl_cl = if !is_fermion
                s1 == Int8(2) && s2 == Int8(2)
            elseif is_real || _is_majorana_basis(basis)
                s1 == Int8(1) && s2 == Int8(1)
            elseif f1.orientation === f2.orientation
                if f1.orientation === Orientation.Unbarred
                    s1 == Int8(1) && s2 == Int8(1)
                else
                    s1 == Int8(2) && s2 == Int8(2)
                end
            else
                if f1.orientation === Orientation.Unbarred
                    (s1 == Int8(1) && s2 == Int8(2))
                else
                    (s1 == Int8(2) && s2 == Int8(1))
                end
            end
            if is_cl_cl
                return (
                    PropagatorComponent.Wightman,
                    CausalDirection.NonCausal,
                    false,
                    (b1.fold, b2.fold),
                )
            else
                return (
                    PropagatorComponent.Formal,
                    CausalDirection.NonCausal,
                    false,
                    ZERO_FOLD_PAIR,
                )
            end
        end
    elseif b1.kind === BranchKind.Imaginary && b2.kind === BranchKind.Imaginary
        return (
            PropagatorComponent.Matsubara, CausalDirection.NonCausal, false, ZERO_FOLD_PAIR
        )
    elseif b1.kind === BranchKind.Imaginary || b2.kind === BranchKind.Imaginary
        comp = if b1.kind === BranchKind.Imaginary
            PropagatorComponent.LeftMixing
        else
            PropagatorComponent.RightMixing
        end
        return (comp, CausalDirection.NonCausal, false, ZERO_FOLD_PAIR)
    elseif b1.kind === BranchKind.Contour && b2.kind === BranchKind.Contour
        if b1.fold == b2.fold
            if b1.slot == Int8(1) && b2.slot == Int8(1)
                return (
                    PropagatorComponent.TimeOrdered,
                    CausalDirection.NonCausal,
                    is_real && !is_fermion,
                    ZERO_FOLD_PAIR,
                )
            elseif b1.slot == Int8(-1) && b2.slot == Int8(-1)
                return (
                    PropagatorComponent.AntiTimeOrdered,
                    CausalDirection.NonCausal,
                    is_real && !is_fermion,
                    ZERO_FOLD_PAIR,
                )
            elseif b1.slot == Int8(1) && b2.slot == Int8(-1)
                return (
                    PropagatorComponent.Lesser,
                    CausalDirection.NonCausal,
                    false,
                    ZERO_FOLD_PAIR,
                )
            else
                return (
                    PropagatorComponent.Greater,
                    CausalDirection.NonCausal,
                    false,
                    ZERO_FOLD_PAIR,
                )
            end
        else
            # Inter-fold contour propagators (e.g. OTOC) are Wightman functions:
            # non-zero for both t1 > t2 and t1 < t2, so strictly NonCausal.
            sf1 = b1.slot > 0 ? b1.fold : -b1.fold
            sf2 = b2.slot > 0 ? b2.fold : -b2.fold
            return (
                PropagatorComponent.InterfoldContour,
                CausalDirection.NonCausal,
                false,
                (sf1, sf2),
            )
        end
    end
    return (PropagatorComponent.Generic, CausalDirection.NonCausal, false, ZERO_FOLD_PAIR)
end

"""
    propagator_spec(rule::AbstractPropagatorRule, f1, f2, contour, basis; role=LineRole.Bare)
    propagator_spec(rule::AbstractPropagatorRule, f1, f2, contour, basis, role)

Return the [`PropagatorLineSpec`](@ref) describing the contraction of `f1` and `f2` under
`rule` on `contour` in `basis`.

Extend the 5-argument + keyword `role` method for custom subtypes of
[`AbstractPropagatorRule`](@ref).
"""
function propagator_spec(
    rule::AbstractPropagatorRule,
    f1::FieldSpec,
    f2::FieldSpec,
    contour::AbstractContour,
    basis::AbstractContourBasis,
    role::LineRole.T,
)::PropagatorLineSpec
    return propagator_spec(rule, f1, f2, contour, basis; role=role)
end

function propagator_spec(
    rule::PropagatorRule,
    f1::FieldSpec,
    f2::FieldSpec,
    contour::AbstractContour,
    basis::AbstractContourBasis;
    role::LineRole.T=LineRole.Bare,
)::PropagatorLineSpec
    is_static = causal_structure(f1.family) isa StaticDisorderCausal
    if is_static
        return PropagatorLineSpec(
            :D_imp,
            LineRole.Disorder,
            PropagatorComponent.Static,
            CausalDirection.NonCausal,
            !is_fermionic(f1.family),
            !_is_matrix_family(rule, f1.family),
            true,
        )
    end
    is_anomalous =
        !(f1.family.self_conjugate && f2.family.self_conjugate) &&
        f1.orientation === f2.orientation
    comp, causal, is_sym, fold_pair = _classify_keldysh_component(f1, f2, contour, basis)
    base_name, pairing = if is_anomalous
        if f1.orientation === Orientation.Unbarred
            (role === LineRole.Full ? :F : :F0, PropagatorPairing.Anomalous)
        else
            (role === LineRole.Full ? :Fbar : :F0bar, PropagatorPairing.AnomalousBar)
        end
    else
        (role === LineRole.Full ? :G : :G0, PropagatorPairing.Normal)
    end
    is_diag = !_is_matrix_family(rule, f1.family) && !_is_matrix_family(rule, f2.family)
    return PropagatorLineSpec(
        base_name, role, comp, causal, is_sym, is_diag, false, fold_pair, pairing
    )
end

"""
    edge_index_tensor(rule, f1, f2, idx1, idx2, edge_id) -> Vector{TensorAtom}

Emit index tensors associated with a contracted propagator edge.

Diagonal families emit Kronecker [`Delta`](@ref) (or [`Metric`](@ref) for Lorentz indices),
while non-diagonal matrix families emit `TensorAtom(TensorSpecies.EdgeProp, ...)` so matrix
chains stay uncontracted and ordered along the loop.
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
        if is_mat
            # Non-diagonal matrix propagator tensor S_0(edge_id)_{i1, i2}
            push!(
                out,
                TensorAtom(
                    TensorSpecies.EdgeProp,
                    :G_mat,
                    SymIndex[i1, i2];
                    edge_id=edge_id,
                    symmetry=TENSOR_SYM_NONE,
                ),
            )
        elseif i1.space.metric === MetricKind.MinkowskiMostlyMinus ||
            i1.space.metric === MetricKind.MinkowskiMostlyPlus
            # Diagonal Minkowski propagator carries Lorentz metric η_{μν}
            push!(out, to_tensor_atom(Metric(i1, i2)))
        else
            # Diagonal Kronecker Delta connecting endpoint indices
            push!(out, to_tensor_atom(Delta(i1, i2)))
        end
    end
    return out
end

#########################
#  Lines: identity and value
#########################

"""
    Line(a, b; pairing=PropagatorPairing.Normal, role=LineRole.Full, name=:G)

Identity of a line ``-i\\langle a(p)\\, b(-p)\\rangle``: the ordered pair of fields it connects,
whether it is normal, anomalous or conjugate anomalous, and its role in the diagram. `p` is the
momentum that flows through the line from `a` to `b`. `name` tells kernels and disorder lines
apart.

Every numerical verb asks for the value of a line with its `Line`, see [`line_value`](@ref). As
the target of [`vary`](@ref), [`self_energy`](@ref) or [`dyson_resum`](@ref), build it with
[`Propagator`](@ref).
"""
struct Line
    a::FieldFamily{Mixed}
    b::FieldFamily{Mixed}
    pairing::PropagatorPairing.T
    role::LineRole.T
    name::Symbol
end

function Line(
    a,
    b;
    pairing::PropagatorPairing.T=PropagatorPairing.Normal,
    role::LineRole.T=LineRole.Full,
    name::Symbol=:G,
)
    return Line(_to_mixed_fam(a), _to_mixed_fam(b), pairing, role, name)
end

is_field_line(role::LineRole.T) = role === LineRole.Bare || role === LineRole.Full

function Line(e::PropagatorEdge)
    pairing = is_field_line(e.spec.role) ? e.spec.pairing : PropagatorPairing.Normal
    return Line(e.src_field.family, e.dst_field.family, pairing, e.spec.role, e.spec.name)
end

is_mixed(l::Line)::Bool = !isequal(l.a, l.b)

"""
    line_value(model, line::Line, component, ω, k, params)

Value of `line` at frequency `ω` and momentum `k`. This is the only function a line model has to
define, and the only one the numerical verbs call.
"""
function line_value end

"""
    AbstractLineModel

Supertype of line models. A subtype defines [`line_value`](@ref).
"""
abstract type AbstractLineModel end

function _to_mixed_fam(x)::FieldFamily{Mixed}
    x isa FieldFamily && return promote_family(Mixed, x)
    x isa Field && return promote_family(Mixed, field_family(x))
    x isa FieldAtom && return FieldFamily{Mixed}(
        x.name, x.family_indices, x.stats, x.real, Int(x.charge), x.kind, x.traits
    )
    return throw(ArgumentError("expected FieldFamily or field in line, got $(typeof(x))"))
end

"""
    G(f)
    G(f1, f2)

Construct a normal line ``G = -i\\langle f\\,\\bar{f}\\rangle`` (or off-diagonal
``-i\\langle f_1\\,\\bar{f}_2\\rangle``).

Used as a target for [`δ`](@ref), [`self_energy`](@ref), [`bethe_salpeter`](@ref), and
[`dyson_resum`](@ref).
"""
G(f) = (m=_to_mixed_fam(f); Line(m, m, PropagatorPairing.Normal, LineRole.Full, :G))
function G(f1, f2)
    return Line(
        _to_mixed_fam(f1), _to_mixed_fam(f2), PropagatorPairing.Normal, LineRole.Full, :G
    )
end
"""
    G0(f)
    G0(f1, f2)

Construct a bare normal line ``G_0`` for Dyson resummation
[`dyson_resum`](@ref) and functional differentiation [`vary`](@ref).
"""
G0(f) = (m=_to_mixed_fam(f); Line(m, m, PropagatorPairing.Normal, LineRole.Bare, :G0))
function G0(f1, f2)
    return Line(
        _to_mixed_fam(f1), _to_mixed_fam(f2), PropagatorPairing.Normal, LineRole.Bare, :G0
    )
end
"""
    F(f)
    F(f1, f2)

Construct an anomalous line ``F = -i\\langle f\\,f\\rangle`` (or cross-species
pairing ``-i\\langle f_1\\,f_2\\rangle``).

Used for Nambu-Gor'kov 2PI functional differentiation with [`δ`](@ref) and
[`self_energy`](@ref); use `bar(F(f))` for the conjugate ``\\bar{F}``.
"""
F(f) = (m=_to_mixed_fam(f); Line(m, m, PropagatorPairing.Anomalous, LineRole.Full, :F))
function F(f1, f2)
    return Line(
        _to_mixed_fam(f1), _to_mixed_fam(f2), PropagatorPairing.Anomalous, LineRole.Full, :F
    )
end
"""
    Fbar(f)
    Fbar(f1, f2)

Construct a conjugate anomalous line ``\\bar{F} = -i\\langle \\bar{f}\\,\\bar{f}\\rangle``
(or cross-species ``-i\\langle \\bar{f}_1\\,\\bar{f}_2\\rangle``), equivalent to `bar(F(f))`
and [`AnomalousBar`](@ref).
"""
function Fbar(f)
    return (
        m=_to_mixed_fam(f); Line(m, m, PropagatorPairing.AnomalousBar, LineRole.Full, :Fbar)
    )
end
function Fbar(f1, f2)
    return Line(
        _to_mixed_fam(f1),
        _to_mixed_fam(f2),
        PropagatorPairing.AnomalousBar,
        LineRole.Full,
        :Fbar,
    )
end
"""
    Propagator(f)
    Propagator(f1, f2)

Name a line, see [`Line`](@ref). `Propagator(ψ)` and `Propagator(ψ, bar(ψ))` are the normal line
``-i\\langle ψ\\barψ\\rangle`` and `Propagator(a, bar(b))` is a line between two fields.
`Propagator(ψ, ψ)` is the anomalous line ``-i\\langle ψψ\\rangle`` and
`Propagator(bar(ψ), bar(ψ))` its conjugate. A real field has no bar: its line is
`Propagator(ϕ, ϕ)`.
"""
Propagator(f) = G(f)
function Propagator(f1, f2)
    a, b = _to_mixed_fam(f1), _to_mixed_fam(f2)
    bar1, bar2 = is_barred(f1), is_barred(f2)
    if a.self_conjugate || b.self_conjugate
        (bar1 || bar2) && throw(
            ArgumentError(
                "a line of the real field $(a.self_conjugate ? a.name : b.name) is written without bar",
            ),
        )
        return G(a, b)
    end
    bar1 == bar2 || return G(a, b)
    return bar1 ? Fbar(a, b) : F(a, b)
end
is_barred(::Union{FieldFamily,Field}) = false
is_barred(f::FieldAtom) = f.orientation === Orientation.Barred

"""
    Anomalous(f)
    Anomalous(f1, f2)

Collision-safe constructor for an anomalous line ``F = -i\\langle f\\,f\\rangle``
(or cross-species pairing ``-i\\langle f_1\\,f_2\\rangle``), equivalent to
`KeldyshContraction.F(f)`. Use `bar(Anomalous(f))` or `AnomalousBar(f)` for ``\\bar{F}``.
"""
Anomalous(f) = F(f)
Anomalous(f1, f2) = F(f1, f2)

"""
    AnomalousBar(f)
    AnomalousBar(f1, f2)

Collision-safe constructor for the conjugate anomalous line
``\\bar{F} = -i\\langle \\bar{f}\\,\\bar{f}\\rangle``, equivalent to `bar(Anomalous(f))`.
"""
AnomalousBar(f) = Fbar(f)
AnomalousBar(f1, f2) = Fbar(f1, f2)

function bar(l::Line)::Line
    if l.pairing === PropagatorPairing.Anomalous
        return Line(l.a, l.b, PropagatorPairing.AnomalousBar, l.role, :Fbar)
    elseif l.pairing === PropagatorPairing.AnomalousBar
        return Line(l.a, l.b, PropagatorPairing.Anomalous, l.role, :F)
    end
    return l
end

function Base.isequal(x::Line, y::Line)::Bool
    return isequal(x.a, y.a) &&
           isequal(x.b, y.b) &&
           x.pairing === y.pairing &&
           x.role === y.role &&
           x.name === y.name
end
Base.:(==)(x::Line, y::Line) = isequal(x, y)
function Base.hash(l::Line, h::UInt)
    return hash(Line, hash(l.a, hash(l.b, hash(l.pairing, hash(l.role, hash(l.name, h))))))
end

function edge_matches_line(e::PropagatorEdge, l::Line)::Bool
    e.spec.role === LineRole.Kernel && return false
    e.spec.role === LineRole.Disorder && return false
    e.spec.role === LineRole.Custom && return false
    f1, f2 = e.src_field.family, e.dst_field.family
    o1, o2 = e.src_field.orientation, e.dst_field.orientation
    if l.pairing === PropagatorPairing.Normal
        if l.a.self_conjugate && l.b.self_conjugate
            return isequal(f1, l.a) && isequal(f2, l.b)
        end
        return (o1 !== o2) && (
            (isequal(f1, l.a) && isequal(f2, l.b)) || (isequal(f1, l.b) && isequal(f2, l.a))
        )
    elseif l.pairing === PropagatorPairing.Anomalous
        return o1 === Orientation.Unbarred &&
               o2 === Orientation.Unbarred &&
               (
                   (isequal(f1, l.a) && isequal(f2, l.b)) ||
                   (isequal(f1, l.b) && isequal(f2, l.a))
               )
    else # AnomalousBar
        return o1 === Orientation.Barred &&
               o2 === Orientation.Barred &&
               (
                   (isequal(f1, l.a) && isequal(f2, l.b)) ||
                   (isequal(f1, l.b) && isequal(f2, l.a))
               )
    end
end

"""
    RoutedLine(line, component, momentum)

One line of a diagram with its Keldysh component and the momentum it carries.
"""
struct RoutedLine
    line::Line
    component::PropagatorComponent.T
    momentum::String
end
Base.:(==)(a::RoutedLine, b::RoutedLine)::Bool =
    isequal(a.line, b.line) && a.component === b.component && a.momentum == b.momentum
function Base.hash(l::RoutedLine, h::UInt)
    return hash(l.momentum, hash(l.component, hash(l.line, hash(RoutedLine, h))))
end

"""
    terms(Σ::DiagramExpr)

The diagrams of `Σ` as a vector of `(weight, lines)`, with the exact weight and the list of
lines of each diagram. Iterating `Σ` gives the underlying graphs.
"""
function terms(d::DiagramExpr)
    return map(weighted_pairs(d)) do (key, w)
        lines = map(enumerate(key.graph.edges)) do (i, e)
            return RoutedLine(
                Line(e), e.spec.component, _emit_momentum_label(key.momentum, i)
            )
        end
        return (weight=w, lines=lines)
    end
end
