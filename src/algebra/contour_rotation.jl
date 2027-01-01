# Exact matrix-driven contour rotation, invertible basis change, Keldysh symmetry checks,
# and action builders:
# - `keldysh_rotate(expr; contour=KeldyshContour(), basis=default_basis(contour))`
# - `change_basis(expr, to_basis; contour=KeldyshContour())` & `to_contour_basis(expr)`
# - `is_keldysh_real(S)` & `is_keldysh_causal(S)`
# - `keldysh_op(op, :cl | :q; basis=DefaultBasis())`
# - `keldysh_action(L; contour=KeldyshContour(), basis=default_basis(contour))`
# - `influence_action(expr; contour=KeldyshContour(), basis=default_basis(contour))`
# - `lindblad_action(L => γ; basis=DefaultBasis(), regularize=true)`

#########################
#  Matrix-Driven Basis Rotation & Basis Change
#########################

@inline function _cfield_rotation_matrix(
    contour::AbstractContour, basis::AbstractContourBasis, orientation::Orientation.T
)::Mat2{ExactNum}
    return _as_mat2(
        if orientation === Orientation.Barred
            barred_rotation_matrix(contour, basis, false, false)
        else
            unbarred_rotation_matrix(contour, basis, false, false)
        end,
    )
end

@inline function _field_rotation_matrix(
    contour::AbstractContour, basis::AbstractContourBasis, a::FieldAtom
)::Mat2{ExactNum}
    return _as_mat2(
        if a.orientation === Orientation.Barred
            barred_rotation_matrix(contour, basis, is_fermionic(a), a.real)
        else
            unbarred_rotation_matrix(contour, basis, is_fermionic(a), a.real)
        end,
    )
end

function _rotate_cfield_to_basis(
    cf::CFieldAtom, contour::AbstractContour, basis::AbstractContourBasis
)::QExpr
    is_contour_branch(cf.branch) || return qexpr(cf)
    _is_pm_basis(basis) && return qexpr(cf)
    U = _cfield_rotation_matrix(contour, basis, cf.orientation)
    b1 = BranchId(BranchKind.Rotated, cf.branch.fold, Int8(1))
    b2 = BranchId(BranchKind.Rotated, cf.branch.fold, Int8(2))
    cf1 = at_branch(cf, b1)
    cf2 = at_branch(cf, b2)
    if cf.branch.slot > 0
        return U.a11 * qexpr(cf1) + U.a12 * qexpr(cf2)
    else
        return U.a21 * qexpr(cf1) + U.a22 * qexpr(cf2)
    end
end

function _rotate_field_to_basis(
    a::FieldAtom, contour::AbstractContour, basis::AbstractContourBasis
)::QExpr
    is_contour_branch(a.branch) || return qexpr(a)
    _is_pm_basis(basis) && return qexpr(a)
    # Quenched disorder is strictly classical: V_imp^+ = V_imp^- = V_imp^c (V_imp^q ≡ 0).
    if a.kind === FieldKindTag.QuenchedDisorder
        b_cl = BranchId(BranchKind.Rotated, a.branch.fold, Int8(2))
        return qexpr(reconstruct_atom(a; branch=b_cl))
    end
    U = _field_rotation_matrix(contour, basis, a)
    b1 = BranchId(BranchKind.Rotated, a.branch.fold, Int8(1))
    b2 = BranchId(BranchKind.Rotated, a.branch.fold, Int8(2))
    a1 = reconstruct_atom(a; branch=b1)
    a2 = reconstruct_atom(a; branch=b2)
    if a.branch.slot > 0
        return U.a11 * qexpr(a1) + U.a12 * qexpr(a2)
    else
        return U.a21 * qexpr(a1) + U.a22 * qexpr(a2)
    end
end

function _infer_action_fermion_flags(e::QExpr)::Tuple{Bool,Bool}
    has_boson = false
    has_fermion = false
    all_real = true
    any_dyn = false
    for (mono, _) in e.terms
        for fa in mono.fields
            fa.kind === FieldKindTag.QuenchedDisorder && continue
            any_dyn = true
            if is_fermionic(fa)
                has_fermion = true
            else
                has_boson = true
            end
            fa.real || (all_real = false)
        end
    end
    !any_dyn && return (false, false)
    if has_fermion && !has_boson
        return (true, all_real)
    elseif has_boson && !has_fermion
        return (false, all_real)
    else
        # Order-independent canonical flags for mixed Bose-Fermi actions
        return (false, false)
    end
end

function _apply_reg(e::QExpr, reg::Regularization.T)::QExpr
    reg === Regularization.Zero && return e
    raw = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(raw, length(e.terms))
    for (mono, w) in e.terms
        new_fs = FieldAtom[
            reconstruct_atom(fa; reg=(fa.reg === Regularization.Zero ? reg : fa.reg)) for
            fa in mono.fields
        ]
        s, nmono = _make_field_monomial(new_fs)
        iszero(s) && continue
        push!(raw, nmono => (s == 1 ? w : -w))
    end
    return QExpr(raw, e.contour)
end

"""
    keldysh_rotate(expr; contour=KeldyshContour(), basis=default_basis(contour))

Rotate all real-time `Contour` (`+`/`-`) branch fields in `expr` (on every fold!) into the
target `AbstractContourBasis` using exact `ExactNum` (`Q(i, √2)`) arithmetic.
Imaginary-time (`Matsubara`) branch fields are preserved untouched.
"""
function keldysh_rotate(
    expr;
    contour::ContourArg=KeldyshContour(),
    basis::ContourBasisArg=default_basis(as_contour(contour)),
)::QExpr
    c = as_contour(contour)
    b = as_contour_basis(basis)
    e = qexpr(expr)
    sb = _as_stored_basis(c, b)
    sc = as_stored_contour(c)
    is_f, is_r = _infer_action_fermion_flags(e)
    cm = contour_meta(sc, sb; is_fermion=is_f, is_real=is_r)
    result = QExpr(cm)
    for (mono, w) in e.terms
        for (fk, dp) in w.terms
            base_fk = FactorKey(EMPTY_CFIELDS, fk.kernels, fk.tensors, fk.mom_monomial)
            acc = qexpr(WeightExpr(base_fk, dp))
            for cf in fk.cfields
                acc = _mul_qexpr(acc, _rotate_cfield_to_basis(cf, sc, sb))
            end
            for fa in mono.fields
                acc = _mul_qexpr(acc, _rotate_field_to_basis(fa, sc, sb))
            end
            result = _add_qexpr(result, QExpr(acc.terms, cm))
        end
    end
    return result
end

function _transform_cfield_between_bases(
    cf::CFieldAtom,
    contour::AbstractContour,
    from_basis::AbstractContourBasis,
    to_basis::AbstractContourBasis,
)::QExpr
    (is_contour_branch(cf.branch) || is_rotated_branch(cf.branch)) || return qexpr(cf)
    U_from = if is_contour_branch(cf.branch)
        IDENTITY_MAT2
    else
        _cfield_rotation_matrix(contour, from_basis, cf.orientation)
    end
    U_to = _cfield_rotation_matrix(contour, to_basis, cf.orientation)
    # [φ_pm] = U_from [φ_from] = U_to [φ_to]  =>  [φ_from] = (U_from^{-1} * U_to) [φ_to]
    M = inv(U_from) * U_to
    if _is_pm_basis(to_basis)
        b1 = BranchId(BranchKind.Contour, cf.branch.fold, Int8(1))
        b2 = BranchId(BranchKind.Contour, cf.branch.fold, Int8(-1))
    else
        b1 = BranchId(BranchKind.Rotated, cf.branch.fold, Int8(1))
        b2 = BranchId(BranchKind.Rotated, cf.branch.fold, Int8(2))
    end
    cf1 = at_branch(cf, b1)
    cf2 = at_branch(cf, b2)
    is_row1 =
        (is_contour_branch(cf.branch) && cf.branch.slot > 0) ||
        (is_rotated_branch(cf.branch) && cf.branch.slot == Int8(1))
    if is_row1
        return M.a11 * qexpr(cf1) + M.a12 * qexpr(cf2)
    else
        return M.a21 * qexpr(cf1) + M.a22 * qexpr(cf2)
    end
end

function _transform_field_between_bases(
    a::FieldAtom,
    contour::AbstractContour,
    from_basis::AbstractContourBasis,
    to_basis::AbstractContourBasis,
)::QExpr
    (is_contour_branch(a.branch) || is_rotated_branch(a.branch)) || return qexpr(a)
    if a.kind === FieldKindTag.QuenchedDisorder
        # Quenched static disorder is identical on `+` and `-` branches (`V_imp^+ = V_imp^- = V_imp^c`,
        # no `1/√2` factor): changing between ContourPM and any rotated basis preserves unit weight,
        # and preserving an existing Contour branch avoids clobbering `V_imp[-]` into `V_imp[+]`.
        if _is_pm_basis(to_basis)
            is_contour_branch(a.branch) && return qexpr(a)
            b1 = BranchId(BranchKind.Contour, a.branch.fold, Int8(1))
            return qexpr(reconstruct_atom(a; branch=b1))
        else
            bcl = BranchId(BranchKind.Rotated, a.branch.fold, Int8(2))
            return qexpr(reconstruct_atom(a; branch=bcl))
        end
    end
    U_from = if is_contour_branch(a.branch)
        IDENTITY_MAT2
    else
        _field_rotation_matrix(contour, from_basis, a)
    end
    U_to = _field_rotation_matrix(contour, to_basis, a)
    M = inv(U_from) * U_to
    if _is_pm_basis(to_basis)
        b1 = BranchId(BranchKind.Contour, a.branch.fold, Int8(1))
        b2 = BranchId(BranchKind.Contour, a.branch.fold, Int8(-1))
    else
        b1 = BranchId(BranchKind.Rotated, a.branch.fold, Int8(1))
        b2 = BranchId(BranchKind.Rotated, a.branch.fold, Int8(2))
    end
    a1 = reconstruct_atom(a; branch=b1)
    a2 = reconstruct_atom(a; branch=b2)
    is_row1 =
        (is_contour_branch(a.branch) && a.branch.slot > 0) ||
        (is_rotated_branch(a.branch) && a.branch.slot == Int8(1))
    if is_row1
        return M.a11 * qexpr(a1) + M.a12 * qexpr(a2)
    else
        return M.a21 * qexpr(a1) + M.a22 * qexpr(a2)
    end
end

function _change_basis_concrete(
    e::QExpr,
    src::AbstractContourBasis,
    to_basis::AbstractContourBasis,
    contour::AbstractContour,
)::QExpr
    is_f, is_r = _infer_action_fermion_flags(e)
    cm = contour_meta(contour, to_basis; is_fermion=is_f, is_real=is_r)
    result = QExpr(cm)
    for (mono, w) in e.terms
        for (fk, dp) in w.terms
            base_fk = FactorKey(EMPTY_CFIELDS, fk.kernels, fk.tensors, fk.mom_monomial)
            acc = qexpr(WeightExpr(base_fk, dp))
            for cf in fk.cfields
                acc = _mul_qexpr(
                    acc, _transform_cfield_between_bases(cf, contour, src, to_basis)
                )
            end
            for fa in mono.fields
                acc = _mul_qexpr(
                    acc, _transform_field_between_bases(fa, contour, src, to_basis)
                )
            end
            result = _add_qexpr(result, QExpr(acc.terms, cm))
        end
    end
    return result
end

"""
    change_basis(expr, to_basis; from_basis=nothing, contour=KeldyshContour())

Exact invertible linear change of contour basis on a [`QExpr`](@ref), [`Action`](@ref),
[`DiagramExpr`](@ref), or `NambuSelfEnergy`, applying `U_from^{-1} U_to` per field
(covariant on correlators/propagators, contravariant on self-energies/vertices) across every
real-time fold and updating contour metadata.
"""
function change_basis(
    expr,
    to_basis::ContourBasisArg;
    from_basis::Union{Nothing,ContourBasisArg}=nothing,
    contour::ContourArg=KeldyshContour(),
)::QExpr
    c = as_contour(contour)
    tb = as_contour_basis(to_basis)
    e = qexpr(expr)
    dst = _as_stored_basis(c, tb)
    src = if from_basis !== nothing
        _as_stored_basis(c, as_contour_basis(from_basis))
    else
        stored_basis(e.contour)
    end
    sc = as_stored_contour(c)
    return _change_basis_concrete(e, src, dst, sc)
end

function change_basis(
    a::Action,
    to_basis::ContourBasisArg;
    from_basis::Union{Nothing,ContourBasisArg}=nothing,
    contour::ContourArg=KeldyshContour(),
)::Action
    return map_sectors(e -> change_basis(e, to_basis; from_basis, contour), a)
end

"""
    to_contour_basis(expr; from_basis=nothing, contour=KeldyshContour())

Rotate a [`QExpr`](@ref), [`Action`](@ref), or [`DiagramExpr`](@ref) back into the
unrotated Schwinger-Keldysh `(+, -)` contour basis (`ContourPM()`).
"""
function to_contour_basis(
    expr;
    from_basis::Union{Nothing,ContourBasisArg}=nothing,
    contour::ContourArg=KeldyshContour(),
)
    return change_basis(expr, ContourPM(); from_basis, contour)
end

#########################
#  Keldysh Symmetry Checks & Keldysh Composite Operators
#########################

function _swap_pm_branch(b::BranchId)::BranchId
    is_contour_branch(b) && return BranchId(BranchKind.Contour, b.fold, -b.slot)
    return b
end

function _swap_pm_and_reg(e::QExpr)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in e.terms
        new_fs = FieldAtom[
            reconstruct_atom(
                fa;
                branch=(
                    if fa.kind === FieldKindTag.QuenchedDisorder
                        fa.branch
                    else
                        _swap_pm_branch(fa.branch)
                    end
                ),
                reg=(
                    if fa.reg === Regularization.Plus
                        Regularization.Minus
                    elseif fa.reg === Regularization.Minus
                        Regularization.Plus
                    else
                        Regularization.Zero
                    end
                ),
            ) for fa in mono.fields
        ]
        s, nmono = _make_field_monomial(new_fs)
        iszero(s) && continue
        w_raw = Pair{FactorKey,Coeff}[]
        for (fk, dp) in w.terms
            new_cfs = if isempty(fk.cfields)
                EMPTY_CFIELDS
            else
                stable_sort!(
                    CFieldAtom[
                        at_branch(cf, _swap_pm_branch(cf.branch)) for cf in fk.cfields
                    ],
                )
            end
            nfk = FactorKey(new_cfs, fk.kernels, fk.tensors, fk.mom_monomial)
            push!(w_raw, nfk => dp)
        end
        nw = WeightExpr(w_raw)
        push!(raw, nmono => (s == 1 ? nw : -nw))
    end
    return QExpr(raw, e.contour)
end

function _normalize_quenched_disorder_branch(e::QExpr)::QExpr
    has_dis = false
    for (mono, _) in e.terms
        for fa in mono.fields
            if fa.kind === FieldKindTag.QuenchedDisorder &&
                is_contour_branch(fa.branch) &&
                fa.branch.slot < 0
                has_dis = true
                break
            end
        end
        has_dis && break
    end
    has_dis || return e
    raw = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(raw, length(e.terms))
    for (mono, w) in e.terms
        new_fs = FieldAtom[
            if fa.kind === FieldKindTag.QuenchedDisorder && is_contour_branch(fa.branch)
                reconstruct_atom(
                    fa; branch=BranchId(BranchKind.Contour, fa.branch.fold, Int8(1))
                )
            else
                fa
            end for fa in mono.fields
        ]
        s, nmono = _make_field_monomial(new_fs)
        iszero(s) && continue
        push!(raw, nmono => (s == 1 ? w : -w))
    end
    return QExpr(raw, e.contour)
end

"""
    is_keldysh_real(S)::Bool

Check the Keldysh reality / unitarity condition `(i S[Φ_+, Φ_-])^* == i S[Φ_-, Φ_+]`,
equivalently `bar(S_pm) == -swap_pm(S_pm)` in the `(+, -)` contour basis (for coherent
unitary actions `S = ∫ (L_+ - L_-)` and Markovian Lindblad actions alike!).
"""
function is_keldysh_real(S::QExpr; contour::ContourArg=KeldyshContour())::Bool
    S_pm = to_contour_basis(S; contour)
    # Strip Trotter regulators before comparing reality (since dt -> 0+) and identify
    # branch-independent quenched disorder V_imp^+ == V_imp^-.
    S_pm_noreg = _normalize_quenched_disorder_branch(
        substitute(
            S_pm,
            Regularization.Plus => Regularization.Zero,
            Regularization.Minus => Regularization.Zero,
        ),
    )
    lhs = bar(S_pm_noreg)
    rhs = -_swap_pm_and_reg(S_pm_noreg)
    return isequal(lhs, rhs)
end

is_keldysh_real(S::Action; kwargs...)::Bool = is_keldysh_real(qexpr(S); kwargs...)

"""
    is_keldysh_causal(S)::Bool

Check the Keldysh causality / probability-conservation identity `S[Φ_+, Φ_-]|_{Φ_+ = Φ_-} == 0`
(equivalently `S|_{Φ_q = 0} == 0` for bosonic actions).
"""
is_keldysh_causal(S::Action; kwargs...)::Bool = is_keldysh_causal(qexpr(S); kwargs...)
function is_keldysh_causal(S::QExpr; contour::ContourArg=KeldyshContour())::Bool
    S_pm = to_contour_basis(S; contour)
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in S_pm.terms
        # Set all Forward/Backward branches on each fold equal (collapse to Forward)
        # and drop Trotter shifts (continuous-time limit)
        new_fs = FieldAtom[
            reconstruct_atom(
                fa;
                branch=(
                    if is_contour_branch(fa.branch)
                        BranchId(BranchKind.Contour, fa.branch.fold, Int8(1))
                    else
                        fa.branch
                    end
                ),
                reg=Regularization.Zero,
            ) for fa in mono.fields
        ]
        s, nmono = _make_field_monomial(new_fs)
        iszero(s) && continue
        w_raw = Pair{FactorKey,Coeff}[]
        for (fk, dp) in w.terms
            new_cfs = if isempty(fk.cfields)
                EMPTY_CFIELDS
            else
                stable_sort!(
                    CFieldAtom[
                        if is_contour_branch(cf.branch)
                            at_branch(
                                cf,
                                BranchId(BranchKind.Contour, cf.branch.fold, Int8(1)),
                            )
                        else
                            cf
                        end for cf in fk.cfields
                    ],
                )
            end
            nfk = FactorKey(new_cfs, fk.kernels, fk.tensors, fk.mom_monomial)
            push!(w_raw, nfk => dp)
        end
        nw = WeightExpr(w_raw)
        push!(raw, nmono => (s == 1 ? nw : -nw))
    end
    return iszero(QExpr(raw, S_pm.contour))
end

"""
    keldysh_op(op, comp; basis=DefaultBasis(), contour=KeldyshContour())

Build the classical (`Classical`, `(O_+ + O_-)/2`) or quantum (`Quantum`, `O_+ - O_-`)
Keldysh composite operator from a microscopic operator `op`, rotated into `basis`.
"""
function keldysh_op(
    op,
    comp::BosonIndex.T;
    contour::ContourArg=KeldyshContour(),
    basis::ContourBasisArg=default_basis(as_contour(contour)),
)::QExpr
    e = qexpr(op)
    op_p = at_branch(e, Forward)
    op_m = at_branch(e, Backward)
    pm_expr = if comp === Classical
        (1 // 2) * (op_p + op_m)
    else
        op_p - op_m
    end
    return keldysh_rotate(pm_expr; contour, basis)
end

#########################
#  Action Builders
#########################

function _contains_retarded_kernel(e::QExpr)::Bool
    for (_, w) in e.terms
        for (fk, _) in w.terms
            for k in fk.kernels
                k.retarded && return true
            end
        end
    end
    return false
end

"""
How `keldysh_action` reads the Lagrangian: `Weyl`, as a Weyl symbol (equal-time lines take
θ(0) = 1/2), or `NormalOrdered`, as an operator with every `ψ̄` to the left of every `ψ`.
"""
@enumx OperatorOrdering::UInt8 begin
    Weyl = 0
    NormalOrdered = 1
end
"""`calculus=Ito` in [`msrj_action`](@ref): the noise acts after the field is read, θ(0) = 0."""
const Ito = StochasticCalculus.Ito
"""`calculus=Stratonovich` in [`msrj_action`](@ref): midpoint rule, converted to Itô."""
const Stratonovich = StochasticCalculus.Stratonovich
"""`ordering=Weyl` in [`keldysh_action`](@ref), the default: L is a Weyl symbol."""
const Weyl = OperatorOrdering.Weyl
"""`ordering=NormalOrdered` in [`keldysh_action`](@ref): L is read as a normal-ordered operator."""
const NormalOrdered = OperatorOrdering.NormalOrdered

"""
    keldysh_action(L; contour=KeldyshContour(), basis=default_basis(contour), jump_ops=(),
                   pairing=(), interaction=0, ordering=Weyl) -> Action

Contour action `S = ∑_b s_b L|_b` of the Lagrangian `L`, rotated to `basis`. Quadratic terms
become `S₀`, the inverse free propagator; higher terms become vertices.

- `jump_ops`: Lindblad operators with their rates, `[ψ => κ, bar(ψ) => P, ψ^2 => γ]`.
- `pairing`: pairs of fields `(ψ, χ)` that get an anomalous line `⟨ψχ⟩` although `L` has no
  pairing term.
- `interaction`: terms that are vertices whatever their degree, such as counterterms.
- `ordering`: `Weyl` reads `L` as a Weyl symbol, `NormalOrdered` as a normal-ordered operator.
"""
function keldysh_action(
    L;
    contour::ContourArg=KeldyshContour(),
    basis::ContourBasisArg=default_basis(as_contour(contour)),
    jump_ops=(),
    pairing=(),
    interaction=0,
    ordering::OperatorOrdering.T=Weyl,
)::Action
    c = as_contour(contour)
    b = as_contour_basis(basis)
    rotated = zero(QExpr)
    lagrangian = qexpr(L)
    if !iszero(lagrangian)
        rotated = rotated + rotated_lagrangian(lagrangian, c, b, ordering)
    end
    for item in jump_ops
        item isa Pair || throw(
            ArgumentError(
                "keldysh_action `jump_ops` entries must be `L => γ` Pairs (operator first), got $(typeof(item)): $(item)",
            ),
        )
        rotated = rotated + dissipator(item.first, item.second, c, b)
    end
    if iszero(rotated)
        rotated = QExpr(contour_meta(c, b))
    end
    S = split_action(rotated)
    vertices = qexpr(interaction)
    S_int = S.S_int
    if !iszero(vertices)
        S_int = S_int + rotated_lagrangian(vertices, c, b, ordering)
    end
    pairs = Tuple{FieldFamily{Mixed},FieldFamily{Mixed}}[
        (promote_family(Mixed, x), promote_family(Mixed, y)) for (x, y) in pairing
    ]
    return Action(S.contour, S.S_bg, S.S_lin, S.S0, S_int, pairs, false)
end

function rotated_lagrangian(
    L::QExpr, c::AbstractContour, b::AbstractContourBasis, ordering::OperatorOrdering.T
)::QExpr
    _contains_retarded_kernel(L) && throw(
        ArgumentError(
            "single-time `keldysh_action` received a retarded double-contour kernel (`retarded=true`); use `influence_action` instead",
        ),
    )
    for (mono, _) in L.terms, a in mono.fields
        a.branch.kind === BranchKind.Rotated && throw(
            ArgumentError(
                "keldysh_action: L contains the rotated component $a; add such terms to an action with S + expr",
            ),
        )
    end
    acc = zero(QExpr)
    for br in branches(c)
        L_branch = at_branch(L, br)
        ordering === NormalOrdered && (L_branch = normal_ordered(L_branch, br))
        acc = acc + branch_sign(c, br) * L_branch
    end
    return keldysh_rotate(acc; contour=c, basis=b)
end

# In a normal-ordered product ψ̄ acts after ψ, so it sits later on the contour: at t + 0 on the
# forward and at t - 0 on the backward branch.
function normal_ordered(L::QExpr, branch::BranchId)::QExpr
    later = branch == Backward ? Regularization.Minus : Regularization.Plus
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in L.terms
        any(a -> a.real, mono.fields) && throw(
            ArgumentError(
                "ordering=NormalOrdered needs complex fields; a real field has no normal order in the Lagrangian",
            ),
        )
        fields = map(mono.fields) do a
            is_later = length(mono) > 2 && a.orientation === Orientation.Barred
            return is_later ? reconstruct_atom(a; reg=later) : a
        end
        sign, sorted = _make_field_monomial(fields)
        push!(raw, sorted => (sign == 1 ? w : -w))
    end
    return QExpr(raw, L.contour)
end

"""
    influence_action(expr; contour=KeldyshContour(), basis=default_basis(contour))

Build a double-contour Feynman-Vernon influence action from a retarded bilocal kernel
expression `c * V(x - y) * O_1(x) * O_2(y)`.

Automatically assigns contour branches `(b1, b2)` to the two spacetime sites `(x, y)`,
generates the Keldysh-rotated retarded/advanced/Keldysh components `V^R(x - y)`,
`V^A(x - y) = V^R(y - x)`, and `V^K(x - y)` (preserving causality `S_IF|_{Φ_q=0} == 0`),
and rotates fields into `basis`.
"""
function influence_action(
    expr;
    contour::ContourArg=KeldyshContour(),
    basis::ContourBasisArg=default_basis(as_contour(contour)),
)::Action
    c = as_contour(contour)
    b = as_contour_basis(basis)
    e = qexpr(expr)
    is_f, is_r = _infer_action_fermion_flags(e)
    cm = contour_meta(c, b; is_fermion=is_f, is_real=is_r)
    result = QExpr(cm)

    for (mono, w) in e.terms
        for (fk, dp) in w.terms
            ret_idx = findfirst(k -> k.retarded, fk.kernels)
            if ret_idx === nothing
                throw(
                    ArgumentError(
                        "influence_action expects a bilocal term containing a `BilocalKernel(...; retarded=true)` kernel",
                    ),
                )
            end
            ka = fk.kernels[ret_idx]
            length(ka.args) == 1 && length(ka.args[1].terms) == 2 || throw(
                ArgumentError(
                    "influence_action currently expects a two-site kernel argument like `V(x - y)`, got $(ka)",
                ),
            )
            # Identify the two spacetime coordinates (x with +1, y with -1)
            t1, t2 = ka.args[1].terms[1], ka.args[1].terms[2]
            c_x = t1.second > 0 ? CoordExpr(t1.first) : CoordExpr(t2.first)
            c_y = t1.second > 0 ? CoordExpr(t2.first) : CoordExpr(t1.first)

            # Split fields & cfields by site x vs y, tracking exact Grassmann unshuffling sign
            fields_x = FieldAtom[]
            fields_y = FieldAtom[]
            unshuffle_inversions = 0
            ferm_y_seen = 0
            for fa in mono.fields
                if isequal(fa.coord, c_x)
                    is_fermionic(fa) && (unshuffle_inversions += ferm_y_seen)
                    push!(fields_x, fa)
                elseif isequal(fa.coord, c_y)
                    is_fermionic(fa) && (ferm_y_seen += 1)
                    push!(fields_y, fa)
                else
                    throw(
                        ArgumentError(
                            "field $(fa) in influence_action must live at site $(c_x) or $(c_y)",
                        ),
                    )
                end
            end
            cfields_x = CFieldAtom[]
            cfields_y = CFieldAtom[]
            for cf in fk.cfields
                if isequal(cf.coord, c_x)
                    push!(cfields_x, cf)
                elseif isequal(cf.coord, c_y)
                    push!(cfields_y, cf)
                else
                    push!(cfields_x, cf)
                end
            end
            rem_kernels = KernelAtom[
                fk.kernels[i] for i in eachindex(fk.kernels) if i != ret_idx
            ]
            sx, mx = _make_field_monomial(fields_x)
            sy, my = _make_field_monomial(fields_y)
            (iszero(sx) || iszero(sy)) && continue
            unshuffle_sign = isodd(unshuffle_inversions) ? -1 : 1
            total_sign = unshuffle_sign * Int(sx) * Int(sy)
            prefix_fk = FactorKey(EMPTY_CFIELDS, rem_kernels, fk.tensors, fk.mom_monomial)
            prefix = qexpr(WeightExpr(prefix_fk, dp * ExactNum(total_sign)))

            # Construct O_x and O_y
            Ox = QExpr(
                Pair{FieldMonomial,WeightExpr}[mx => WeightExpr(
                    FactorKey(stable_sort(cfields_x))
                )],
            )
            Oy = QExpr(
                Pair{FieldMonomial,WeightExpr}[my => WeightExpr(
                    FactorKey(stable_sort(cfields_y))
                )],
            )
            # Standard Keldysh double-contour matrix in (cl, q) = ((O_+ + O_-)/2, O_+ - O_-):
            # ∫_C dx ∫_C dy O(x) V_C(x-y) O(y) =
            #   O_q(x) V^R(x-y) O_cl(y) + O_cl(x) V^A(x-y) O_q(y) + (1/2) O_q(x) V^K(x-y) O_q(y)
            # Matches keldysh_action(L) with no hidden negation in the instantaneous limit.
            # Note: V^A(x - y) is canonicalized to V^R(y - x)!
            Ox_cl = (1 // 2) * (at_branch(Ox, Forward) + at_branch(Ox, Backward))
            Ox_q = at_branch(Ox, Forward) - at_branch(Ox, Backward)
            Oy_cl = (1 // 2) * (at_branch(Oy, Forward) + at_branch(Oy, Backward))
            Oy_q = at_branch(Oy, Forward) - at_branch(Oy, Backward)

            V_R = _canonicalize_kernel_atom(
                KernelAtom(
                    ka.name,
                    ka.args,
                    ka.symmetric,
                    true,
                    KernelComponent.Retarded,
                    ka.mom_args,
                ),
            )
            V_A = _canonicalize_kernel_atom(
                KernelAtom(
                    ka.name,
                    ka.args,
                    ka.symmetric,
                    true,
                    KernelComponent.Advanced,
                    ka.mom_args,
                ),
            )
            V_K = _canonicalize_kernel_atom(
                KernelAtom(
                    ka.name,
                    ka.args,
                    ka.symmetric,
                    true,
                    KernelComponent.Keldysh,
                    ka.mom_args,
                ),
            )

            pm_term =
                prefix * (
                    qexpr(V_R) * Ox_q * Oy_cl +
                    qexpr(V_A) * Ox_cl * Oy_q +
                    (1 // 2) * qexpr(V_K) * Ox_q * Oy_q
                )
            rotated = keldysh_rotate(pm_term; contour, basis)
            result = _add_qexpr(result, rotated)
        end
    end
    return split_action(result)
end

function _jump_fermion_parity(J::QExpr)::Int
    isempty(J.terms) && return 1
    p0 = isodd(count(is_fermionic, J.terms[1].first.fields)) ? -1 : 1
    for i in 2:length(J.terms)
        pi = isodd(count(is_fermionic, J.terms[i].first.fields)) ? -1 : 1
        pi == p0 || throw(
            ArgumentError(
                "lindblad_action requires a jump operator of definite Grassmann parity"
            ),
        )
    end
    return p0
end

function _is_pure_scalar_qexpr(e::QExpr)::Bool
    isempty(e.terms) && return true
    return all(isempty(m.fields) for (m, _) in e.terms)
end

function _validate_jump_pair(L_op, rate)
    J = qexpr(L_op)
    R = qexpr(rate)
    if _is_pure_scalar_qexpr(J) && !_is_pure_scalar_qexpr(R)
        throw(
            ArgumentError(
                "jump operator and rate appear reversed (got scalar `$(L_op)` as operator and field expression `$(rate)` as rate); use operator-first `L => γ` / `lindblad_action(L, γ)`",
            ),
        )
    end
    if !_is_pure_scalar_qexpr(R)
        throw(ArgumentError("dissipation rate must be a scalar expression, got $(rate)"))
    end
    return J, R
end

"""
    lindblad_action(L => rate, ...; contour=KeldyshContour(), basis=default_basis(contour)) -> Action

Action of Markovian dissipation with jump operators `L` and their rates (operator first).
Same as `keldysh_action(0; jump_ops=[L => rate, ...])`. The time order of `L` and `L†` is built
in, so loss leaves the vacuum alone.
"""
function lindblad_action(
    jumps::Pair...;
    contour::ContourArg=KeldyshContour(),
    basis::ContourBasisArg=default_basis(as_contour(contour)),
)::Action
    return keldysh_action(0; contour, basis, jump_ops=jumps)
end

function dissipator(
    L_op, rate, contour::AbstractContour, basis::AbstractContourBasis
)::QExpr
    J, R = _validate_jump_pair(L_op, rate)
    iszero(J) && return zero(QExpr)
    parity = _jump_fermion_parity(J)

    J_plus = at_branch(J, Forward)
    J_minus = at_branch(J, Backward)
    # Apply Hermitian conjugation BEFORE contour rotation so barred `-` branches keep exact signs.
    J_plus_dag = adjoint(J_plus)
    J_minus_dag = adjoint(J_minus)

    r_minus = Regularization.Minus
    r_plus = Regularization.Plus

    J_plus_m = _apply_reg(J_plus, r_minus)
    J_plus_p = _apply_reg(J_plus, r_plus)
    J_minus_p = _apply_reg(J_minus, r_plus)

    contour_L =
        ComplexRationals(0, 1 // 2) *
        R *
        (
            (J_plus_dag - J_minus_dag) * J_plus_m -
            parity * (J_plus_p - J_minus_p) * J_minus_dag
        )
    rotated = keldysh_rotate(contour_L; contour, basis)
    return _normalize_nonpoly_qexpr(rotated)
end

function _normalize_nonpoly_qexpr(e::QExpr)::QExpr
    has_nonpoly = false
    for (_, w) in e.terms
        for (_, c) in w.terms
            if !(c.tail isa ExactScalars.Poly) && !iszero(c)
                has_nonpoly = true
                break
            end
        end
        has_nonpoly && break
    end
    has_nonpoly || return e
    out = Pair{FieldMonomial,WeightExpr}[]
    sizehint!(out, length(e.terms))
    for (m, w) in e.terms
        wterms = Pair{FactorKey,Coeff}[]
        sizehint!(wterms, length(w.terms))
        for (fk, c) in w.terms
            nc = if !(c.tail isa ExactScalars.Poly) && !iszero(c)
                s = SymbolicUtils.expand(SymbolicUtils.simplify(ExactScalars.to_symbolic(c)))
                ExactScalars.ExactScalar(s)
            else
                c
            end
            iszero(nc) || push!(wterms, fk => nc)
        end
        nw = WeightExpr(wterms)
        iszero(nw) || push!(out, m => nw)
    end
    return QExpr(out, e.contour)
end

"""No `calculus` was passed."""
struct UnspecifiedCalculus end

"""
    msrj_action(drift, noise; field, calculus) -> Action

Martin-Siggia-Rose-Janssen action of the Langevin equation ``∂_t φ = drift + η`` with
``⟨η(x)η(x')⟩ = noise\\, δ(x - x')``:

```math
S = \\int \\Bigl[ \\tilde\\phi (\\partial_t \\phi - \\mathrm{drift})
    + \\frac{i}{2} \\tilde\\phi \\, \\mathrm{noise} \\, \\tilde\\phi \\Bigr].
```

Fields are written without a branch and mean the classical component. `calculus` is `Ito` or
`Stratonovich`; it is needed if and only if `noise` depends on a field. A Stratonovich equation
is converted to its Itô form, `drift + ∂(noise)/∂φ / 4`.
"""
function msrj_action(
    drift,
    noise;
    field::FieldFamily,
    calculus::Union{UnspecifiedCalculus,StochasticCalculus.T}=UnspecifiedCalculus(),
)::Action
    drift_expr = bind_classical(qexpr(drift))
    noise_expr = bind_classical(qexpr(noise))
    is_multiplicative = any(((mono, _),) -> !isempty(mono.fields), noise_expr.terms)
    is_multiplicative &&
        calculus isa UnspecifiedCalculus &&
        throw(
            ArgumentError(
                "msrj_action: the noise depends on a field, so pass calculus=Ito or calculus=Stratonovich",
            ),
        )
    if is_multiplicative && calculus === StochasticCalculus.Stratonovich
        drift_expr = drift_expr + (1 // 4) * diff(noise_expr, field[Classical])
    end
    response = qexpr(field[Quantum])
    S =
        response * (partial(field[Classical], :t) - drift_expr) +
        ComplexRationals(0, 1 // 2) * response * noise_expr * response
    cm = contour_meta(KeldyshContour(), AsymmetricRAK(); is_fermion=false, is_real=true)
    return split_action(QExpr(S.terms, cm))
end

"""Every field without a branch becomes its classical component."""
function bind_classical(e::QExpr)::QExpr
    raw = Pair{FieldMonomial,WeightExpr}[]
    for (mono, w) in e.terms
        fields = map(mono.fields) do a
            return is_unbranched(a.branch) ? reconstruct_atom(a; branch=ROTATED_SECOND) : a
        end
        sign, sorted = _make_field_monomial(fields)
        push!(raw, sorted => (sign == 1 ? w : -w))
    end
    return QExpr(raw, e.contour)
end
