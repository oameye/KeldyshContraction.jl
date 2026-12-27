# First-class Keldysh contour rotation and automatic Trotter regularization:
# - DefaultBasis, SymmetricRAK, AsymmetricRAK, LarkinOvchinnikov, MajoranaRAK
# - keldysh_rotate(expr; basis=DefaultBasis())
# - coherent_action(H_int; basis=DefaultBasis())
# - lindblad_action(L_op; rate=1, basis=DefaultBasis(), regularise=true)
# - contour_action(H_int; jump_ops=(), basis=DefaultBasis(), regularise=true)

"""Abstract supertype for Keldysh contour rotation bases."""
abstract type AbstractKeldyshBasis end

"""
    DefaultBasis()

Standard per-field Keldysh rotation basis: [`SymmetricRAK`](@ref) for complex and real
bosons, [`LarkinOvchinnikov`](@ref) for complex fermions, and [`MajoranaRAK`](@ref) for
Majorana fermions.
"""
struct DefaultBasis <: AbstractKeldyshBasis end

"""
    SymmetricRAK()

Symmetric bosonic Keldysh rotation:
`ϕ_± = (ϕ_c ± ϕ_q) / √2`, `ϕ̄_± = (ϕ̄_c ± ϕ̄_q) / √2`.
"""
struct SymmetricRAK <: AbstractKeldyshBasis end

"""
    AsymmetricRAK()

Asymmetric bosonic Keldysh rotation (Mikheev et al. SM Eq. 9):
`ϕ_± = ϕ_c ± (1//2) ϕ_q`, `ϕ̄_± = ϕ̄_c ± (1//2) ϕ̄_q`.
"""
struct AsymmetricRAK <: AbstractKeldyshBasis end

"""
    LarkinOvchinnikov()

Fermionic Larkin-Ovchinnikov rotation:
`ψ_± = (ψ_1 ± ψ_2) / √2`, `ψ̄_± = (ψ̄_2 ± ψ̄_1) / √2` (i.e. `ψ̄_+ = (ψ̄_1 + ψ̄_2)/√2`,
`ψ̄_- = (ψ̄_2 - ψ̄_1)/√2`).
"""
struct LarkinOvchinnikov <: AbstractKeldyshBasis end

"""
    MajoranaRAK()

Symmetric rotation for self-conjugate Majorana fermions:
`η_± = (η_1 ± η_2) / √2`.
"""
struct MajoranaRAK <: AbstractKeldyshBasis end

function _rotate_cfield(cf::CFieldAtom, basis::AbstractKeldyshBasis)::QExpr
    (cf.branch === FieldBranch.Forward || cf.branch === FieldBranch.Backward) ||
        return qexpr(cf)
    s = cf.branch === FieldBranch.Forward ? 1 : -1
    cf_c = CFieldAtom(
        cf.family, cf.orientation, FieldBranch.Second, copy(cf.indices), cf.coord, cf.deriv
    )
    cf_q = CFieldAtom(
        cf.family, cf.orientation, FieldBranch.First, copy(cf.indices), cf.coord, cf.deriv
    )
    if basis isa AsymmetricRAK
        return qexpr(cf_c) + (s * (1 // 2)) * qexpr(cf_q)
    else
        return INV_SQRT2 * (qexpr(cf_c) + s * qexpr(cf_q))
    end
end

function _rotate_field_atom(a::FieldAtom, basis::AbstractKeldyshBasis)::QExpr
    (a.branch === FieldBranch.Forward || a.branch === FieldBranch.Backward) ||
        return qexpr(a)
    is_fwd = a.branch === FieldBranch.Forward
    a1 = reconstruct_atom(a; branch=FieldBranch.First)   # Quantum (Boson) or One (Fermion)
    a2 = reconstruct_atom(a; branch=FieldBranch.Second)  # Classical (Boson) or Two (Fermion)

    if is_bosonic(a)
        if basis isa AsymmetricRAK
            s = is_fwd ? (1 // 2) : (-1 // 2)
            return qexpr(a2) + s * qexpr(a1)
        else
            # SymmetricRAK / DefaultBasis
            s = is_fwd ? 1 : -1
            return INV_SQRT2 * (qexpr(a2) + s * qexpr(a1))
        end
    else
        # Fermion
        if a.real || basis isa MajoranaRAK
            # η_± = (η_1 ± η_2) / √2
            s = is_fwd ? 1 : -1
            return INV_SQRT2 * (qexpr(a1) + s * qexpr(a2))
        else
            # Larkin-Ovchinnikov:
            # ψ_+ = (ψ_1 + ψ_2) / √2,   ψ_- = (ψ_1 - ψ_2) / √2
            # ψ̄_+ = (ψ̄_1 + ψ̄_2) / √2,  ψ̄_- = (ψ̄_2 - ψ̄_1) / √2
            if a.orientation === Orientation.Unbarred
                return if is_fwd
                    INV_SQRT2 * (qexpr(a1) + qexpr(a2))
                else
                    INV_SQRT2 * (qexpr(a1) - qexpr(a2))
                end
            else
                return if is_fwd
                    INV_SQRT2 * (qexpr(a1) + qexpr(a2))
                else
                    INV_SQRT2 * (qexpr(a2) - qexpr(a1))
                end
            end
        end
    end
end

function _lift_to_branch(e::QExpr, branch::FieldBranch.T)::QExpr
    raw = QTermExpr[]
    sizehint!(raw, length(e.terms))
    for t in e.terms
        new_cfs = CFieldAtom[
            CFieldAtom(
                cf.family,
                cf.orientation,
                cf.branch === FieldBranch.Unbranched ? branch : cf.branch,
                copy(cf.indices),
                cf.coord,
                cf.deriv,
            ) for cf in t.scalars.cfields
        ]
        sort!(new_cfs)
        new_fs = FieldAtom[
            reconstruct_atom(
                fa; branch=(fa.branch === FieldBranch.Unbranched ? branch : fa.branch)
            ) for fa in t.fields
        ]
        sc = ScalarMonomial(
            t.scalars.params,
            new_cfs,
            t.scalars.dimpoly,
            t.scalars.tensors,
            t.scalars.kernels,
        )
        push!(raw, _make_qterm(t.coeff, sc, new_fs))
    end
    return QExpr(raw)
end

function _apply_reg(e::QExpr, reg::Regularisation.T)::QExpr
    reg === Regularisation.Zero && return e
    raw = QTermExpr[]
    sizehint!(raw, length(e.terms))
    for t in e.terms
        new_fs = FieldAtom[
            reconstruct_atom(fa; reg=(fa.reg === Regularisation.Zero ? reg : fa.reg)) for
            fa in t.fields
        ]
        push!(raw, _make_qterm(t.coeff, t.scalars, new_fs))
    end
    return QExpr(raw)
end

"""
    keldysh_rotate(expr; basis=DefaultBasis())

Rotate all `Forward` (`+`) and `Backward` (`-`) contour fields in `expr` into the rotated
Keldysh basis (`Classical`/`Quantum` for bosons, `One`/`Two` for fermions) using exact
`Sqrt2{ComplexRationals}` arithmetic.
"""
function keldysh_rotate(expr; basis::AbstractKeldyshBasis=DefaultBasis())::QExpr
    e = qexpr(expr)
    result = zero(QExpr)
    for t in e.terms
        acc = qexpr(t.coeff)
        if !isempty(t.scalars.params) ||
            !isone(t.scalars.dimpoly) ||
            !isempty(t.scalars.tensors) ||
            !isempty(t.scalars.kernels)
            sc = ScalarMonomial(
                t.scalars.params,
                CFieldAtom[],
                t.scalars.dimpoly,
                t.scalars.tensors,
                t.scalars.kernels,
            )
            acc = _mul_qexpr(
                acc, QExpr(QTermExpr[QTermExpr(one(ExactScalar), sc, FieldAtom[])])
            )
        end
        for cf in t.scalars.cfields
            acc = _mul_qexpr(acc, _rotate_cfield(cf, basis))
        end
        for fa in t.fields
            acc = _mul_qexpr(acc, _rotate_field_atom(fa, basis))
        end
        result = _add_qexpr(result, acc)
    end
    return result
end

"""
    coherent_action(H_int; basis=DefaultBasis())

Build the rotated Keldysh interaction Lagrangian `L_int = -(H_+ - H_-)` from a microscopic
interaction Hamiltonian `H_int`.
"""
function coherent_action(H_int; basis::AbstractKeldyshBasis=DefaultBasis())::QExpr
    h = qexpr(H_int)
    h_plus = _lift_to_branch(h, FieldBranch.Forward)
    h_minus = _lift_to_branch(h, FieldBranch.Backward)
    return keldysh_rotate(-(h_plus - h_minus); basis)
end

function _jump_fermion_parity(J::QExpr)::Int
    isempty(J.terms) && return 1
    p0 = isodd(count(is_fermionic, J.terms[1].fields)) ? -1 : 1
    for i in 2:length(J.terms)
        pi = isodd(count(is_fermionic, J.terms[i].fields)) ? -1 : 1
        pi == p0 || throw(
            ArgumentError(
                "lindblad_action requires a jump operator of definite Grassmann parity"
            ),
        )
    end
    return p0
end

"""
    lindblad_action(L_op; rate=1, basis=DefaultBasis(), regularise=true)

Build the rotated dissipative Keldysh action for a Markovian Lindblad jump operator `L_op`
with dissipation rate `rate` and automatic Grassmann parity and Trotter time-step
regularization (`Plus`/`Minus` shifts).

For even-parity jump operators (`ϕ^2`, `ψ ∂_x ψ`) with `regularise=true`, this generates
the exact Trotter-ordered contour action
`(i / 2) * rate * [(J_+† - J_-†) J_+^{(-)} - (J_+^{(+)} - J_-^{(+)}) J_-†]`.
"""
function lindblad_action(
    L_op, rate; basis::AbstractKeldyshBasis=DefaultBasis(), regularise::Bool=true
)::QExpr
    return lindblad_action(L_op; rate, basis, regularise)
end

function lindblad_action(
    L_op; rate=1, basis::AbstractKeldyshBasis=DefaultBasis(), regularise::Bool=true
)::QExpr
    J = qexpr(L_op)
    iszero(J) && return zero(QExpr)
    parity = _jump_fermion_parity(J)

    J_plus = _lift_to_branch(J, FieldBranch.Forward)
    J_minus = _lift_to_branch(J, FieldBranch.Backward)
    # Apply Hermitian conjugation BEFORE contour rotation so barred `-` branches keep exact signs.
    J_plus_dag = adjoint(J_plus)
    J_minus_dag = adjoint(J_minus)

    r_minus = regularise ? Regularisation.Minus : Regularisation.Zero
    r_plus = regularise ? Regularisation.Plus : Regularisation.Zero

    J_plus_m = _apply_reg(J_plus, r_minus)
    J_plus_p = _apply_reg(J_plus, r_plus)
    J_minus_p = _apply_reg(J_minus, r_plus)

    contour_L =
        ComplexRationals(0, 1 // 2) *
        qexpr(rate) *
        (
            (J_plus_dag - J_minus_dag) * J_plus_m -
            parity * (J_plus_p - J_minus_p) * J_minus_dag
        )
    return keldysh_rotate(contour_L; basis)
end

"""
    contour_action(H_int; jump_ops=(), basis=DefaultBasis(), regularise=true)

Build a combined coherent + dissipative Keldysh action from Hamiltonian `H_int` and an
iterable of `(rate, jump_op)` pairs.
"""
function contour_action(
    H_int; jump_ops=(), basis::AbstractKeldyshBasis=DefaultBasis(), regularise::Bool=true
)::QExpr
    acc = iszero(qexpr(H_int)) ? zero(QExpr) : coherent_action(H_int; basis)
    for (rate, L_op) in jump_ops
        acc = acc + lindblad_action(L_op; rate, basis, regularise)
    end
    return acc
end
