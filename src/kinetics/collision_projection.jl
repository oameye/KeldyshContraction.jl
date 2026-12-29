"""
Explicit finite-dimensional projection basis for a background-linearized collision operator.

The left tuple stores observable/test-function descriptors and the right tuple stores perturbation
basis descriptors. Tuples keep heterogeneous user descriptors concrete and inspectable without
assuming that the two bases coincide.
"""
struct CollisionProjectionBasis{L<:Tuple,R<:Tuple}
    left::L
    right::R
end

"""Return the explicit left test-function basis."""
left_projection_basis(basis::CollisionProjectionBasis) = basis.left

"""Return the explicit right perturbation basis."""
right_perturbation_basis(basis::CollisionProjectionBasis) = basis.right

"""
Typed map from one right-basis descriptor and occupation variation channel to its amplitude.

The evaluator is deliberately user supplied: the collision compiler does not assume a trap model,
phase-space closure, equilibrium ansatz, or numerical quadrature.
"""
struct CollisionPerturbationClosure{V<:Number,F}
    evaluator::F
end

function CollisionPerturbationClosure(evaluator::F, ::Type{V}) where {V<:Number,F}
    return CollisionPerturbationClosure{V,F}(evaluator)
end

"""Evaluate one right-basis perturbation on an exact occupation variation channel."""
function perturbation_amplitude(
    closure::CollisionPerturbationClosure{V}, right, atom::OccupationAtom
)::V where {V<:Number}
    return convert(V, closure.evaluator(right, atom))
end

"""
Typed left projection functional for one already-closed collision-response channel.

Its evaluator receives `(left, sector, atom, response)`, where `sector` is the inspectable sector
key of the supplied response representation and `response` is the exact background response
coefficient multiplied by the right-basis amplitude. The functional may then perform a moment
closure or another explicit downstream projection. No such rule is hidden in this type.

!!! warning "Scope"
    The coefficient `c_{s,a}` was evaluated at a supplied `OccupationBackground`, which replaces
    every occupation atom by one scalar. An analytic phase-space integral inside the functional
    is therefore exact only for a momentum-independent background; otherwise the functional acts
    pointwise at one fixed phase-space point. For momentum-dependent backgrounds integrated
    over loop momenta, use [`MomentumOccupationBackground`](@ref) and
    [`MomentumProjectionFunctional`](@ref).
"""
struct CollisionProjectionFunctional{V<:Number,F}
    evaluator::F
end

function CollisionProjectionFunctional(evaluator::F, ::Type{V}) where {V<:Number,F}
    return CollisionProjectionFunctional{V,F}(evaluator)
end

"""Apply the explicit left projection functional to one closed response channel."""
function project_collision_channel(
    functional::CollisionProjectionFunctional{V},
    left,
    sector,
    atom::OccupationAtom,
    response,
)::V where {V<:Number}
    return convert(V, functional.evaluator(left, sector, atom, response))
end

"""
Finite-dimensional projected collision matrix with explicit left and right bases.

Rows correspond to `left_projection_basis`, columns to `right_perturbation_basis`. The matrix may
contain numerical or symbolic scalar values. This representation makes no assumption that a later
finite-width projected operator is frequency independent.
"""
struct ProjectedCollisionMatrix{V<:Number,L<:Tuple,R<:Tuple}
    left::L
    right::R
    values::Matrix{V}
end

left_projection_basis(projected::ProjectedCollisionMatrix) = projected.left
right_perturbation_basis(projected::ProjectedCollisionMatrix) = projected.right
"""
    matrix(projected::ProjectedCollisionMatrix)

Return the values `K_ij` of a projected collision matrix. Rows are indexed by
`left_projection_basis(projected)` and columns by `right_perturbation_basis(projected)`.
"""
matrix(projected::ProjectedCollisionMatrix) = projected.values

function Base.isequal(a::ProjectedCollisionMatrix, b::ProjectedCollisionMatrix)
    return isequal(a.left, b.left) &&
           isequal(a.right, b.right) &&
           isequal(a.values, b.values)
end
Base.:(==)(a::ProjectedCollisionMatrix, b::ProjectedCollisionMatrix) = isequal(a, b)
function Base.hash(p::ProjectedCollisionMatrix, h::UInt)
    return hash(ProjectedCollisionMatrix, hash((p.left, p.right, p.values), h))
end

function _assemble_projected_matrix(
    entry_fn::F, basis::CollisionProjectionBasis{L,R}, ::Type{V}
)::ProjectedCollisionMatrix{V,L,R} where {F,L<:Tuple,R<:Tuple,V<:Number}
    left = left_projection_basis(basis)
    right = right_perturbation_basis(basis)
    rows = map(l -> map(r -> entry_fn(l, r), right), left)
    values = Matrix{V}(undef, length(left), length(right))
    for i in eachindex(rows), j in eachindex(right)
        values[i, j] = rows[i][j]
    end
    return ProjectedCollisionMatrix{V,L,R}(left, right, values)
end

function _projected_channel_entry(
    terms,
    left,
    right,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
)::V where {V<:Number}
    entry = zero(V)
    for (sector, linearization) in terms
        for (atom, coefficient) in linearization
            amplitude = perturbation_amplitude(closure, right, atom)
            iszero(amplitude) && continue
            entry += project_collision_channel(
                functional, left, sector, atom, coefficient * amplitude
            )
        end
    end
    return entry
end

"""
    projected_collision_matrix(kernel_or_response, basis, closure, functional)

Assemble the finite-dimensional projection `K_ij` of a background-linearized collision operator
onto an explicit [`CollisionProjectionBasis`](@ref).

Supports:
- strict-QP `BackgroundLinearizedCollisionKernel` with `CollisionPerturbationClosure` and
  `CollisionProjectionFunctional` (pointwise or momentum-independent background);
- momentum-dependent `LinearizedCollisionIntegrandKernel` with `MomentumPerturbationClosure`
  and `MomentumProjectionFunctional` (phase-space integration after pointwise evaluation);
- finite-width `FiniteWidthCollisionLinearization` and `ExternalSpectralCollisionLinearization`
  (rejected if unresolved finite-width offset or distribution sectors remain).

The phase-space projection, trap model, and quadrature rule remain explicit and user supplied.
"""
function projected_collision_matrix(
    kernel::BackgroundLinearizedCollisionKernel,
    basis::CollisionProjectionBasis,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional{V},
) where {V<:Number}
    terms = background_linearized_collision_terms(kernel)
    return _assemble_projected_matrix(
        (left, right) -> _projected_channel_entry(terms, left, right, closure, functional),
        basis,
        V,
    )
end

function int_matrix_det(cols::Vector{Vector{Int}})::Int
    m = length(cols)
    m == 0 && return 1
    m == 1 && return cols[1][1]
    if m == 2
        return cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1]
    elseif m == 3
        a, b, c = cols[1][1], cols[2][1], cols[3][1]
        d, e, f = cols[1][2], cols[2][2], cols[3][2]
        g, h, i = cols[1][3], cols[2][3], cols[3][3]
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    end
    # Fallback exact rational Gaussian elimination for m >= 4
    M = Rational{Int}[cols[j][i] // 1 for i in 1:m, j in 1:m]
    det_val = 1 // 1
    for k in 1:m
        piv = findfirst(r -> !iszero(M[r, k]), k:m)
        piv === nothing && return 0
        pr = k + piv - 1
        if pr != k
            for c in k:m
                M[k, c], M[pr, c] = M[pr, c], M[k, c]
            end
            det_val = -det_val
        end
        pv = M[k, k]
        det_val *= pv
        for r in (k + 1):m
            fac = M[r, k] / pv
            iszero(fac) && continue
            for c in k:m
                M[r, c] -= fac * M[k, c]
            end
        end
    end
    return denominator(det_val) == 1 ? numerator(det_val) : 0
end

function apply_full_basis_transform(
    lm::LinearMomentum, cols::Vector{Vector{Int}}
)::LinearMomentum
    m = length(cols)
    coeffs = zeros(MomentumCoefficient, m)
    @inbounds for j in 1:m
        cj = lm[j]
        iszero(cj) && continue
        col = cols[j]
        for i in 1:m
            coeffs[i] += cj * col[i]
        end
    end
    return LinearMomentum(coeffs)
end

function transform_energy_form_full(
    ef::EnergyForm{S}, cols::Vector{Vector{Int}}
)::EnergyForm{S} where {S<:Statistics}
    terms = Pair{DispersionAtom{S},EnergyCoefficient}[]
    for (atom, c) in ef
        push!(
            terms,
            DispersionAtom(atom.family, apply_full_basis_transform(atom.momentum, cols)) =>
                c,
        )
    end
    return _canonical_energy_form(terms, ef.basis_size)
end

function transform_occ_mono_full(
    mono::OccupationMonomial{S}, cols::Vector{Vector{Int}}
)::OccupationMonomial{S} where {S<:Statistics}
    atoms = OccupationAtom{S}[
        OccupationAtom(atom.family, apply_full_basis_transform(atom.momentum, cols)) for
        atom in mono
    ]
    return OccupationMonomial{S}(stable_sort!(atoms), Val(:raw))
end

function transform_support_full(
    supp::FrequencySupport{S}, cols::Vector{Vector{Int}}
)::Tuple{FrequencySupport{S},Rational{Int}} where {S<:Statistics}
    shells = EnergyShell{S}[]
    pvs = PrincipalValueSupport{S}[]
    fac = 1 // 1
    for sh in supp.shells
        nsh, sf = energy_shell(transform_energy_form_full(sh.energy, cols))
        push!(shells, nsh)
        fac *= sf
    end
    for pv in supp.principal_values
        npv, pf = principal_value_support(transform_energy_form_full(pv.energy, cols))
        push!(pvs, npv)
        fac *= pf
    end
    return (FrequencySupport(shells, pvs), fac)
end

function collect_sector_momenta(
    sec::CollisionKernelSector{S}, poly::OccupationPolynomial{C,S}
)::Vector{Vector{Int}} where {C,S}
    vecs = Vector{Int}[]
    function add_lm!(lm::LinearMomentum)
        all(c -> denominator(c) == 1, lm.coefficients) || return nothing
        v = Int[numerator(c) for c in lm.coefficients]
        all(iszero, v) && return nothing
        # Canonicalize sign up to ±v so each ray appears once
        first_nz = findfirst(!iszero, v)
        if v[first_nz] < 0
            v = -v
        end
        v in vecs || push!(vecs, v)
        return nothing
    end
    for (mono, _) in poly
        for atom in mono
            add_lm!(atom.momentum)
        end
    end
    supp = frequency_support(sec)
    for sh in supp.shells
        for (atom, _) in sh.energy
            add_lm!(atom.momentum)
        end
    end
    for pv in supp.principal_values
        for (atom, _) in pv.energy
            add_lm!(atom.momentum)
        end
    end
    return vecs
end

function enumerate_support_preserving_unimodular(
    sec::CollisionKernelSector{S}, poly::OccupationPolynomial{C,S}
)::Vector{Tuple{Vector{Vector{Int}},Rational{Int}}} where {C,S}
    basis = momentum_basis(sec)
    m = length(basis)
    (m == 0 || m > 3) && return Tuple{Vector{Vector{Int}},Rational{Int}}[]
    cands = collect_sector_momenta(sec, poly)
    length(cands) > 6 && return Tuple{Vector{Vector{Int}},Rational{Int}}[]
    supp = frequency_support(sec)
    kin = kinematic_factor(sec)
    # Require trivial kinematic factor for exchange-symmetrized conservation check
    (length(kin) == 1 && isempty(first(only(kin)))) ||
        return Tuple{Vector{Vector{Int}},Rational{Int}}[]

    out = Tuple{Vector{Vector{Int}},Rational{Int}}[]
    nc = length(cands)
    if m == 1
        for i1 in 1:nc, s1 in (1, -1)
            cols = Vector{Int}[s1 .* cands[i1]]
            abs(int_matrix_det(cols)) == 1 || continue
            ts, fac = transform_support_full(supp, cols)
            ts == supp && push!(out, (cols, fac))
        end
    elseif m == 2
        for i1 in 1:nc, i2 in 1:nc
            i1 == i2 && continue
            for s1 in (1, -1), s2 in (1, -1)
                cols = Vector{Int}[s1 .* cands[i1], s2 .* cands[i2]]
                abs(int_matrix_det(cols)) == 1 || continue
                ts, fac = transform_support_full(supp, cols)
                ts == supp && push!(out, (cols, fac))
            end
        end
    elseif m == 3
        for i1 in 1:nc, i2 in 1:nc, i3 in 1:nc
            (i1 == i2 || i1 == i3 || i2 == i3) && continue
            abs(int_matrix_det(Vector{Int}[cands[i1], cands[i2], cands[i3]])) == 1 ||
                continue
            for s1 in (1, -1), s2 in (1, -1), s3 in (1, -1)
                cols = Vector{Int}[s1 .* cands[i1], s2 .* cands[i2], s3 .* cands[i3]]
                ts, fac = transform_support_full(supp, cols)
                ts == supp && push!(out, (cols, fac))
            end
        end
    end
    return out
end

function lookup_energy_coeff(
    ef::EnergyForm{S}, atom::DispersionAtom{S}
)::EnergyCoefficient where {S}
    for (a, c) in ef.terms
        isequal(a, atom) && return c
    end
    return zero(EnergyCoefficient)
end

function energy_form_in_shell_span(
    ef::EnergyForm{S}, shells::Vector{EnergyShell{S}}
)::Bool where {S<:Statistics}
    iszero(ef) && return true
    isempty(shells) && return false
    # Check if ef is a scalar multiple of any shell energy (e.g. Δε = ε_k + ε_1 - ε_2 - ε_3)
    for sh in shells
        length(ef) == length(sh.energy) || continue
        ratio = nothing
        matched = true
        for (atom, c) in ef
            sc = lookup_energy_coeff(sh.energy, atom)
            if iszero(sc)
                matched = false
                break
            end
            r = c / sc
            if ratio === nothing
                ratio = r
            elseif ratio != r
                matched = false
                break
            end
        end
        matched && ratio !== nothing && return true
    end
    return false
end

function enumerate_support_mapping_unimodular(
    src_sec::CollisionKernelSector{S},
    src_poly::OccupationPolynomial{C,S},
    target_supp::FrequencySupport{S},
)::Vector{Tuple{Vector{Vector{Int}},Rational{Int}}} where {C,S}
    basis = momentum_basis(src_sec)
    nb = length(basis)
    (nb == 0 || nb > 3) && return Tuple{Vector{Vector{Int}},Rational{Int}}[]
    src_supp = frequency_support(src_sec)
    cand_set = Set{Vector{Int}}()
    for v in collect_sector_momenta(src_sec, src_poly)
        push!(cand_set, v)
        push!(cand_set, -v)
    end
    for sh in target_supp.shells
        for (atom, _) in sh.energy
            all(c -> denominator(c) == 1, atom.momentum.coefficients) || continue
            v = Int[Int(numerator(c)) for c in atom.momentum.coefficients]
            push!(cand_set, v)
            push!(cand_set, -v)
        end
    end
    for pv in target_supp.principal_values
        for (atom, _) in pv.energy
            all(c -> denominator(c) == 1, atom.momentum.coefficients) || continue
            v = Int[Int(numerator(c)) for c in atom.momentum.coefficients]
            push!(cand_set, v)
            push!(cand_set, -v)
        end
    end
    for i in 1:nb
        e = zeros(Int, nb)
        e[i] = 1
        push!(cand_set, e)
        push!(cand_set, -e)
    end
    cands = collect(cand_set)
    length(cands) > 24 && return Tuple{Vector{Vector{Int}},Rational{Int}}[]
    out = Tuple{Vector{Vector{Int}},Rational{Int}}[]
    cols = Vector{Vector{Int}}(undef, nb)
    function _dfs(depth::Int)
        if depth > nb
            d = int_matrix_det(cols)
            (d == 1 || d == -1) || return nothing
            tsupp, fac = transform_support_full(src_supp, cols)
            if isequal(tsupp, target_supp)
                push!(out, (copy(cols), fac))
            end
            return nothing
        end
        for v in cands
            cols[depth] = v
            _dfs(depth + 1)
        end
        return nothing
    end
    _dfs(1)
    return out
end

function is_zero_moment_integrand(
    moment::Union{NumberMoment,EnergyMoment}, kernel::CollisionKernel{C,S}
)::Bool where {C,S}
    isempty(kernel.terms) && return true
    target = target_family(kernel)

    # Group sectors by (parameter, momentum_basis, kinematic_factor) so orbit-equivalent
    # sectors (such as Beliaev-Landau 1<->2 and 2<->1) cancel together under ∫ dk ∫ dq.
    GroupKey = Tuple{ParameterMonomial,MomentumBasis,MomentumPolynomial{ComplexRationals}}
    groups = Dict{
        GroupKey,Vector{Pair{CollisionKernelSector{S},OccupationPolynomial{C,S}}}
    }()
    for (sec, poly) in kernel.terms
        iszero(poly) && continue
        gk = (parameters(sec), momentum_basis(sec), kinematic_factor(sec))
        push!(
            get!(groups, gk, Pair{CollisionKernelSector{S},OccupationPolynomial{C,S}}[]),
            sec => poly,
        )
    end

    for group in values(groups)
        # Partition group into unimodular support-equivalence orbits
        remaining = copy(group)
        while !isempty(remaining)
            rep_sec, rep_poly = popfirst!(remaining)
            target_supp = frequency_support(rep_sec)
            orbit_members = Tuple{
                CollisionKernelSector{S},
                OccupationPolynomial{C,S},
                Vector{Tuple{Vector{Vector{Int}},Rational{Int}}},
            }[]
            rep_tr = enumerate_support_preserving_unimodular(rep_sec, rep_poly)
            isempty(rep_tr) && return false
            push!(orbit_members, (rep_sec, rep_poly, rep_tr))
            still_rem = Pair{CollisionKernelSector{S},OccupationPolynomial{C,S}}[]
            for (sec, poly) in remaining
                if length(frequency_support(sec).shells) == length(target_supp.shells) &&
                    length(frequency_support(sec).principal_values) ==
                   length(target_supp.principal_values)
                    trs = enumerate_support_mapping_unimodular(sec, poly, target_supp)
                    if !isempty(trs)
                        push!(orbit_members, (sec, poly, trs))
                        continue
                    end
                end
                push!(still_rem, sec => poly)
            end
            remaining = still_rem

            if moment isa NumberMoment
                acc = Dict{OccupationMonomial{S},ComplexRationals}()
                for (_, poly, trs) in orbit_members
                    w_inv = convert(ComplexRationals, 1 // length(trs))
                    for (cols, fac) in trs
                        sf = convert(ComplexRationals, fac) * w_inv
                        for (mono, coeff) in poly
                            tmono = transform_occ_mono_full(mono, cols)
                            val = convert(ComplexRationals, coeff) * sf
                            acc[tmono] = get(acc, tmono, zero(ComplexRationals)) + val
                        end
                    end
                end
                all(iszero, values(acc)) || return false
            else
                # EnergyMoment: sum_members (1/|T_m|) sum_T coeff(T) * ε(T(k)) * T(mono) ≡ 0 mod δ(Δε)
                acc_re = Dict{OccupationMonomial{S},Dict{DispersionAtom{S},Rational{Int}}}()
                acc_im = Dict{OccupationMonomial{S},Dict{DispersionAtom{S},Rational{Int}}}()
                for (sec, poly, trs) in orbit_members
                    ext_idx = _external_basis_index(
                        momentum_basis(sec), external_wigner_momentum(sec)
                    )
                    ext_e = EnergyForm(
                        DispersionAtom(target, basis_momentum(momentum_basis(sec), ext_idx))
                    )
                    w_inv = 1 // length(trs)
                    for (cols, fac) in trs
                        te = transform_energy_form_full(ext_e, cols)
                        sf = convert(ComplexRationals, fac * w_inv)
                        for (mono, coeff) in poly
                            tmono = transform_occ_mono_full(mono, cols)
                            cv = convert(ComplexRationals, coeff) * sf
                            re_v = real(cv)
                            im_v = imag(cv)
                            if !iszero(re_v)
                                d = get!(acc_re, tmono) do
                                    return Dict{DispersionAtom{S},Rational{Int}}()
                                end
                                for (da, ec) in te
                                    d[da] = get(d, da, 0 // 1) + re_v * ec
                                end
                            end
                            if !iszero(im_v)
                                d = get!(acc_im, tmono) do
                                    return Dict{DispersionAtom{S},Rational{Int}}()
                                end
                                for (da, ec) in te
                                    d[da] = get(d, da, 0 // 1) + im_v * ec
                                end
                            end
                        end
                    end
                end
                shells = target_supp.shells
                nb = Int16(length(momentum_basis(rep_sec)))
                for d in values(acc_re)
                    ef = _canonical_energy_form(
                        Pair{DispersionAtom{S},EnergyCoefficient}[
                            k => v for (k, v) in d if !iszero(v)
                        ],
                        nb,
                    )
                    energy_form_in_shell_span(ef, shells) || return false
                end
                for d in values(acc_im)
                    ef = _canonical_energy_form(
                        Pair{DispersionAtom{S},EnergyCoefficient}[
                            k => v for (k, v) in d if !iszero(v)
                        ],
                        nb,
                    )
                    energy_form_in_shell_span(ef, shells) || return false
                end
            end
        end
    end
    return true
end

Base.iszero(p::CollisionMomentProjection) = iszero(projected_collision(p))
function Base.iszero(p::CollisionMomentProjection{NumberMoment,<:CollisionKernel})::Bool
    return is_zero_moment_integrand(NumberMoment(), projected_collision(p))
end
function Base.iszero(p::CollisionMomentProjection{EnergyMoment,<:CollisionKernel})::Bool
    return is_zero_moment_integrand(EnergyMoment(), projected_collision(p))
end
