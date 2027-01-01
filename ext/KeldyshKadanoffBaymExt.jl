module KeldyshKadanoffBaymExt

using KadanoffBaym: KadanoffBaym, GreenFunction, SkewHermitian, kbsolve!
using KeldyshContraction:
    KeldyshContraction as KC,
    Action,
    Boson,
    ContourBlock,
    DiagramExpr,
    Fermion,
    KeldyshContour,
    Propagator,
    bar,
    self_energy
using LinearAlgebra: I, mul!

const Family = KC.FieldFamily{KC.Mixed}
const NO_PARAMETERS = KC.ParameterValues(NamedTuple())
const SelfEnergy = DiagramExpr{<:KC.AbstractDiagramRep,KC.SelfEnergyRole}
const TwoTimeFunction = GreenFunction{ComplexF64,4,Array{ComplexF64,4},SkewHermitian}

#########################
#  S₀ and Σ as numbers
#########################

"""
One line G[i, j] of a diagram. Its ends sit at the outer time t₁ or at the inner time t₂ ≤ t₁.
Its value is `symmetric (G^> + G^<) + spectral (G^> - G^<)`.
"""
struct LineFactor
    i::Int
    j::Int
    starts_outer::Bool
    ends_outer::Bool
    symmetric::Float64
    spectral::Float64
end

"""One diagram of Σ[i, j]: `weight` times its lines."""
struct SelfEnergyTerm
    i::Int
    j::Int
    weight::ComplexF64
    lines::Vector{LineFactor}
end

"""
The equation of motion `i∂ₜ G = h G + Σ G`. S₀ gives the non-Hermitian `h` and the white noise
`Σᴷ`; local diagrams add to both, and two-time diagrams give the memory integrals.
"""
struct EquationOfMotion
    h::Matrix{ComplexF64}
    noise::Matrix{ComplexF64}
    local_retarded::Vector{SelfEnergyTerm}
    local_keldysh::Vector{SelfEnergyTerm}
    memory_retarded::Vector{SelfEnergyTerm}
    memory_keldysh::Vector{SelfEnergyTerm}
end

has_memory(m::EquationOfMotion) = !(isempty(m.memory_retarded) && isempty(m.memory_keldysh))

function EquationOfMotion(
    S::Action, Σs, families::Vector{Family}, params::KC.ParameterValues
)
    h, noise = free_part(KC.free_propagator(S), families, params)
    terms = ntuple(_ -> SelfEnergyTerm[], 4)
    for Σ in Σs
        add_self_energy!(terms, Σ, families, params)
    end
    return EquationOfMotion(h, noise, terms...)
end

function dynamical_fields(P::KC.PropagatorMatrix)::Vector{Family}
    families = unique(s.family for s in P.slots)
    any(f -> f.self_conjugate, families) && throw(
        ArgumentError(
            "kbsolve! needs S₀ of first order in ∂ₜ, im * bar(ψ) * partial(ψ, :t); a real field has none",
        ),
    )
    return families
end

# Gᴿ = D⁻¹ with D = ω - h, and Gᴷ = -Gᴿ Pᴷ Gᴬ.
function free_part(P::KC.PropagatorMatrix, families::Vector{Family}, params)
    slots = [KC.line_slots(P, Propagator(f, bar(f)), KC.Retarded()) for f in families]
    classical, barred_quantum = first.(slots), last.(slots)
    for c in classical
        any(i -> P.slots[i].is_barred, KC.causal_block(P, c).classical) &&
            throw(ArgumentError("kbsolve! has no equation for the anomalous terms of S₀"))
    end
    quantum = [KC.other_branch(P, c) for c in classical]
    n = length(families)
    inverse = (zeros(ComplexF64, n, n), zeros(ComplexF64, n, n))      # ω⁰ and ω¹
    noise = zeros(ComplexF64, n, n)
    for t in KC.quadratic_form_terms(P, params)
        row = findfirst(==(t.row), barred_quantum)
        row === nothing && continue
        all(iszero, t.k_powers) ||
            throw(ArgumentError("kbsolve! takes modes, but S₀ has spatial derivatives"))
        column = findfirst(==(t.column), classical)
        if column === nothing
            column = findfirst(==(t.column), quantum)
            column === nothing && continue
            t.ω_power == 0 || throw(ArgumentError("kbsolve! needs white noise in S₀"))
            noise[row, column] -= t.value / gk_scale(P, families[row])
        else
            t.ω_power <= 1 || throw(ArgumentError("kbsolve! needs S₀ of first order in ∂ₜ"))
            inverse[t.ω_power + 1][row, column] += t.value
        end
    end
    inverse[2] ≈ I || throw(
        ArgumentError(
            "kbsolve! needs the time derivative im * bar(ψ) * partial(ψ, :t) of every field in S₀",
        ),
    )
    return -inverse[1], noise
end

function gk_scale(P::KC.PropagatorMatrix, f::Family)::Float64
    return real(KC.evaluate(KC.keldysh_scale(P, f), NO_PARAMETERS))
end

function add_self_energy!(terms, Σ::SelfEnergy, families, params)
    local_retarded, local_keldysh, memory_retarded, memory_keldysh = terms
    for (key, w) in Σ.terms
        g = key.graph
        component = KC._two_point_component(g, KC.SelfEnergyRole)
        component === KC.PropagatorComponent.Advanced && continue      # Σᴬ = (Σᴿ)†
        left, right = g.legs
        is_local = left.site == right.site
        Int(g.n_sites) == (is_local ? 1 : 2) || throw(
            ArgumentError(
                "kbsolve! takes self-energies with one vertex, or two vertices with a leg at each. Use twopi_action, or self_energy(S, n; skeleton=true)",
            ),
        )
        lines = [
            line_factor(e, left.site, families, Σ.contour) for
            e in g.edges if e.spec.component !== KC.PropagatorComponent.EqualTime
        ]
        any(l -> iszero(l.symmetric) && iszero(l.spectral), lines) && continue
        norm = KC._family_basis_norm(Σ.contour, left.field.family)
        scale = KC._ext_self_energy_scale(norm, component)
        weight = KC.evaluate(KC.scalar_weight(w, Σ.contour) * scale, params)
        term = SelfEnergyTerm(
            field_index(families, left.field.family),
            field_index(families, right.field.family),
            weight,
            lines,
        )
        if component === KC.PropagatorComponent.Retarded
            push!(is_local ? local_retarded : memory_retarded, term)
        elseif component === KC.PropagatorComponent.Keldysh
            push!(is_local ? local_keldysh : memory_keldysh, term)
        else
            throw(ArgumentError("kbsolve! needs a self-energy in a rotated Keldysh basis"))
        end
    end
    return nothing
end

function field_index(families::Vector{Family}, f)::Int
    i = findfirst(isequal(KC._to_mixed_family(f)), families)
    i === nothing && throw(ArgumentError("S₀ has no kinetic term for $(f.name)"))
    return i
end

function line_factor(e::KC.PropagatorEdge, outer_site, families, contour)::LineFactor
    e.spec.pairing === KC.PropagatorPairing.Normal ||
        throw(ArgumentError("kbsolve! has no anomalous lines, got $(KC.Line(e))"))
    KC.is_field_line(e.spec.role) ||
        throw(ArgumentError("kbsolve! has no value for the line $(KC.Line(e))"))
    isempty(KC.derivative_axes(e.src_field.deriv)) &&
    isempty(KC.derivative_axes(e.dst_field.deriv)) ||
        throw(ArgumentError("kbsolve! takes vertices without derivatives"))
    starts_outer, ends_outer = e.src_site == outer_site, e.dst_site == outer_site
    norm = KC._family_basis_norm(contour, e.src_field.family)
    scale = real(KC.evaluate(KC._edge_basis_scale(norm, e.spec.component), NO_PARAMETERS))
    symmetric = spectral = 0.0
    if e.spec.component === KC.PropagatorComponent.Keldysh
        symmetric = scale
    else
        is_retarded = e.spec.component === KC.PropagatorComponent.Retarded
        # θ(t - t'), with the time shift of the vertex for a line that starts and ends at it.
        step = if starts_outer == ends_outer
            shift = sign(KC.subtraction((e.src_field.reg, e.dst_field.reg)))
            (is_retarded ? 1 + shift : 1 - shift) / 2
        else
            Float64(is_retarded == starts_outer)
        end
        spectral = is_retarded ? scale * step : -scale * step
    end
    return LineFactor(
        field_index(families, e.src_field.family),
        field_index(families, e.dst_field.family),
        starts_outer,
        ends_outer,
        symmetric,
        spectral,
    )
end

function add_terms!(
    Σ, terms::Vector{SelfEnergyTerm}, lesser, greater, outer::Int, inner::Int
)
    for term in terms
        value = term.weight
        for l in term.lines
            t, s = l.starts_outer ? outer : inner, l.ends_outer ? outer : inner
            a, b = lesser.data[l.i, l.j, t, s], greater.data[l.i, l.j, t, s]
            value *= l.symmetric * (b + a) + l.spectral * (b - a)
        end
        Σ[term.i, term.j] += value
    end
    return Σ
end

# (Σ^<, Σ^>) from Σᴿ - Σᴬ = Σ^> - Σ^< and Σᴷ = Σ^> + Σ^<.
lesser_and_greater(spectral, keldysh) = (keldysh - spectral) / 2, (keldysh + spectral) / 2

#########################
#  Time evolution
#########################

"""
    kbsolve!(S::Action, Σ, occupations, (t0, tmax); params, kwargs...)

Solve the Kadanoff-Baym equations of the modes in S₀, with the adaptive two-time stepper of
KadanoffBaym.jl. The initial state at `t0` is uncorrelated.

- `Σ`: a 2PI action, which gives the self-energy of every pair of fields that S₀ connects, or one
  self-energy, or a tuple of them. Σ needs one vertex, or two vertices with a leg at each.
- `occupations`: the initial ``⟨ψ̄ψ⟩`` of every field, `(a => 0.5, b => 0)`.
- `kwargs`: options of the stepper, such as `atol`, `rtol` and `dtmax`.

Returns `(t, w, G)`: the time grid, its integration weights, and a `Dict` with a `ContourBlock`
for each line, `G[Propagator(a)][Lesser]`.
"""
function KadanoffBaym.kbsolve!(
    S::Action,
    Σ,
    occupations,
    time_span::Tuple{Real,Real};
    params::NamedTuple=NamedTuple(),
    # KadanoffBaym.jl 1.5.0 makes an error of the size of the first step, so start with a small one.
    dtini::Real=1e-9 * (last(time_span) - first(time_span)),
    kwargs...,
)
    P = KC.free_propagator(S)
    families = dynamical_fields(P)
    lines = coupled_lines(P, families)
    motion = EquationOfMotion(
        S, self_energies(Σ, lines), families, KC.ParameterValues(params)
    )
    lesser, greater = initial_state(families, occupations)
    memory = (two_time_function(zero(motion.h)), two_time_function(zero(motion.h)))
    update_memory!(memory, motion, lesser, greater, 1, 1)
    solution = kbsolve!(
        (out, ts, w1, w2, t1, t2) ->
            time_derivative!(out, motion, memory, lesser, greater, w1, w2, t1, t2),
        (out, ts, w1, w2, t1, t2) ->
            equal_time_derivative!(out, motion, memory, lesser, greater, w1, w2, t1),
        [lesser, greater],
        float.(time_span);
        dtini,
        callback=(ts, w1, w2, t1, t2) ->
            update_memory!(memory, motion, lesser, greater, t1, t2),
        kwargs...,
    )
    G = Dict(l => contour_block(families, l, lesser, greater) for l in lines)
    return (; solution.t, solution.w, G)
end

self_energies(Σ::SelfEnergy, _) = (Σ,)
self_energies(Σs::Union{Tuple,AbstractVector}, _) = Σs
function self_energies(
    Γ::DiagramExpr{<:KC.AbstractDiagramRep,KC.EffectiveActionRole}, lines
)
    return [self_energy(Γ, l) for l in lines]
end

"""The lines between fields that S₀ connects."""
function coupled_lines(P::KC.PropagatorMatrix, families::Vector{Family})
    slot(f) = first(KC.line_slots(P, Propagator(f, bar(f)), KC.Retarded()))
    return [
        Propagator(a, bar(b)) for a in families for
        b in families if slot(b) in KC.causal_block(P, slot(a)).classical
    ]
end

function two_time_function(x::Matrix{ComplexF64})
    return GreenFunction(reshape(copy(x), size(x)..., 1, 1), SkewHermitian)
end

function initial_state(families::Vector{Family}, occupations)
    n = length(families)
    lesser, greater = zeros(ComplexF64, n, n), zeros(ComplexF64, n, n)
    given = Dict(KC._to_mixed_family(f) => x for (f, x) in occupations)
    issetequal(keys(given), families) || throw(
        ArgumentError(
            "kbsolve! needs the initial occupation of every field of S₀: $(join((f.name for f in families), ", "))",
        ),
    )
    for (i, f) in enumerate(families)
        sign = KC.is_fermionic(f) ? -1 : 1
        lesser[i, i] = -im * sign * given[f]
        greater[i, i] = -im * (1 + sign * given[f])
    end
    return two_time_function(lesser), two_time_function(greater)
end

function update_memory!(memory, motion::EquationOfMotion, lesser, greater, t1::Int, t2::Int)
    has_memory(motion) || return nothing
    Σ_lesser, Σ_greater = memory
    if size(Σ_lesser, 3) < size(lesser, 3)
        foreach(Σ -> resize!(Σ, size(lesser, 3)), memory)
    end
    spectral, keldysh = zero(motion.h), zero(motion.h)
    add_terms!(spectral, motion.memory_retarded, lesser, greater, t1, t2)
    add_terms!(keldysh, motion.memory_keldysh, lesser, greater, t1, t2)
    Σ_lesser[t1, t2], Σ_greater[t1, t2] = lesser_and_greater(spectral, keldysh)
    return nothing
end

function effective_hamiltonian(motion::EquationOfMotion, lesser, greater, t::Int)
    return add_terms!(copy(motion.h), motion.local_retarded, lesser, greater, t, t)
end

# i∂₁G^≷(t₁,t₂) = h G^≷ + ∫_{t₀}^{t₁}ds (Σ^> - Σ^<)(t₁,s) G^≷(s,t₂) - ∫_{t₀}^{t₂}ds Σ^≷(t₁,s) (G^> - G^<)(s,t₂)
function time_derivative!(out, motion, memory, lesser, greater, w1, w2, t1, t2)
    h = effective_hamiltonian(motion, lesser, greater, t1)
    d_lesser, d_greater = h * lesser[t1, t2], h * greater[t1, t2]
    if has_memory(motion)
        @views for s in 1:t1
            Σ_lesser, Σ_greater = memory[1].data[:, :, t1, s], memory[2].data[:, :, t1, s]
            G_lesser, G_greater = lesser.data[:, :, s, t2], greater.data[:, :, s, t2]
            spectral = Σ_greater - Σ_lesser
            mul!(d_lesser, spectral, G_lesser, w1[s], true)
            mul!(d_greater, spectral, G_greater, w1[s], true)
            s <= t2 || continue
            spectral = G_greater - G_lesser
            mul!(d_lesser, Σ_lesser, spectral, -w2[s], true)
            mul!(d_greater, Σ_greater, spectral, -w2[s], true)
        end
    end
    out[1], out[2] = -im * d_lesser, -im * d_greater
    return nothing
end

# dG^≷(t,t)/dt = ∂₁G^≷ - (∂₁G^≷)†, plus the white noise.
function equal_time_derivative!(out, motion, memory, lesser, greater, w1, w2, t)
    time_derivative!(out, motion, memory, lesser, greater, w1, w2, t, t)
    h = effective_hamiltonian(motion, lesser, greater, t)
    keldysh = add_terms!(copy(motion.noise), motion.local_keldysh, lesser, greater, t, t)
    noise = lesser_and_greater(h - h', keldysh)
    for i in 1:2
        out[i] = out[i] - out[i]' + noise[i]
    end
    return nothing
end

function contour_block(families::Vector{Family}, l::KC.Line, lesser, greater)
    i, j = field_index(families, l.a), field_index(families, l.b)
    l_data, g_data = lesser.data[i, j, :, :], greater.data[i, j, :, :]
    θ(t, s) = (1 + sign(t - s)) / 2
    spectral = g_data - l_data
    times = CartesianIndices(spectral)
    return ContourBlock(
        KeldyshContour(),
        KC.is_fermionic(l.a) ? Fermion : Boson;
        retarded=[θ(x[1], x[2]) * spectral[x] for x in times],
        advanced=[-θ(x[2], x[1]) * spectral[x] for x in times],
        lesser=l_data,
        greater=g_data,
    )
end

end
