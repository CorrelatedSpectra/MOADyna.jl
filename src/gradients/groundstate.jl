"""
    GroundState

Ground energy `E0`, orthonormal columns `U` spanning the ground manifold,
multiplicity `g` and gap `gap_external` to the next level.
"""
struct GroundState
    E0::Float64
    U::Matrix{ComplexF64}
    g::Int
    gap_external::Float64
end

"""
    SectorReport

Energy, excitation gap, degeneracy, dominant spatial irrep and its weight
for one energy cluster. The cluster average of ⟨S²⟩ gives the nearest
half-integer spin and its multiplicity. A small `irrep_weight` indicates
a mixed sector.
"""
struct SectorReport
    energy::Float64
    gap_above_E0::Float64
    degeneracy::Int
    irrep::Symbol
    irrep_weight::Float64
    S2::Float64
    spin::Float64
    multiplicity::Int
end

"Ground manifold `gs`, its sector labels `ground`, and the competing levels in ascending energy."
struct GroundStateReport
    ground::SectorReport
    competitors::Vector{SectorReport}
    gs::GroundState
end

"""
    groundstate(model, θ; gap_tol=1e-6, dense_max=4096)

Return the lowest energy, normalized state and gap of `H(θ)`. The
gap must exceed `gap_tol`. Explicit matrices use dense diagonalization up to
`dense_max`. Matrix-free models use an iterative solve for the two lowest
states. Use [`groundstate_manifold`](@ref) for a degenerate ground level.
"""
function groundstate(model::AffineModel, θ::AbstractVector;
                     gap_tol::Real = 1e-6, dense_max::Integer = 4096)
    (gap_tol > 0 && isfinite(gap_tol)) || throw(ArgumentError(
        "groundstate: gap_tol must be positive and finite; got $(gap_tol)."))
    H = hamiltonian(model, θ)
    return _groundstate(H; gap_tol = gap_tol, dense_max = dense_max)
end

function _groundstate(H::AbstractMatrix; gap_tol::Real = 1e-6,
                       dense_max::Integer = 4096)
    d = size(H, 1)
    d ≥ 2 || throw(ArgumentError(
        "groundstate: Hilbert dimension $(d) < 2; cannot measure a gap."))
    F = _groundstate_eigenpairs(H, dense_max, gap_tol)
    E0, E1 = F.values[1], F.values[2]
    gap = E1 - E0
    gap > gap_tol || throw(ArgumentError(
        "groundstate: (near-)degenerate ground state (gap = $(gap) ≤ " *
        "gap_tol = $(gap_tol)); dψ0 is ill-conditioned. Use a degeneracy-aware treatment."))
    ψ0 = F.vectors[:, 1]
    return E0, ψ0 / norm(ψ0), gap
end

function _groundstate_eigenpairs(H::AbstractMatrix, dense_max, gap_tol)
    size(H, 1) <= dense_max || throw(ArgumentError(
        "groundstate: dimension $(size(H, 1)) exceeds dense_max=$dense_max; " *
        "use matrix-free terms or raise the dense limit explicitly"))
    return eigen(Hermitian(Matrix(H)))
end

_require_explicit_spectrum(H) = nothing

"""
    grad_E0(model::AffineModel, θ, ψ0) -> Vector{Float64}

Hellmann–Feynman energy gradient `∂E0/∂θ_k = Re⟨ψ0| ∂H/∂θ_k |ψ0⟩` for the
non-degenerate ground state `ψ0` at `θ`.
"""
function grad_E0(model::AffineModel, θ::AbstractVector, ψ0::AbstractVector)
    np = n_params(model)
    g = zeros(Float64, np)
    for k in 1:np
        ek = zeros(np); ek[k] = 1.0
        g[k] = real(dot(ψ0, dhamiltonian(model, θ, ek) * ψ0))
    end
    return g
end

"""
    sternheimer_dψ0(model, θ, E0, ψ0, θ̇; rtol=1e-12)

Solve `(H − E0) dψ0 = −P dH ψ0` in the gauge `ψ0' * dψ0 = 0` for a
nondegenerate ground state, where `P = I − ψ0ψ0†`.
"""
function sternheimer_dψ0(model::AffineModel, θ::AbstractVector, E0::Real,
                         ψ0::AbstractVector, θ̇::AbstractVector; rtol::Real = 1e-12)
    (rtol > 0 && isfinite(rtol)) || throw(ArgumentError(
        "sternheimer_dψ0: rtol must be positive and finite; got $(rtol)."))
    H = hamiltonian(model, θ)
    dHψ0 = dhamiltonian(model, θ, θ̇) * ψ0
    return _sternheimer_dψ0(H, E0, ψ0, dHψ0; rtol = rtol)
end

# The identity on span(U) removes the null space without forming a dense projector.
function _sternheimer_dψ0(H, E0, U, dHU; rtol)
    project(v) = v - U * (U' * v)
    rhs = -project(dHU)
    iszero(rhs) && return rhs
    function shifted(v)
        parallel = U * (U' * v)
        q = v - parallel
        return project(H * q) .- E0 .* q .+ parallel
    end
    x, info = linsolve(shifted, rhs; isposdef=true, rtol)
    info.converged == 1 || error("Sternheimer solve did not converge (residual $(info.normres))")
    return project(x)
end

function _eigen_clusters(H::AbstractMatrix; degen_tol::Real, dense_max::Integer)
    _require_explicit_spectrum(H)
    (degen_tol > 0 && isfinite(degen_tol)) || throw(ArgumentError(
        "_eigen_clusters: degen_tol must be positive and finite; got $(degen_tol)."))
    d = size(H, 1)
    d ≥ 1 || throw(ArgumentError("_eigen_clusters: empty matrix."))
    d <= dense_max || throw(ArgumentError("dimension $d exceeds the dense spectrum limit $dense_max"))
    F = eigen(Hermitian(Matrix(H)))
    λ = F.values
    ranges = UnitRange{Int}[]
    i = 1
    while i ≤ d
        j = i
        while j < d && λ[j + 1] - λ[i] ≤ degen_tol   # distance from the cluster start
            j += 1
        end
        push!(ranges, i:j)
        i = j + 1
    end
    return F.values, F.vectors, ranges
end

function _ground_cluster(H; gap_tol, degen_tol, dense_max)
    isfinite(gap_tol) && 0 < degen_tol < gap_tol ||
        throw(ArgumentError("require 0 < degen_tol < gap_tol with a finite gap tolerance"))
    λ, V, ranges = _eigen_clusters(H; degen_tol, dense_max)
    g = length(first(ranges))
    g < length(λ) || throw(ArgumentError("the entire spectrum is degenerate, no external gap exists"))
    gap = λ[g+1] - λ[1]
    gap > gap_tol || throw(ArgumentError("ground manifold is not isolated (gap $gap ≤ $gap_tol)"))
    gs = GroundState(λ[1], V[:, first(ranges)], g, gap)
    return gs, λ, V, ranges
end

"""
    groundstate_manifold(model, θ; gap_tol=1e-6, degen_tol=1e-8, dense_max=4096)

Group eigenstates within `degen_tol` of the minimum. The gap from the
minimum to the next cluster must exceed `gap_tol`. Requires an explicit
Hamiltonian. Use [`manifold_gate`](@ref) to test first-order splitting.
"""
function groundstate_manifold(model::AffineModel, θ::AbstractVector;
                              gap_tol::Real = 1e-6, degen_tol::Real = 1e-8,
                              dense_max::Integer = 4096)
    return first(_ground_cluster(hamiltonian(model, θ); gap_tol, degen_tol, dense_max))
end

"""
    manifold_gate(model, θ, U, θ̇; split_atol=1e-8, split_rtol=1e-6, orth_tol=1e-8)

Check that the perturbation `B = U' * dH * U` acts as a scalar on the
orthonormal ground manifold. Return `(ok, α, split)`, where `α` is the
mean energy shift and `split = opnorm(B - α*I)`. The direction preserves
the multiplet when `split ≤ split_atol + split_rtol * max(opnorm(B), abs(α))`.
"""
function manifold_gate(model::AffineModel, θ::AbstractVector, U::AbstractMatrix,
                       θ̇::AbstractVector; split_atol::Real = 1e-8,
                       split_rtol::Real = 1e-6, orth_tol::Real = 1e-8)
    (split_atol ≥ 0 && isfinite(split_atol)) || throw(ArgumentError(
        "manifold_gate: split_atol must be nonnegative and finite; got $(split_atol)."))
    (split_rtol ≥ 0 && isfinite(split_rtol)) || throw(ArgumentError(
        "manifold_gate: split_rtol must be nonnegative and finite; got $(split_rtol)."))
    (orth_tol > 0 && isfinite(orth_tol)) || throw(ArgumentError(
        "manifold_gate: orth_tol must be positive and finite; got $(orth_tol)."))
    N = size(first(model.terms), 1)
    size(U, 1) == N || throw(DimensionMismatch(
        "manifold_gate: size(U,1)=$(size(U, 1)) ≠ Hilbert dimension $(N)."))
    g = size(U, 2)
    g ≥ 1 || throw(ArgumentError("manifold_gate: U has no columns."))
    norm(U' * U - I) ≤ orth_tol || throw(ArgumentError(
        "manifold_gate: U columns are not orthonormal (‖U†U − I‖ > orth_tol=$(orth_tol))."))
    return _manifold_gate(U' * (dhamiltonian(model, θ, θ̇) * U); split_atol, split_rtol)
end

function _manifold_gate(B; split_atol=1e-8, split_rtol=1e-6)
    α = real(tr(B)) / size(B, 1)
    split = opnorm(B - α * I)
    ok = split ≤ split_atol + split_rtol * max(opnorm(B), abs(α))
    return (ok = ok, α = α, split = split)
end

"""
    lowlying_spectrum(model, θ; window, degen_tol=1e-8, dense_max=4096)
        -> Vector{Tuple{Float64, Matrix{ComplexF64}}}

Energy clusters with energy in `[E0, E0 + window]`, each `(energy, V)` where `V` is
the `d × deg` orthonormal basis of that degenerate cluster (clustered by distance
from the cluster's first eigenvalue). The first entry is the ground manifold,
consistent with [`groundstate_manifold`](@ref). `window > 0` is required.
"""
function lowlying_spectrum(model::AffineModel, θ::AbstractVector; window::Real,
                           degen_tol::Real = 1e-8, dense_max::Integer = 4096)
    (window > 0 && isfinite(window)) || throw(ArgumentError(
        "lowlying_spectrum: window must be positive and finite; got $(window)."))
    H = hamiltonian(model, θ)
    λ, V, ranges = _eigen_clusters(H; degen_tol = degen_tol, dense_max = dense_max)
    E0 = λ[1]
    out = Tuple{Float64, Matrix{ComplexF64}}[]
    for r in ranges
        energy = λ[first(r)]
        energy - E0 ≤ window || break
        push!(out, (energy, Matrix{ComplexF64}(V[:, r])))
    end
    return out
end

function _label_cluster(V::AbstractMatrix, basis, m, G, S2::AbstractMatrix, tol::Real)
    deg = size(V, 2)
    # accumulate per-irrep weights, preserving the irrep ORDER from classify_state's
    # `weights` vector (the same fixed order for every column of a given group) so the
    # dominant pick is deterministic — including exact mixed-cluster ties (first wins).
    order = Symbol[]
    acc = Dict{Symbol, Float64}()
    for j in 1:deg
        w, _, _ = classify_state(V[:, j], basis, m, G; tol = tol)   # weights::Vector{Pair}
        for (ir, wt) in w
            haskey(acc, ir) || push!(order, ir)
            acc[ir] = get(acc, ir, 0.0) + wt
        end
    end
    dom_ir = :none; dom_w = -1.0
    for ir in order
        avg = acc[ir] / deg
        if avg > dom_w
            dom_w = avg; dom_ir = ir
        end
    end
    S2_val = real(tr(V' * (S2 * V))) / deg                          # gauge-invariant trace
    S = (-1 + sqrt(max(0.0, 1 + 4 * S2_val))) / 2
    spin = round(2S) / 2
    mult = round(Int, 2 * spin + 1)
    return dom_ir, dom_w, S2_val, spin, mult
end

"""
    classify_groundstate(model, θ; basis, m, G, S2, window,
                         gap_tol=1e-6, degen_tol=1e-8, dense_max=4096, tol=1e-6)

Label the ground manifold and clusters within `window` of the minimum.
Average the spatial irrep weights and ⟨S²⟩ over each cluster so the report
is invariant under rotations within degenerate levels. Supply the matrix
`S2` and Hamiltonian terms in the same `basis`. Under spin–orbit coupling
or a magnetic field, consult `irrep_weight` to assess the spatial label.
"""
function classify_groundstate(model::AffineModel, θ::AbstractVector;
                              basis, m, G, S2::AbstractMatrix, window::Real,
                              gap_tol::Real = 1e-6, degen_tol::Real = 1e-8,
                              dense_max::Integer = 4096, tol::Real = 1e-6)
    (window > 0 && isfinite(window)) || throw(ArgumentError(
        "classify_groundstate: window must be positive and finite; got $(window)."))
    H = hamiltonian(model, θ)
    N = size(H, 1)
    size(S2) == (N, N) || throw(DimensionMismatch(
        "classify_groundstate: S2 is $(size(S2)), expected ($(N), $(N)) " *
        "(it must be compiled in the same basis as the model)."))
    gs, λ, V, ranges = _ground_cluster(H; gap_tol, degen_tol, dense_max)
    E0 = gs.E0
    reports = SectorReport[]
    for r in ranges
        energy = λ[first(r)]
        energy - E0 ≤ window || break
        Vr = Matrix{ComplexF64}(V[:, r])
        ir, irw, s2, spin, mult = _label_cluster(Vr, basis, m, G, S2, tol)
        push!(reports, SectorReport(energy, energy - E0, size(Vr, 2), ir, irw, s2, spin, mult))
    end
    return GroundStateReport(reports[1], reports[2:end], gs)
end
