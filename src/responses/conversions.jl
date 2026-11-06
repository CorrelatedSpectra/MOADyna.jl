# =====================================================================
# MOADyna.Responses — conversions: to_pole, to_grid
# =====================================================================
#
# Convention pins:
#   - to_pole: block-tridiag eigen, top-block selector,
#              poles[n] = sign * (λ_n - Eg)  (unified for sign ∈ {±1})
#   - to_grid(LanczosResponse|PoleResponse, ω; Γ): Γ override allowed
#   - to_grid(GridResponse, ω; Γ): requires ω == R.ω AND Γ == R.Γ

"""
    to_pole(L::LanczosResponse{T}) -> PoleResponse{T}

Convert a `LanczosResponse` to the exact `PoleResponse` representation by
diagonalising the block-tridiagonal matrix `T_K`.

# Algorithm (locked Convention pin)

1. Assemble the block-tridiagonal `T_K` of size `M × M` where
   `M = Σ_k size(L.α[k], 1)`.
2. Diagonalise: `λ_n, V = eigen(Hermitian(T_K))`.
3. For each eigenvector n:
   - `v_top_n = V[1:B_active, n]` — top-block selector (B_active rows).
   - `v_n = L.R' * v_top_n` — length `B_raw` vector.
   - `residues[n] = L.prefactor * v_n * v_n'` — shape `B_raw × B_raw`.
4. `poles[n] = L.sign * (λ_n - L.Eg)` — unified for `sign ∈ {±1}`.
   Retarded removal GF is `-cf_block(...; z = Eg − ω − iΓ/2)` (unified
   pole structure).
5. `a0 = zeros(T, B_raw, B_raw)`, `Eg = L.Eg`, `Γ = L.Γ`.

The `L.converged` flag is intentionally NOT carried over: `PoleResponse`
IS the diagonalised representation of whatever the Lanczos recurrence
converged (or didn't converge) to. The convergence concept lives at the
Lanczos layer; consumers needing it should query the source
`LanczosResponse` directly before calling `to_pole`.
"""
function to_pole(L::LanczosResponse{T}) where {T}
    Tk = _build_T_K(L.α, L.β, T)
    M = size(Tk, 1)

    # Diagonalise using Hermitian wrapper — works for both real-symmetric and
    # complex-Hermitian T_K. eigen(Hermitian(·)) always returns real eigenvalues.
    F    = eigen(Hermitian(Tk))
    λ    = F.values         # M eigenvalues, sorted ascending
    V    = F.vectors        # M × M eigenvector matrix

    B_active = size(L.R, 1)
    B_raw    = size(L.R, 2)

    poles    = Float64.(L.sign .* (λ .- L.Eg))
    residues = Vector{Matrix{T}}(undef, M)

    for n in 1:M
        v_top_n   = V[1:B_active, n]              # B_active-length vector
        v_n       = L.R' * v_top_n                # B_raw-length vector
        residues[n] = L.prefactor * (v_n * v_n')  # B_raw × B_raw
    end

    a0 = zeros(T, B_raw, B_raw)
    return PoleResponse{T}(a0, poles, residues, L.Eg, L.Γ)
end

"""
    to_pole(P::PoleResponse) -> PoleResponse

Return the already retained pole representation unchanged.
"""
to_pole(P::PoleResponse) = P

"""
    to_pole(GF::GreensFunction) -> PoleResponse

Combine retained analytic channels into a canonical pole response. Removal
residues are transposed without conjugation. Pole frequencies are preserved
individually, including close or repeated poles. The result no longer retains
the addition/removal split. Populated channels must have matching dimensions,
energy references and broadenings.
"""
function to_pole(GF::GreensFunction)
    add = isnothing(GF.addition) ? nothing : to_pole(GF.addition)
    isnothing(GF.removal) && return add
    raw = to_pole(GF.removal)
    rem = PoleResponse(permutedims(raw.a0), copy(raw.poles),
                       permutedims.(raw.residues), raw.Eg, raw.Γ)
    isnothing(add) && return rem
    size(add.a0) == size(rem.a0) || throw(DimensionMismatch("GF channel dimensions differ"))
    (add.Eg, add.Γ) == (rem.Eg, rem.Γ) ||
        throw(ArgumentError("GF channels must share their energy reference and broadening"))
    return PoleResponse(add.a0 + rem.a0, vcat(add.poles, rem.poles),
                        vcat(add.residues, rem.residues), add.Eg, add.Γ)
end

# ---------------------------------------------------------------------------
# to_grid — materialise a response onto a frequency grid
# ---------------------------------------------------------------------------

"""
    to_grid(R::LanczosResponse, ω::AbstractVector{<:Real}; Γ = R.Γ) -> GridResponse

Materialise a `LanczosResponse` onto the frequency grid `ω`. The `Γ`
keyword allows overriding the broadening; the returned `GridResponse`
carries `Γ_override` and inherits `Eg = R.Eg`.

Evaluate the same finite-chain response at each ω. Small Hermitian block
chains may use an eigendecomposition when the grid and numerical range
permit it; other block grids reuse call-local solve workspaces. Scalar
and generic-precision chains retain `cf_block` evaluation.
"""
function to_grid(L::LanczosResponse{T}, ω::AbstractVector{<:Real};
                 Γ::Real = L.Γ) where {T}
    ω_vec  = Vector{Float64}(ω)

    # Preserve the source element precision: Float32 → ComplexF32,
    # Float64 → ComplexF64, ComplexF32 → ComplexF32, etc.
    Tc = T <: Complex ? T : Complex{T}

    # Temporarily build a LanczosResponse with the (possibly overridden) Γ.
    # `converged` is preserved (Γ override is a broadening change, not a
    # convergence event), but downstream the GridResponse drops it anyway —
    # convergence semantics live at the Lanczos representation only.
    L_eval = if Float64(Γ) == L.Γ
        L
    else
        LanczosResponse{T}(L.α, L.β, L.R, L.Eg, Float64(Γ), L.sign,
                            L.prefactor, L.converged)
    end

    z_at = ω_pt -> L_eval.sign * (ω_pt + im * L_eval.Γ / 2) + L_eval.Eg
    data = _cf_grid(L_eval.α, L_eval.β, L_eval.R, ω_vec, z_at, ComplexF64;
                    sign=L_eval.sign, prefactor=L_eval.prefactor)

    return GridResponse{Tc, 3}(data, ω_vec, L.Eg, Float64(Γ))
end

"""
    to_grid(P::PoleResponse, ω::AbstractVector{<:Real}; Γ = P.Γ) -> GridResponse

Materialise a `PoleResponse` onto the frequency grid `ω`. The `Γ`
keyword allows overriding the broadening; the returned `GridResponse`
carries `Γ_override` and inherits `Eg = P.Eg`.
"""
function to_grid(P::PoleResponse{T}, ω::AbstractVector{<:Real};
                 Γ::Real = P.Γ) where {T}
    ω_vec  = Vector{Float64}(ω)
    nω     = length(ω_vec)
    sz     = size(P.a0)  # (n_rows, n_cols)

    # Preserve the source element precision (same pattern as to_grid(LanczosResponse)).
    Tc = T <: Complex ? T : Complex{T}

    data   = Array{Tc, 3}(undef, sz[1], sz[2], nω)

    # Build a PoleResponse with the (possibly overridden) Γ for evaluation
    P_eval = if Float64(Γ) == P.Γ
        P
    else
        PoleResponse{T}(P.a0, P.poles, P.residues, P.Eg, Float64(Γ))
    end

    for (iω, ω_pt) in enumerate(ω_vec)
        data[:, :, iω] = P_eval(ω_pt)
    end

    return GridResponse{Tc, 3}(data, ω_vec, P.Eg, Float64(Γ))
end

"""
    to_grid(G::GridResponse, ω::AbstractVector{<:Real}; Γ = G.Γ) -> GridResponse

Return `G` itself if `ω == G.ω` AND `Γ == G.Γ`. Otherwise raises
`ArgumentError` — re-evaluating from a sampled grid would require lossy
fitting, which is not supported.

To evaluate on a different ω grid or with a different Γ, use the original
`PoleResponse` or `LanczosResponse`; a sampled `GridResponse` does not retain
the information needed for either operation.
"""
function to_grid(G::GridResponse{T, N}, ω::AbstractVector{<:Real};
                 Γ::Real = G.Γ) where {T, N}
    ω_vec = Vector{Float64}(ω)
    if ω_vec != G.ω
        throw(ArgumentError(
            "to_grid(GridResponse): ω mismatch — re-evaluation from a sampled " *
            "grid requires lossy fitting, deferred to v0.5+"
        ))
    end
    if Float64(Γ) != G.Γ
        throw(ArgumentError(
            "to_grid(GridResponse): Γ mismatch (requested Γ=$(Float64(Γ)), stored " *
            "Γ=$(G.Γ)) — re-broadening a GridResponse deferred to v0.5+"
        ))
    end
    return G
end

"""
    to_grid(GF::GreensFunction, ω::AbstractVector{<:Real}; Γ = ...) -> GridResponse

Materialise a canonical `GreensFunction` onto the frequency grid `ω`. The
removal channel's orbital axes are transposed before addition. The `Γ` kwarg
defaults to the broadening of the first populated channel.
"""
function to_grid(GF::GreensFunction, ω::AbstractVector{<:Real}; Γ::Real = _gf_γ(GF))
    isnothing(GF.removal) && return to_grid(GF.addition, ω; Γ)
    raw = to_grid(GF.removal, ω; Γ)
    data = permutedims(raw.data, (2, 1, 3:ndims(raw.data)...))
    rem = GridResponse(data, raw.ω; Eg=raw.Eg, Γ=raw.Γ)
    return isnothing(GF.addition) ? rem : to_grid(GF.addition, ω; Γ) + rem
end

# helper to get Γ from the first populated channel
function _gf_γ(GF::GreensFunction)
    ch = isnothing(GF.addition) ? GF.removal : GF.addition
    return ch.Γ
end
