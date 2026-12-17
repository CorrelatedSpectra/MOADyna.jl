"Maps a parameter vector to term coefficients and their Jacobian via `coeffs` and `coeff_jacobian`."
abstract type AbstractCoefficientMap end

"""
    coeffs(map::AbstractCoefficientMap, θ::AbstractVector) -> Vector

Term coefficients `c_i(θ)`, one per preassembled term matrix.
"""
function coeffs end

"""
    coeff_jacobian(map::AbstractCoefficientMap, θ::AbstractVector) -> Matrix

Jacobian `∂c_i/∂θ_k` (size `nterms × nparams`), evaluated at `θ`.
"""
function coeff_jacobian end

"""
    AffineMap(c0::AbstractVector, J::AbstractMatrix)

Affine coefficient map `c(θ) = c0 + J·θ` with constant Jacobian `J`
(`nterms × nparams`).
"""
struct AffineMap <: AbstractCoefficientMap
    c0::Vector{Float64}
    J::Matrix{Float64}
    function AffineMap(c0::AbstractVector, J::AbstractMatrix)
        size(J, 1) == length(c0) || throw(DimensionMismatch(
            "AffineMap: size(J,1)=$(size(J,1)) must equal length(c0)=$(length(c0))."))
        return new(collect(float.(c0)), collect(float.(J)))
    end
end

coeffs(m::AffineMap, θ::AbstractVector) = m.c0 .+ m.J * θ
coeff_jacobian(m::AffineMap, θ::AbstractVector) = m.J


"""
    AffineModel(terms, cmap, names)

Hamiltonian model with fixed matrix or matrix-free terms `M_i`.
Matrix-free terms must use identical source and destination bases; their
compiled plans are combined without assembling matrix elements.
`cmap::AbstractCoefficientMap`
maps `θ` to the per-term coefficients, and `names` are the parameter symbols
(`length(names) == nparams`).

    H(θ)   = Σ_i coeffs(cmap, θ)[i] · M_i
    dH(θ̇) = Σ_i (coeff_jacobian(cmap, θ)·θ̇)[i] · M_i
"""
struct AffineModel{M<:AbstractMatrix, C<:AbstractCoefficientMap}
    terms::Vector{M}
    cmap::C
    names::Vector{Symbol}
    function AffineModel(terms::Vector{M}, cmap::C,
                         names::Vector{Symbol}) where {M<:AbstractMatrix,
                                                       C<:AbstractCoefficientMap}
        isempty(terms) && throw(ArgumentError("AffineModel: `terms` is empty."))
        sz = size(first(terms))
        sz[1] == sz[2] || throw(DimensionMismatch("Hamiltonian terms must be square"))
        for (i, t) in enumerate(terms)
            size(t) == sz || throw(DimensionMismatch(
                "AffineModel: term $i has size $(size(t)) ≠ $(sz); all terms " *
                "must be assembled on the same basis."))
        end
        _check_affine_backend(terms)
        np = length(names)
        c = coeffs(cmap, zeros(np))
        length(c) == length(terms) || throw(DimensionMismatch(
            "AffineModel: coefficient map returns $(length(c)) coefficients for " *
            "$(length(terms)) terms."))
        Jc = coeff_jacobian(cmap, zeros(np))
        size(Jc) == (length(terms), np) || throw(DimensionMismatch(
            "AffineModel: coeff_jacobian has size $(size(Jc)); expected " *
            "($(length(terms)), $(np)) = (nterms, nparams)."))
        return new{M,C}(terms, cmap, names)
    end
end


"Number of independent parameters in a Hamiltonian or XAS model."
n_params(model::AffineModel) = length(model.names)

"Number of fixed operators in the Hamiltonian."
n_terms(model::AffineModel) = length(model.terms)

"""
    hamiltonian(model::AffineModel, θ::AbstractVector) -> AbstractMatrix

Form `H(θ) = Σᵢ cᵢ(θ) Mᵢ`. The combination must be Hermitian. Explicit
matrices are symmetrized if their asymmetry is within roundoff tolerance.
"""
function hamiltonian(model::AffineModel, θ::AbstractVector)
    length(θ) == n_params(model) || throw(DimensionMismatch(
        "hamiltonian: length(θ)=$(length(θ)) ≠ nparams=$(n_params(model))."))
    H = _linear_combination(coeffs(model.cmap, θ), model.terms)
    ishermitian(H) && return H
    if !(H isa MatrixFreeOperator)
        tol = max(1e-12, 100eps(real(float(eltype(H)))) * max(1.0, opnorm(H, Inf)))
        opnorm(H - H', Inf) <= tol && return (H + H') / 2
    end
    throw(ArgumentError("the combined Hamiltonian must be Hermitian"))
end

"""
    dhamiltonian(model::AffineModel, θ::AbstractVector, θ̇::AbstractVector) -> AbstractMatrix

Directional derivative `dH = Σ_i (J(θ)·θ̇)_i M_i` along `θ̇`. (`θ` is used only
through `coeff_jacobian`; for the affine map the result is θ-independent.)
"""
function dhamiltonian(model::AffineModel, θ::AbstractVector, θ̇::AbstractVector)
    length(θ) == n_params(model) || throw(DimensionMismatch(
        "dhamiltonian: length(θ)=$(length(θ)) ≠ nparams=$(n_params(model))."))
    length(θ̇) == n_params(model) || throw(DimensionMismatch(
        "dhamiltonian: length(θ̇)=$(length(θ̇)) ≠ nparams=$(n_params(model))."))
    dc = coeff_jacobian(model.cmap, θ) * θ̇
    return _linear_combination(dc, model.terms)
end


function _reject_matrixfree_wrapper(A)
    P = parent(A)
    P === A && return nothing
    P isa MatrixFreeOperator && throw(ArgumentError(
        "pass matrix-free operators directly; array wrappers around them are not supported"))
    return _reject_matrixfree_wrapper(P)
end

function _check_affine_backend(terms)
    foreach(_reject_matrixfree_wrapper, terms)
    if any(A -> A isa MatrixFreeOperator, terms)
        all(A -> A isa MatrixFreeOperator, terms) || throw(ArgumentError(
            "use a single storage backend for all matrix-free model terms"))
        b = first(terms).ket
        foreach(A -> _validate_action_basis(A, b), terms)
    end
    return nothing
end

function _groundstate_eigenpairs(H::MatrixFreeOperator, dense_max, gap_tol)
    return eigen(H, H.ket; n=2, tol=min(1e-10, gap_tol))
end

function _require_explicit_spectrum(H::MatrixFreeOperator)
    throw(ArgumentError(
        "full-spectrum analysis requires explicit matrices; convert matrix-free terms " *
        "with sparse or Matrix before constructing the model"))
end

"""
    zsa_onsite(target_shells, anchors; U=NamedTuple(), pairs=(), rank_rtol=1e-8)
        -> (ε, dε_dEanchor, A)

Solve the ZSA onsite-energy system `ε = A \\ b` for the shells in
`target_shells` and return `ε` (Vector, ordered as `target_shells`), the
constant Jacobian `dε_dEanchor` (`n_shells × n_anchors`, equal to `A⁺` since `b`
depends on each anchor energy with unit coefficient), and the ZSA matrix `A`.

`anchors` is a vector of `config::NamedTuple => energy::Real`. The matrix `A` is
built from the integer configuration occupations only (θ-independent), so
`dε_dEanchor` is a constant; differentiating ε w.r.t. an anchor energy (e.g. Δ)
is just the corresponding column.

Guards that `A` has full column rank via its singular values
(`σ_min > rank_rtol·σ_max`); a rank-deficient anchor set is rejected, since it
yields a deterministic but physically ill-identified onsite map.
"""
function zsa_onsite(target_shells::AbstractVector{Symbol},
                    anchors::AbstractVector;
                    U = NamedTuple(), pairs = (), rank_rtol::Real = 1e-8)
    n_shells  = length(target_shells)
    n_anchors = length(anchors)
    n_anchors ≥ n_shells || throw(ArgumentError(
        "zsa_onsite: under-determined system ($(n_anchors) anchors, " *
        "$(n_shells) shells)."))
    (rank_rtol > 0 && isfinite(rank_rtol)) || throw(ArgumentError(
        "zsa_onsite: rank_rtol must be positive and finite; got $(rank_rtol)."))
    target_set = Set(target_shells)

    A = zeros(Float64, n_anchors, n_shells)
    b = zeros(Float64, n_anchors)
    for (i, anchor) in enumerate(anchors)
        config, E_anchor = anchor
        for k in keys(config)
            k in target_set || throw(ArgumentError(
                "zsa_onsite: anchor #$(i) mentions shell `$(k)` which is not in " *
                "target_shells $(target_shells)."))
        end
        resid = float(E_anchor)
        for (j, s) in enumerate(target_shells)
            occ = float(get(config, s, 0))
            A[i, j] = occ
            resid -= occ * (occ - 1) / 2 * float(get(U, s, 0))
        end
        for pair in pairs
            (sa, sb), Up = pair
            resid -= float(get(config, sa, 0)) * float(get(config, sb, 0)) * float(Up)
        end
        b[i] = resid
    end

    # One SVD drives both the rank guard and the pseudoinverse, so the
    # acceptance tolerance and A⁺ are always consistent.
    F = svd(A)                  # thin SVD: A = U·Diagonal(S)·V'
    if isempty(F.S) || minimum(F.S) ≤ rank_rtol * maximum(F.S)
        throw(ArgumentError(
            "zsa_onsite: ZSA matrix A is rank-deficient / ill-conditioned " *
            "(σ_min ≤ $(rank_rtol)·σ_max); the anchor set does not identify the " *
            "onsite energies. Add independent anchors."))
    end

    Apinv = F.V * Diagonal(inv.(F.S)) * F.U'    # A⁺ (= A⁻¹ for square full-rank)
    ε = Apinv * b
    return ε, Apinv, A
end
