"""
    block_lanczos(H, X; krylovdim=200, reorth=:none, tol=1e-10, min_iter=5,
                  max_iter=krylovdim, deflate_tol=1e-12, restrictions=nothing,
                  basis=nothing, retain_basis=false, threaded=:auto)

Compute a block Lanczos recurrence for `H` starting from the columns of
`X`. A column-pivoted QR removes linearly dependent sources and stores
the map back to the original columns in `R`. A single source uses a
scalar recurrence when the operator supports vector products.

Use `reorth=:full` for two orthogonalization passes against all previous
blocks. With `restrictions`, supply `basis` to project the sources and
every Hamiltonian product. The initial factor then gives `P*X = V₁*R`.
`threaded=:auto` chooses parallel products and reorthogonalization by
workload. Use `true` or `false` to override this choice.

Return diagonal blocks `α`, lower couplings `β`, the initial factor `R`,
the iteration count `n_iter` and the flag `converged`. With `retain_basis`,
the first `length(α)` blocks of `V_basis` span the projected system.
A final coupling or basis block beyond that system can be present at
the iteration cap.

The recurrence stops on numerical exhaustion, full rank deflation, or
`min_iter` consecutive couplings below `tol * norm(β[1])`. Exhaustion
uses machine precision times the largest observed sum of diagonal,
previous coupling and residual norms. `deflate_tol` sets the relative
QR threshold. Reaching the iteration cap alone leaves `converged=false`.
"""
function block_lanczos(H, X_raw::AbstractMatrix;
                       krylovdim::Int      = 200,
                       reorth::Symbol      = :none,
                       tol::Real           = 1e-10,
                       min_iter::Int       = 5,
                       max_iter::Int       = krylovdim,
                       deflate_tol::Real   = 1e-12,
                       restrictions        = nothing,
                       basis               = nothing,
                       retain_basis::Bool  = false,
                       threaded            = :auto)
    _validate_threading(threaded)
    T = eltype(X_raw)
    N, B_raw = size(X_raw)

    reorth in (:none, :full) ||
        throw(ArgumentError("block_lanczos: reorth must be :none or :full; got :$reorth"))
    krylovdim ≥ 1 ||
        throw(ArgumentError("block_lanczos: krylovdim must be ≥ 1; got $krylovdim"))
    max_iter ≥ 1 ||
        throw(ArgumentError("block_lanczos: max_iter must be ≥ 1; got $max_iter"))
    if restrictions !== nothing && basis === nothing
        throw(ArgumentError("block_lanczos: restrictions require basis; pass `basis = ...`"))
    end
    size(H, 1) == size(H, 2) == N ||
        throw(DimensionMismatch("H ($(size(H, 1))×$(size(H, 2))) does not match starting block N=$N"))
    X = restrictions !== nothing ?
            _project_block(X_raw, restrictions, basis) :
            Matrix{T}(X_raw)             # promote to dense Matrix{T}; may be a copy

    hermitian_projection = B_raw > 1 && restrictions === nothing && _trusted_hermitian_action(H, T)
    options = (; hermitian_projection, krylovdim, reorth, tol, min_iter, max_iter, deflate_tol,
                 restrictions, basis, retain_basis, threaded)
    rows = _reachable_block_rows(H, X; reorth, krylovdim, max_iter,
                                  deflate_tol, restrictions)
    if rows !== nothing
        parent = _block_sparse_parent(H)
        reduced = _prepare_action(parent[rows, rows]; threaded)
        result = _block_lanczos(reduced, X[rows, :]; options...)
        if retain_basis
            # Release each private reduced block as its full-basis copy is ready.
            lifted = result.V_basis
            for j in eachindex(lifted)
                V = lifted[j]
                out = zeros(eltype(V), N, size(V, 2))
                @inbounds for col in axes(V, 2), i in eachindex(rows)
                    out[rows[i], col] = V[i, col]
                end
                lifted[j] = out
            end
            return merge(result, (;V_basis=lifted))
        end
        return result
    end
    action = _prepare_action(H; threaded)
    return _block_lanczos(action, X; options...)
end

function _block_lanczos(action, X::Matrix{T};
                        krylovdim::Int, reorth::Symbol, tol::Real,
                        min_iter::Int, max_iter::Int, deflate_tol::Real,
                        restrictions, basis, retain_basis::Bool, threaded = :auto,
                        hermitian_projection::Bool = false) where {T}
    N, B_raw = size(X)
    if B_raw == 1 && _scalar_lanczos_type(T) &&
       _supports_scalar_lanczos_action(action) &&
       promote_type(eltype(action), T) === T && 0 < deflate_tol <= 1
        source_norm = norm(X)
        if isfinite(source_norm) && source_norm > 0
            return _scalar_lanczos(action, X, source_norm;
                krylovdim, reorth, tol, min_iter, max_iter, deflate_tol,
                restrictions, basis, retain_basis)
        end
    end
    isempty(X) && throw(ArgumentError("block_lanczos: starting block has rank zero"))
    F        = qr(X, ColumnNorm())
    pivots   = abs.(diag(F.R))
    pivots[1] > 0 ||
        throw(ArgumentError("block_lanczos: starting block has rank zero" *
                            (restrictions === nothing ? "" :
                             " (restriction may have annihilated all columns)")))
    init_threshold = deflate_tol * pivots[1]
    B_active = something(findfirst(p -> p < init_threshold, pivots), length(pivots) + 1) - 1
    B_active ≥ 1 ||
        throw(ArgumentError("block_lanczos: deflated to rank zero at initial QR"))

    V_curr  = Matrix{T}(F.Q)[:, 1:B_active]                     # N × B_active, orthonormal
    R_init  = Matrix{T}(F.R[1:B_active, :])[:, invperm(F.p)]    # B_active × B_raw

    α_blocks  = Matrix{T}[]
    β_blocks  = Matrix{T}[]
    V_blocks  = retain_basis || reorth === :full ? Matrix{T}[copy(V_curr)] : Matrix{T}[]
    V_prev    = nothing
    β_prev    = nothing                 # β_{k-1} of shape B_curr × B_prev (or nothing for k=1)
    # Deflation can only reduce the block width.
    coeff_work = reorth === :full && _scalar_lanczos_type(T) &&
                 _supports_scalar_lanczos_action(action) &&
                 promote_type(eltype(action), T) === T ?
                 Matrix{T}(undef, B_active, B_active) : nothing
    row_work = _prepare_block_reorth(N, coeff_work, threaded)
    action_scale = zero(real(float(T)))
    β1_fro = oftype(action_scale, NaN)
    consec    = 0
    converged = false
    n_iter    = 0

    upper = min(krylovdim, max_iter)
    for k in 1:upper
        W = action * V_curr                             # N × B_curr
        if restrictions !== nothing
            _apply_to_columns!(W, restrictions, basis)
        end

        α_k = adjoint(V_curr) * W                       # B_curr × B_curr
        if hermitian_projection && W isa Matrix{T} && α_k isa Matrix{T} && all(isfinite, α_k)
            _hermitianize_block!(α_k)
        end
        push!(α_blocks, α_k)
        _subtract_block_product!(W, V_curr, α_k)

        if V_prev !== nothing && β_prev !== nothing
            _subtract_block_product!(W, V_prev, adjoint(β_prev))
        end

        # Two ordered projection passes over stored blocks suppress ghosts.
        if reorth === :full
            _reorthogonalize_block!(W, V_blocks, coeff_work, row_work)
        end

        n_iter = k

        # A capped run retains beta_k and, when requested, V_(k+1), although
        # neither enlarges the K-step continued fraction. Only exhaustion or
        # deflation stops before producing this candidate block.
        residual_norm = norm(W)
        previous_norm = β_prev === nothing ? zero(residual_norm) : norm(β_prev)
        action_scale, exhausted = _lanczos_exhaustion(action_scale, norm(α_k), previous_norm, residual_norm)
        if exhausted
            converged = true
            break
        end

        F2        = qr(W, ColumnNorm())
        pivots2   = abs.(diag(F2.R))
        β_thresh  = _deflation_threshold(deflate_tol, β1_fro, pivots2[1])
        B_next    = something(findfirst(p -> p < β_thresh, pivots2), length(pivots2) + 1) - 1

        if B_next == 0
            converged = true
            break
        end

        V_next  = Matrix{T}(F2.Q)[:, 1:B_next]                       # N × B_next
        β_k     = Matrix{T}(F2.R[1:B_next, :])[:, invperm(F2.p)]     # B_next × B_curr
        push!(β_blocks, β_k)

        β_k_fro = norm(β_k)
        if k == 1
            β1_fro = β_k_fro
        end

        consec, converged = _lanczos_soft_stop(β_k_fro, β1_fro, consec, tol, min_iter)
        converged && break

        V_prev = V_curr
        β_prev = β_k
        V_curr = V_next
        if retain_basis || reorth === :full
            push!(V_blocks, copy(V_curr))
        end
    end

    return (α        = α_blocks,
            β        = β_blocks,
            R        = R_init,
            V_basis  = retain_basis ? V_blocks : nothing,
            n_iter   = n_iter,
            converged = converged)
end

# --- Internal helpers ------------------------------------------------------

# Check the stored entries before enforcing Hermiticity on projected blocks.
function _trusted_hermitian_action(H, ::Type{T}) where {T}
    _scalar_lanczos_type(T) || return false
    if H isa Bases._SparseRowAction
        H isa Bases._SparseRowAction{<:Any,<:Integer,true} && H.row_storage === H.parent || return false
        H = H.parent
    end
    sealed = H isa Matrix || H isa SparseMatrixCSC || (H isa Diagonal && H.diag isa Vector)
    sealed && _scalar_lanczos_type(eltype(H)) && promote_type(eltype(H), T) === T || return false
    values = H isa SparseMatrixCSC ? nonzeros(H) : H isa Diagonal ? H.diag : H
    return all(isfinite, values) && ishermitian(H)
end

function _hermitian_mean(a::T, b::T) where {T<:AbstractFloat}
    a == b && return a
    if signbit(a) == signbit(b) && max(abs(a), abs(b)) > floatmax(T)/2
        return a/2 + b/2
    end
    return (a+b)/2
end
_hermitian_mean(a::Complex, b::Complex) =
    complex(_hermitian_mean(real(a), real(b)), _hermitian_mean(imag(a), imag(b)))

function _hermitianize_block!(A)
    for j in axes(A, 2)
        isreal(A[j,j]) || (A[j,j] = real(A[j,j]))
        for i in 1:j-1
            a, b = A[i,j], conj(A[j,i])
            a == b && continue
            value = _hermitian_mean(a, b)
            A[i,j] = value
            A[j,i] = conj(value)
        end
    end
    return A
end

_block_sparse_parent(::Any) = nothing
_block_sparse_parent(H::SparseMatrixCSC) = H
_block_sparse_parent(H::Bases._SparseRowAction) = H.parent

function _reachable_block_rows(H, X::Matrix{T}; reorth, krylovdim, max_iter,
                                deflate_tol, restrictions) where {T}
    N, B = size(X)
    # Conservative work policy; these gates never discard source amplitudes.
    reorth === :full && restrictions === nothing && B > 1 && N >= 256 &&
        min(krylovdim, max_iter) >= 32 && _scalar_lanczos_type(T) || return nothing
    parent = _block_sparse_parent(H)
    parent === nothing && return nothing
    _scalar_lanczos_type(eltype(parent)) &&
        promote_type(eltype(parent), T) === T || return nothing
    RT = typeof(real(zero(T)))
    # Extremely small thresholds can allow arbitrary QR completion directions;
    # keep the original path in that regime, including underflowed thresholds.
    eps(RT) <= deflate_tol <= 1 || return nothing

    limit = fld(3N, 4)
    selected = falses(N)
    queue = Int[]
    source_max = zero(RT)
    @inbounds for col in axes(X, 2), row in axes(X, 1)
        value = X[row, col]
        isfinite(value) || return nothing
        source_max = max(source_max, abs(value))
        if !iszero(value) && !selected[row]
            selected[row] = true
            push!(queue, row)
            length(queue) > limit && return nothing
        end
    end
    isempty(queue) && return nothing
    isfinite(source_max) && RT(deflate_tol * source_max) > 0 &&
        isfinite(norm(X)) || return nothing
    values, indices = nonzeros(parent), rowvals(parent)
    # Excluded nonfinite entries can still contaminate an IEEE product via 0*Inf.
    all(isfinite, values) || return nothing
    cursor = 1
    while cursor <= length(queue)
        @inbounds for p in nzrange(parent, queue[cursor])
            row = indices[p]
            if !iszero(values[p]) && !selected[row]
                selected[row] = true
                push!(queue, row)
                length(queue) > limit && return nothing
            end
        end
        cursor += 1
    end
    # Sorted original coordinates preserve source-column order and embeddings.
    return findall(selected)
end

function _subtract_block_product!(W::StridedMatrix{T}, V::StridedMatrix{T},
                                  C::AbstractMatrix{T}) where
        {T<:Union{Float32,Float64,ComplexF32,ComplexF64}}
    # Known actions return disjoint dense storage. Preserve the allocating
    # behavior if a custom action instead returns an alias of its input.
    if Base.mightalias(W, V) || Base.mightalias(W, C)
        W .-= V * C
        return W
    end
    return mul!(W, V, C, -one(T), one(T))
end

function _subtract_block_product!(W, V, C)
    W .-= V * C
    return W
end

function _project_block(X::AbstractMatrix, restrictions, basis)
    T = eltype(X)
    out = Matrix{T}(X)                  # owns its memory; safe to mutate
    _apply_to_columns!(out, restrictions, basis)
    return out
end

function _apply_to_columns!(M::AbstractMatrix, restrictions, basis)
    @inbounds for c in 1:size(M, 2)
        apply_restriction!(view(M, :, c), restrictions, basis)
    end
    return M
end
