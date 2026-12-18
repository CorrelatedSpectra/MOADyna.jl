function LinearAlgebra.eigen(H::OperatorSum, basis::EagerBasis;
                             backend::Symbol = :sparse, threaded = :auto, kwargs...)
    action = _build_action(H, basis; backend, threaded)
    return LinearAlgebra.eigen(action, basis; threaded, kwargs...)
end

"""
    eigen(H, basis; n=1, which=:SR, tol=nothing, kwargs...) -> LinearAlgebra.Eigen

Compute `n` eigenpairs of a Hermitian Hamiltonian. Use `:SR` for the lowest
energies, `:LR` for the highest or `:LM` for the largest magnitudes. The
columns of `vectors` follow the order of `values`. Eigenvectors use the
floating-point type of `H` and eigenvalues its real counterpart.

An `OperatorSum` uses `backend=:sparse` by default. Sparse matrices with
at most `dense_below=1024` rows use dense diagonalization. Larger matrices
and `backend=:matrixfree` use Lanczos for one state or block Lanczos for
several states. A prebuilt sparse matrix or matrix-free operator also works.

The iterative solver checks each residual norm against `tol`, which defaults
to `max(1e-10, 100eps(T))` for real working precision `T`. Use `degen_tol=1e-8`
to group nearby energies for orthonormalization. A failed convergence check
raises [`ConvergenceError`](@ref).

Supply an initial vector or a block with up to `n` columns as `x0`.
Missing columns use a reproducible random seed. `krylovdim=max(20, 2n + 10)`
and `maxiter=300` control the Krylov subspace size and iteration limit.
`threaded=:auto` selects sparse products by workload and preserves a prebuilt
matrix-free operator's setting. Use `true` or `false` to override it.
"""
function LinearAlgebra.eigen(H::Union{SparseMatrixCSC,MatrixFreeOperator}, basis::EagerBasis;
                             n::Int = 1,
                             which::Symbol = :SR,
                             tol::Union{Real,Nothing} = nothing,
                             degen_tol::Real = 1e-8,
                             maxiter::Int = 300,
                             krylovdim::Int = max(20, 2n + 10),
                             dense_below::Int = 1024,
                             x0::Union{Nothing, AbstractVecOrMat} = nothing,
                             threaded = :auto)
    _validate_eigen_options(n, which, tol, degen_tol, maxiter, krylovdim, threaded)
    _validate_eigen_inputs(H, basis, n, x0)
    ishermitian(H) || throw(ArgumentError("eigen requires a Hermitian Hamiltonian"))
    if H isa SparseMatrixCSC && length(basis) ≤ dense_below
        return _eigen_dense(H; n, which)
    else
        tolerance = tol === nothing ? _default_eigen_tol(eltype(H)) : tol
        return _eigen_krylov(H; n, which, tol=tolerance, degen_tol,
                             maxiter, krylovdim, x0, threaded)
    end
end

function _eigen_dense(H::SparseMatrixCSC; n::Int, which::Symbol)
    M_H = Hermitian(Matrix{float(eltype(H))}(H))
    N = size(H, 1)
    if n < N && which in (:SR, :LR) &&
       eltype(M_H) <: Union{Float32, Float64, ComplexF32, ComplexF64}
        # LAPACK can return only the requested edge of the sorted spectrum.
        indices = which === :SR ? (1:n) : (N-n+1:N)
        E = LinearAlgebra.eigen(M_H, indices)
        sel = which === :SR ? (1:n) : (n:-1:1)
    else
        E = LinearAlgebra.eigen(M_H)
        sel = _select_indices(E.values, n, which)
    end
    return LinearAlgebra.Eigen(E.values[sel], E.vectors[:, sel])
end

# --- Krylov backend ---------------------------------------------------

function _eigen_krylov(H::AbstractMatrix; n::Int, which::Symbol,
                       tol::Real, degen_tol::Real,
                       maxiter::Int, krylovdim::Int,
                       x0::Union{Nothing, AbstractVecOrMat}, threaded = :auto)
    T = float(eltype(H))
    # Integer actions promote their products with floating Krylov vectors.
    action = _prepare_action(H; threaded)
    vals, vecs, info = _krylov_eigenpairs(action, x0, n, which; tol, maxiter, krylovdim)

    if info.converged < n
        normres = Float64.(info.normres)
        throw(ConvergenceError(info.converged, normres, info))
    end

    λ = real(T).(@view vals[1:n])
    V = reduce(hcat, vecs[1:n])::Matrix{T}
    for column in eachcol(V)
        vector_norm = norm(column)
        isfinite(vector_norm) && vector_norm > 0 ||
            throw(ConvergenceError(0, fill(Inf, n), info))
        column ./= vector_norm
    end
    _orthonormalize_clusters!(V, λ, degen_tol)
    residual = action * V - V * Diagonal(λ)
    normres = [norm(column) for column in eachcol(residual)]
    converged = count(r -> isfinite(r) && r <= tol, normres)
    converged == n || throw(ConvergenceError(converged, normres, info))
    return LinearAlgebra.Eigen(λ, V)
end
