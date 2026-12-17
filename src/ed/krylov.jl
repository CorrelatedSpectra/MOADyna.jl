# Batch block products so matrix-free actions generate each transition once.
struct _KrylovBlockAction{A}
    operator::A
end

(A::_KrylovBlockAction)(v::AbstractVector) = A.operator * v

function KrylovKit.apply(A::_KrylovBlockAction, block::KrylovKit.Block)
    X = reduce(hcat, block.vec)
    Y = A.operator * X
    return KrylovKit.Block([Y[:, j] for j in axes(Y, 2)])
end

function _krylov_eigenpairs(action, x0, n, which; tol, maxiter, krylovdim)
    T = float(eltype(action))
    N = size(action, 1)
    supplied = x0 === nothing ? 0 : size(x0, 2)
    X = Matrix{T}(undef, N, n)
    if supplied > 0
        copyto!(X, x0)
        for j in 1:supplied
            v = @view X[:, j]
            magnitude = norm(v)
            isfinite(magnitude) && magnitude > 0 ||
                throw(ArgumentError("each x0 column must have a finite, nonzero norm"))
            v ./= magnitude
        end
    end
    # A complete block needs no search directions. The coordinate basis gives
    # an exactly zero initial residual without roundoff from a full QR.
    if n == N && n > 1
        copyto!(X, I)
    elseif supplied < n
        randn!(MersenneTwister(supplied), @view X[:, supplied+1:n])
    end
    if n == 1
        algorithm = KrylovKit.Lanczos(; tol, maxiter, krylovdim)
        return KrylovKit.eigsolve(action, vec(X), n, which, algorithm)
    end
    # Householder QR completes the block even if supplied columns are dependent.
    Q = n == N ? X : Matrix(qr!(X).Q)
    initial = KrylovKit.Block([Q[:, j] for j in 1:n])
    # Share the residual budget across columns without resolving roundoff noise.
    # The unit bound also keeps the normalized initial block at loose tolerances.
    qr_tol = min(tol, one(tol)) / sqrt(n)
    qr_tol > 0 || throw(ArgumentError("tol is too small for block rank detection"))
    algorithm = KrylovKit.BlockLanczos(; tol, qr_tol, maxiter, krylovdim)
    return KrylovKit.eigsolve(_KrylovBlockAction(action), initial, n, which, algorithm)
end
