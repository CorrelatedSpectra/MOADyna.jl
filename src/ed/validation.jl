function _validate_tolerances(tol, degen_tol)
    tol === nothing || (isfinite(tol) && tol > 0) ||
        throw(ArgumentError("tol must be finite and positive"))
    isfinite(degen_tol) && degen_tol >= 0 ||
        throw(ArgumentError("degen_tol must be finite and nonnegative"))
end

function _validate_eigen_options(n, which, tol, degen_tol, maxiter, krylovdim, threaded)
    _validate_threading(threaded)
    _validate_tolerances(tol, degen_tol)
    n > 0 || throw(ArgumentError("n must be positive"))
    which in (:SR, :LR, :LM) || throw(ArgumentError("which must be :SR, :LR or :LM"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    krylovdim >= n + 2 || throw(ArgumentError("krylovdim must be at least n + 2"))
end

function _validate_eigen_inputs(H, basis, n, x0)
    _validate_action_basis(H, basis)
    n <= length(basis) || throw(ArgumentError("n=$n exceeds the basis size $(length(basis))"))
    x0 === nothing && return
    size(x0, 1) == length(basis) ||
        throw(DimensionMismatch("x0 has $(size(x0, 1)) rows, expected $(length(basis))"))
    1 <= size(x0, 2) <= n || throw(ArgumentError("x0 must have between 1 and n columns"))
    eltype(x0) <: Number || throw(ArgumentError("x0 must have numeric entries"))
    eltype(x0) <: Complex && eltype(H) <: Real &&
        throw(ArgumentError("a real Hamiltonian requires a real initial vector or block"))
    return nothing
end
