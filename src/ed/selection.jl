"""
    SelectedEigen

Eigenpairs in the coordinates of `basis`. Each entry of `residuals` is the
norm of an eigenpair residual in the full allowed space. `residual_norm` is
their combined Frobenius norm. `iterations` counts outer iterations and
`candidate_count` counts nonzero external rows at the last check, or is
`nothing` if the check was incomplete.
"""
struct SelectedEigen{E<:LinearAlgebra.Eigen}
    basis::EagerBasis
    eigen::E
    residuals::Vector{Float64}
    residual_norm::Float64
    iterations::Int
    candidate_count::Union{Nothing,Int}
end

function _selected_eigenpairs(action, b, n, requested, initial; residual_tol, tol,
                              degen_tol, eig_maxiter, krylovdim, dense_below, threaded)
    seed = initial === nothing ? nothing : view(initial, :, 1:min(size(initial, 2), requested))
    inner_tol = tol === nothing ?
        min(_default_eigen_tol(eltype(action)), residual_tol / sqrt(2requested)) : tol
    E = eigen(action, b; n=requested, x0=seed, tol=inner_tol, degen_tol,
              maxiter=eig_maxiter, krylovdim=max(krylovdim, requested + 2),
              dense_below, threaded)
    kept = min(n, requested)
    boundary = E.values[kept]
    while kept < requested && abs(E.values[kept + 1] - boundary) <= degen_tol
        kept += 1
    end
    complete = kept < requested || requested == length(b)
    kept == requested && return E, complete
    return LinearAlgebra.Eigen(E.values[1:kept], E.vectors[:, 1:kept]), complete
end

"""
    selected_eigen(H, seed; restrictions, max_states,
                   n=1, backend=:matrixfree, kwargs...) -> SelectedEigen

Find the lowest `n` eigenstates of a Hermitian Hamiltonian by enlarging
`seed` within the space defined by `restrictions`. Pass `nothing` to allow
all states. Each iteration adds determinants with the largest omitted
residuals and reuses the previous eigenvectors as starting columns.

Convergence requires the Frobenius norm of `H*Ψ - Ψ*Diagonal(E)`, including
omitted states, to be at most `residual_tol` (default `1e-8` or the working
precision tolerance, whichever is larger). The solver includes additional
states within `degen_tol=1e-8` of the last requested energy. A small residual
cannot establish that the seed reaches every disconnected symmetry sector.

`max_states` limits the basis size. `max_candidates` limits generated states
before cancellation and defaults to `max_states`. Reaching either limit or
`maxiter=50` raises [`SelectionConvergenceError`](@ref) with the latest result.

The inner solve uses `:matrixfree` or `:sparse`. By default it receives
at most half the squared residual budget, divided equally among the
requested roots. Its tolerance is capped at the default for `eigen`.
Set `tol` to override it. `eig_maxiter`, `krylovdim`, `dense_below` and
`threaded` control the inner eigensolver.
"""
function selected_eigen(H::OperatorSum, seed::EagerBasis;
                        restrictions, max_states::Int, max_candidates::Int=max_states,
                        residual_tol::Real=max(1e-8, _default_eigen_tol(eltype(H))),
                        n::Int=1, backend::Symbol=:matrixfree,
                        maxiter::Int=50, tol::Union{Real,Nothing}=nothing,
                        degen_tol::Real=1e-8, eig_maxiter::Int=300,
                        krylovdim::Int=20, dense_below::Int=1024, threaded=:auto)
    _validate_threading(threaded)
    backend in (:matrixfree, :sparse) || throw(ArgumentError("backend must be :matrixfree or :sparse"))
    1 <= length(seed) <= max_states || throw(ArgumentError("seed must contain 1:max_states states"))
    1 <= n <= max_states || throw(ArgumentError("n must lie in 1:max_states"))
    max_candidates > 0 && maxiter > 0 && eig_maxiter > 0 && krylovdim >= 3 ||
        throw(ArgumentError("candidate/iteration limits must be positive and krylovdim at least 3"))
    isfinite(residual_tol) && residual_tol > 0 || throw(ArgumentError("residual_tol must be finite and positive"))
    _validate_tolerances(tol, degen_tol)
    b = _selected_basis(seed, seed.states; restrictions)
    A = matrixfree(H, b; threaded)
    initial = nothing
    target_n = n
    for iteration in 1:maxiter
        action = backend === :matrixfree ? A : assemble(A.forward, b)
        # Include a guard level when a previous basis exposed a multiplet.
        requested = min(length(b), target_n + (target_n > n))
        local E, external, result, projected
        while true
            E, cluster_complete = _selected_eigenpairs(action, b, n, requested, initial;
                residual_tol, tol, degen_tol, eig_maxiter, krylovdim, dense_below, threaded)
            projected = action * E.vectors - E.vectors * Diagonal(E.values)
            external = try
                _external_action(A, E.vectors; restrictions, max_candidates, threaded)
            catch e
                e isa _CandidateLimit || rethrow()
                result = SelectedEigen(b, E, fill(Inf, length(E.values)), Inf, iteration, nothing)
                throw(SelectionConvergenceError(:max_candidates, result))
            end
            residuals = Float64[hypot(norm(@view(projected[:, j])), norm(@view(external.values[:, j])))
                                for j in eachindex(E.values)]
            result = SelectedEigen(b, E, residuals, norm(residuals), iteration, size(external.values, 1))
            isfinite(result.residual_norm) || throw(SelectionConvergenceError(:nonfinite_residual, result))
            result.residual_norm <= residual_tol && length(E.values) >= n || break
            cluster_complete && return result
            if initial !== nothing && size(initial, 2) > length(E.values)
                initial[:, 1:length(E.values)] .= E.vectors
            else
                initial = E.vectors
            end
            # Probe the next level first, then grow the block for larger multiplets.
            requested = min(length(b), requested == n ? n + 1 : 2requested)
        end
        complete = length(E.values) >= n
        !complete && isempty(external.states) &&
            throw(SelectionConvergenceError(:insufficient_states, result))
        iteration < maxiter || throw(SelectionConvergenceError(:maxiter, result))
        projected_norm = norm(projected)
        projected_norm < residual_tol || throw(SelectionConvergenceError(:inner_residual, result))
        budget = complete ? residual_tol * sqrt(max(0, 1 - (projected_norm / residual_tol)^2)) : 0.0
        rows = _enrichment_rows(external.values, budget, max_states - length(b))
        isempty(rows) && throw(SelectionConvergenceError(:max_states, result))
        states = copy(b.states)
        for row in rows
            append!(states, @view external.states[(row - 1) * b.nwords + 1:row * b.nwords])
        end
        enlarged = _selected_basis(b, states; restrictions)
        target_n = max(n, length(E.values))
        initial = _embed_block(E.vectors, b, enlarged)
        b = enlarged
        A = _rebind_action(A, b)
    end
    error("unreachable selection loop exit")
end
