"""
    ConvergenceError <: Exception

Krylov iteration failed to converge the requested eigenpairs. `converged`
counts accepted roots, `normres` gives the per-root residual norms, and
`info` contains the original KrylovKit diagnostics. The final check uses
residuals recomputed with the supplied Hamiltonian.
"""
struct ConvergenceError <: Exception
    converged::Int
    normres::Vector{Float64}
    info::Any
end

"""
    max_normres(e::ConvergenceError) -> Float64

Return the largest residual norm, or `NaN` if no norms are available.
"""
max_normres(e::ConvergenceError) = isempty(e.normres) ? NaN : maximum(e.normres)

function Base.showerror(io::IO, e::ConvergenceError)
    print(io, "ConvergenceError: only $(e.converged) eigenpairs converged")
    if !isempty(e.normres)
        print(io, " (max residual norm = ", max_normres(e), ")")
    end
end
