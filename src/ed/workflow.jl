"""
    Eigenstates

Eigenvalues and eigenvectors together with the basis used for the solve.
`values` and `vectors` refer to the underlying `eigen` result. `backend`
records the operator representation. Adaptive solves also return
[`SelectedEigen`](@ref) diagnostics in `selection`.
"""
struct Eigenstates{E<:LinearAlgebra.Eigen,S<:Union{Nothing,SelectedEigen}}
    basis::EagerBasis
    eigen::E
    backend::Symbol
    selection::S
end

function Base.getproperty(states::Eigenstates, name::Symbol)
    name in (:values, :vectors) && return getproperty(getfield(states, :eigen), name)
    return getfield(states, name)
end

Base.propertynames(::Eigenstates, private::Bool=false) =
    (:values, :vectors, :basis, :backend, :selection, :eigen)

"""
    eigen(H, hilbert::Hilbert; restrictions, backend=:sparse, adaptive=false,
          n=1, tol=nothing, kwargs...) -> Eigenstates
    eigen(H, model::ShellModel; restrictions, kwargs...) -> Eigenstates

Construct a basis and return the eigenpairs with their basis. Specify
`restrictions` as a single restriction, a tuple or vector of restrictions,
or `nothing` for the whole Hilbert space. The default uses the complete
restricted basis. Set `backend=:matrixfree` to avoid storing matrix entries.

With `adaptive=true`, [`selected_eigen`](@ref) enlarges a seed basis until
the full residual norm is at most `tol`. This requires `which=:SR`. Supply
a `seed` basis or sample `seed_size` allowed states (default `krylovdim`).
`rng` controls sampling and `seed_max_work=100_000` limits the work spent
counting configurations. Check that the seed reaches the sectors of interest.

`max_states` and `max_candidates` bound retained and generated states.
`selection_maxiter=50` limits outer iterations and `maxiter=300` controls
the inner solver. Use `x0` only for a fixed basis. The default tolerance
and other solver options follow `eigen(H, basis)`.
"""
function LinearAlgebra.eigen(H::OperatorSum, h::Hilbert;
                             restrictions, backend::Symbol=:sparse, adaptive::Bool=false,
                             n::Int=1, which::Symbol=:SR, tol::Union{Nothing,Real}=nothing,
                             degen_tol::Real=1e-8, maxiter::Int=300,
                             krylovdim::Int=max(20, 2n + 10), dense_below::Int=1024,
                             x0=nothing, threaded=:auto,
                             seed::Union{Nothing,EagerBasis}=nothing,
                             seed_size::Union{Nothing,Int}=nothing,
                             rng::Union{Nothing,AbstractRNG}=nothing,
                             seed_max_work::Union{Nothing,Int}=nothing,
                             max_states::Union{Nothing,Int}=nothing,
                             max_candidates::Union{Nothing,Int}=max_states,
                             selection_maxiter::Union{Nothing,Int}=nothing)
    backend in (:sparse, :matrixfree) ||
        throw(ArgumentError("backend must be :sparse or :matrixfree"))
    _validate_eigen_options(n, which, tol, degen_tol, maxiter, krylovdim, threaded)
    rs = _restriction_list(restrictions)
    if !adaptive
        all(isnothing, (seed, seed_size, rng, seed_max_work, max_states,
                        max_candidates, selection_maxiter)) ||
            throw(ArgumentError("seed and selection limits require adaptive=true"))
        b = basis(h, rs...)
        E = eigen(H, b; backend, n, which, tol, degen_tol, maxiter, krylovdim,
                  dense_below, x0, threaded)
        return Eigenstates(b, E, backend, nothing)
    end
    which === :SR || throw(ArgumentError("adaptive eigen supports only which=:SR"))
    x0 === nothing || throw(ArgumentError("use seed, not x0, for an adaptive solve"))
    limit = something(max_states, typemax(Int))
    candidates = something(max_candidates, typemax(Int))
    limit >= n || throw(ArgumentError("max_states must be at least n"))
    if seed === nothing
        count = seed_size === nothing ? min(krylovdim, limit) : seed_size
        1 <= count <= limit || throw(ArgumentError("seed_size must lie in 1:max_states"))
        seed, dimension = _sample_basis(h, rs, count;
            rng=something(rng, MersenneTwister(0)), max_work=something(seed_max_work, 100_000))
        dimension >= n || throw(ArgumentError("the allowed space contains fewer than n states"))
    else
        seed_size === nothing || throw(ArgumentError("specify seed or seed_size, not both"))
        _same_encoding(EncodingMap(h), seed.encoding) ||
            throw(ArgumentError("seed must use the supplied Hilbert space"))
    end
    tolerance = tol === nothing ? _default_eigen_tol(eltype(H)) : tol
    selected = selected_eigen(H, seed; restrictions=rs, backend, n,
                              residual_tol=tolerance, max_states=limit,
                              max_candidates=candidates, maxiter=something(selection_maxiter, 50),
                              eig_maxiter=maxiter, krylovdim, degen_tol, dense_below, threaded)
    return Eigenstates(selected.basis, selected.eigen, backend, selected)
end

LinearAlgebra.eigen(H::OperatorSum, model::ShellModel; kwargs...) =
    eigen(H, model.hilbert; kwargs...)
