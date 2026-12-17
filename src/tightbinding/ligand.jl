"""
    ligand_basis(h, correlated; depth=1, atol=0.0, rtol=nothing)
    ligand_basis(cluster::FiniteCluster, correlated; kwargs...)

Rotate the ligand orbitals so their first block spans the direct coupling to the
ordered `correlated` indices. The correlated orbitals are unchanged and appear
first in the new basis. All ligand orbitals, including the remaining tail, are
retained, so this is a complete unitary transformation.

Returns a named tuple with `hamiltonian = U' * h * U`, the full `U` (old rows,
new columns), and index ranges `correlated`, `direct`, and `tail`. Use the same
`U` with [`rotate`](@ref MOADyna.Algebra.rotate) to transform other operators.

Singular values above `max(atol, rtol*smax)` define the direct block. The default
`rtol` is the coupling-matrix dimension times machine precision.
For full column rank, its columns follow the correlated orbital order through
the polar factor of the coupling matrix: the direct coupling is then Hermitian
positive definite. Otherwise, the direct block uses the nonzero left singular
vectors.

With `depth > 1`, repeat the reduction in the remaining tail, coupling each
new ligand block to its predecessor. The additional field `blocks` lists
the nonempty ligand ranges, starting with `direct`. Iteration stops when the
tail is exhausted or the next coupling vanishes within tolerance. By default,
subsequent steps also suppress roundoff on the scale of the ligand Hamiltonian.
An explicit `rtol` is relative to the largest singular value at each step.

`coupling_residual` is the norm of the correlated-to-tail coupling and
`tail_coupling` is the norm of the last ligand block's coupling to the
remaining tail. No orbitals are discarded.
"""
function ligand_basis(h::AbstractMatrix{<:Number}, correlated;
                      depth::Integer=1, atol::Real=0.0, rtol=nothing)
    depth >= 1 || throw(ArgumentError("depth must be at least one"))
    n = size(h, 1)
    size(h, 2) == n || throw(DimensionMismatch("the one-electron Hamiltonian must be square"))
    all(isfinite, h) || throw(ArgumentError("Hamiltonian entries must be finite"))
    isapprox(h, h'; atol=1e-10, rtol=1e-10) || throw(ArgumentError("the Hamiltonian must be Hermitian"))
    indices = collect(correlated)
    !isempty(indices) && all(i -> i isa Integer && 1 <= i <= n, indices) ||
        throw(ArgumentError("supply correlated orbital indices within 1:$n"))
    allunique(indices) || throw(ArgumentError("correlated orbital indices must be distinct"))
    environment = setdiff(1:n, indices)
    nd, nl = length(indices), length(environment)
    isfinite(atol) && atol >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
    relative = rtol === nothing ? max(nd, nl) * eps(Float64) : rtol
    relative isa Real && isfinite(relative) && relative >= 0 ||
        throw(ArgumentError("rtol must be finite and nonnegative"))
    T = promote_type(Float64, eltype(h))
    U = zeros(T, n, n)
    for (new, old) in enumerate(indices)
        U[old, new] = 1
    end
    width = 0
    if nl > 0
        Q, width = _ligand_rotation(Matrix{T}(h[environment, indices]), atol, relative)
        U[environment, nd+1:n] = Q
    end
    direct = nd+1:nd+width
    tail = nd+width+1:n
    current = direct
    if depth > 1
        blocks = isempty(direct) ? UnitRange{Int}[] : [direct]
        threshold = rtol === nothing ?
            max(atol, relative * opnorm(view(h, environment, environment), Inf)) : atol
        for _ in 2:depth
            (isempty(current) || isempty(tail)) && break
            V = view(U, :, tail)
            coupling = V' * (h * view(U, :, current))
            Q, width = _ligand_rotation(coupling, threshold, relative)
            width == 0 && break
            U[:, tail] = V * Q
            current = first(tail):first(tail)+width-1
            push!(blocks, current)
            tail = last(current)+1:n
        end
    end
    transformed = U' * h * U
    result = (; hamiltonian=transformed, U, correlated=1:nd, direct, tail,
              coupling_residual=norm(transformed[tail, 1:nd]),
              tail_coupling=norm(transformed[tail, current]))
    return depth == 1 ? result : (; result..., blocks)
end

# The polar factor fixes the order of equally many source and target channels.
function _ligand_rotation(coupling, atol, rtol)
    factor = svd(coupling; full=true)
    width = count(>(max(atol, rtol * first(factor.S))), factor.S)
    Q = factor.U
    if width == size(coupling, 2)
        Q[:, 1:width] = Q[:, 1:width] * factor.Vt
    end
    return Q, width
end

ligand_basis(cluster::FiniteCluster, correlated; kwargs...) =
    ligand_basis(cluster.hamiltonian, correlated; kwargs...)
