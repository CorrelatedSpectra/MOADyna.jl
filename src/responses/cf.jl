"""
    cf_block(α, β, z)

Return the first diagonal block of `(z*I - T_K)⁻¹` for the block-tridiagonal
matrix with diagonal blocks `α` and lower off-diagonal blocks `β`.
The recurrence eliminates blocks from the tail,

    G_k = (z*I - α[k] - β[k]' * G_{k+1} * β[k])⁻¹.

The last block has no self-energy. If a tail is singular at a regular
frequency, solve the projected system directly at that same frequency.
A trailing `β[K]` beyond the last diagonal block is ignored.
"""
function cf_block(α::Vector{<:AbstractMatrix}, β::Vector{<:AbstractMatrix}, z::Number)
    K = length(α)
    K >= 1 || throw(ArgumentError("cf_block: α stack is empty"))
    length(β) in (K-1, K) || throw(ArgumentError("cf_block: inconsistent β stack length"))
    W = complex(float(promote_type(eltype(eltype(α)), eltype(eltype(β)), typeof(z))))
    if all(a -> size(a) == (1, 1), α) && all(k -> size(β[k]) == (1, 1), 1:K-1)
        return fill(_scalar_cf(α, β, W(z)), 1, 1)
    end
    widths = _block_widths(α, β)
    n = first(widths)
    right = Matrix{W}(I, n, n)
    solved = similar(right)
    width = maximum(widths)
    factors = Matrix{W}(undef, width, width)
    betas = [convert(Matrix{W}, β[k]) for k in 1:K-1]
    _cf_solve!(solved, α, betas, right, W(z), factors, similar(factors)) && return solved
    return _dense_block_resolvent_action(α, β, W(z), right)[1:n, :]
end

function _scalar_cf(α, β, z::W) where {W}
    g = inv(z - W(α[end][1, 1]))
    for k in length(α)-1:-1:1
        isfinite(g) || break
        b = W(β[k][1, 1])
        g = inv(z - W(α[k][1, 1]) - conj(b) * g * b)
    end
    return !isfinite(g) && isfinite(z) ? _dense_scalar_cf(α, β, z) : g
end

_dense_scalar_cf(α, β, z) =
    _dense_block_resolvent_action(α, β, z, ones(typeof(z), 1, 1))[1, 1]

# Pack the chain once. Even with rank-one active blocks R may have many columns.
function _scalar_cf_grid!(out::Array{W,3}, α, β, left, right, ω, z_at::F) where {W,F}
    K = length(α)
    a = W[ak[1, 1] for ak in α]
    b² = real(W)[abs2(W(β[k][1, 1])) for k in 1:K-1]
    # Retain the factored product when a coupling cannot be squared safely.
    factored = any(k -> !isfinite(b²[k]) || (b²[k] < floatmin(real(W)) && !iszero(β[k][1, 1])),
                   eachindex(b²))
    @inbounds for (i, w) in enumerate(ω)
        z = W(z_at(w))
        if factored
            g = _scalar_cf(α, β, z)
        else
            g = inv(z - a[K])
            for k in K-1:-1:1
                isfinite(g) || break
                g = inv(z - a[k] - b²[k] * g)
            end
            !isfinite(g) && isfinite(z) && (g = _dense_scalar_cf(α, β, z))
        end
        for col in axes(right, 2), row in axes(left, 1)
            out[row, col, i] = left[row, 1] * g * right[1, col]
        end
    end
    return out
end

function _cf_grid(α::Vector{<:AbstractMatrix}, β::Vector{<:AbstractMatrix},
                  R::AbstractMatrix, ω, z_at::F, ::Type{Z};
                  sign::Integer=1, prefactor=nothing,
                  raw_block_size::Int=size(R, 2)) where {F,Z}
    W = complex(float(promote_type(eltype(eltype(α)), eltype(eltype(β)), eltype(R), Z)))
    out = Array{W,3}(undef, raw_block_size, raw_block_size, length(ω))
    length(ω) == 0 && return out
    widths = _block_widths(α, β)
    K = length(α)
    size(R) == (widths[1], raw_block_size) ||
        throw(DimensionMismatch("CF source factor dimensions"))
    iszero(R) && return fill!(out, zero(W))

    right = convert(Matrix{W}, R)
    left = isnothing(prefactor) ? Matrix(right') : (sign * W(prefactor)) * right'
    if all(==(1), widths)
        return _scalar_cf_grid!(out, α, β, left, right, ω, z_at)
    end

    M = sum(widths)
    shifts = nothing
    # Amortize diagonalization over long grids when the projected weights
    # cost less per frequency than the block solves.
    if W === ComplexF64 && ω isa AbstractVector && M <= 512 &&
       length(ω) >= max(192, M) && M * raw_block_size^2 <= 2sum(b -> b^3, widths)
        shifts = W[z_at(w) for w in ω]
        _hermitian_cf_grid!(out, α, β, right, left, shifts, widths) && return out
    end

    nmax = maximum(widths)
    factors = Matrix{W}(undef, nmax, nmax)
    coupling = similar(factors)
    solved = similar(right)
    betas = [convert(Matrix{W}, β[k]) for k in 1:K-1]
    for (i, w) in enumerate(isnothing(shifts) ? ω : shifts)
        z = isnothing(shifts) ? W(z_at(w)) : w
        if !_cf_solve!(solved, α, betas, right, z, factors, coupling)
            # A singular tail does not imply a pole of the full system.
            dense = _dense_block_resolvent_action(α, β, z, right)
            copyto!(solved, view(dense, axes(right, 1), :))
        end
        mul!(view(out, :, :, i), left, solved)
    end
    return out
end

# Form the next Schur complement before reusing the current factor storage.
function _cf_solve!(solved, α, β, right, z, factors, coupling)
    K = length(α)
    for k in K:-1:1
        rows = axes(α[k], 1)
        current = view(factors, rows, rows)
        @inbounds for j in rows, i in rows
            current[i, j] = i == j ? z - α[k][i, j] : -α[k][i, j]
        end
        if k < K
            rhs = view(coupling, axes(β[k])...)
            mul!(current, adjoint(β[k]), rhs, -one(z), one(z))
        end
        factor = lu!(current; check=false)
        if isfinite(z) && (!issuccess(factor) || !all(i -> isfinite(current[i,i]), rows))
            return false
        end
        if k == 1
            ldiv!(factor, copyto!(solved, right))
        else
            rhs = view(coupling, axes(β[k-1])...)
            ldiv!(factor, copyto!(rhs, β[k-1]))
        end
    end
    return true
end

# Use a spectral expansion for long grids of well-resolved Hermitian chains.
function _hermitian_cf_grid!(out, α, β, right, left, shifts, widths)
    all(isfinite, shifts) && all(ishermitian, α) || return false
    T = _build_T_K(α, β, ComplexF64)
    M = size(T, 1)
    scale = max(1.0, opnorm(T, Inf), maximum(z -> abs(real(z)), shifts))
    minimum(z -> abs(imag(z)), shifts) > M * sqrt(eps(Float64)) * scale || return false
    F = eigen!(Hermitian(T))
    top = view(F.vectors, 1:first(widths), :)
    bra, ket = left * top, top' * right
    b = size(out, 1)
    weights = Matrix{ComplexF64}(undef, b*b, M)
    @inbounds for n in 1:M, j in 1:b, i in 1:b
        weights[i+(j-1)*b, n] = bra[i,n] * ket[n,j]
    end
    all(isfinite, weights) || return false
    D = Matrix{ComplexF64}(undef, M, length(shifts))
    @inbounds for (i, z) in enumerate(shifts), n in 1:M
        d = inv(z - F.values[n])
        isfinite(d) || return false
        D[n, i] = d
    end
    mul!(reshape(out, b*b, length(shifts)), weights, D)
    return all(isfinite, out)
end
