function _evaluate(L::LanczosResponse{T}, z::Number) where {T}
    shift = L.Eg + L.sign*z
    W = complex(promote_type(T, typeof(shift)))
    iszero(L.R) && return zeros(W, size(L))
    G = cf_block(L.α, L.β, shift)
    R = convert(Matrix{W}, L.R)
    return (L.sign * W(L.prefactor) * R') * G * R
end

function _evaluate(P::PoleResponse{T}, z::Number) where {T}
    W = complex(promote_type(T, typeof(z), eltype(P.poles)))
    result = Matrix{W}(P.a0)
    for n in eachindex(P.poles)
        coef = inv(W(z) - P.poles[n])
        @. result += coef * P.residues[n]
    end
    return result
end

function _evaluate(R::AbstractResponse, zs::AbstractVector{<:Number})
    if isempty(zs)
        W = complex(promote_type(eltype(R), eltype(zs), Float64))
        return Array{W}(undef, size(R)..., 0)
    end
    return stack(z -> _evaluate(R, z), zs)
end

function _evaluate(L::LanczosResponse{T}, zs::AbstractVector{<:Number}) where {T}
    Z = promote_type(T, eltype(zs), typeof(L.Eg))
    return _cf_grid(L.α, L.β, L.R, zs, z -> L.Eg + L.sign*z, Z;
                    sign=L.sign, prefactor=L.prefactor)
end

_evaluate(gf::GreensFunction, z::Number) = _evaluate_gf(R -> _evaluate(R, z), gf)
_evaluate(gf::GreensFunction, zs::AbstractVector{<:Number}) = _evaluate_gf(R -> _evaluate(R, zs), gf)

(R::LanczosResponse)(ω::Number) = _evaluate(R, ω + im * (R.Γ / 2))
(P::PoleResponse)(ω::Number) = _evaluate(P, ω + im * (P.Γ / 2))
(gf::GreensFunction)(ω::Number) = _evaluate_gf(R -> R(ω), gf)

function (G::GridResponse{T,N})(ω::Number) where {T,N}
    i = findfirst(==(ω), G.ω)
    isnothing(i) && throw(ArgumentError("frequency $ω is absent from the stored grid"))
    return G.data[ntuple(_ -> Colon(), N-1)..., i]
end

function _evaluate_gf(f, gf::GreensFunction)
    add = isnothing(gf.addition) ? nothing : f(gf.addition)
    rem = isnothing(gf.removal) ? nothing : f(gf.removal)
    return _canonical_sum(add, rem)
end

function _canonical_sum(add, rem)
    isnothing(rem) && return add
    transposed = permutedims(rem, (2, 1, 3:ndims(rem)...))
    isnothing(add) && return transposed
    size(add) == size(transposed) || throw(DimensionMismatch("GF channel dimensions differ"))
    return add + transposed
end
