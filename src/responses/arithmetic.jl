function Base.:*(a::Number, L::LanczosResponse{T}) where {T}
    S = promote_type(T, typeof(a))
    return LanczosResponse{S}(convert(Vector{Matrix{S}}, L.α), convert(Vector{Matrix{S}}, L.β),
                              convert(Matrix{S}, L.R), L.Eg, L.Γ, L.sign,
                              S(a) * S(L.prefactor), L.converged)
end

function Base.:*(a::Number, P::PoleResponse{T}) where {T}
    S = promote_type(T, typeof(a))
    return PoleResponse{S}(S(a) * P.a0, P.poles, [S(a) * r for r in P.residues], P.Eg, P.Γ)
end

Base.:*(a::Number, G::GridResponse{T,N}) where {T,N} =
    GridResponse{promote_type(T, typeof(a)),N}(a .* G.data, G.ω, G.Eg, G.Γ)

function _map_channels(f, gf::GreensFunction)
    add = isnothing(gf.addition) ? nothing : f(gf.addition)
    rem = isnothing(gf.removal) ? nothing : f(gf.removal)
    return GreensFunction(add, rem)
end

Base.:*(a::Number, gf::GreensFunction) = _map_channels(R -> a * R, gf)
Base.:*(R::AbstractResponse, a::Number) = a * R
Base.:-(R::AbstractResponse) = -one(eltype(R)) * R
Base.:-(A::AbstractResponse, B::AbstractResponse) = A + (-B)

"""
    adjoint(response::PoleResponse)
    adjoint(response::LanczosResponse)
    adjoint(response::GridResponse)
    adjoint(response::GreensFunction)

For an analytic response, return the Schwarz reflection `F(conj(z))'` as
a pole response. For a sampled grid, take the pointwise adjoint at each
stored frequency. A Green function applies the operation to each channel.
"""
function Base.adjoint(P::PoleResponse{T}) where {T}
    return PoleResponse{T}(Matrix(P.a0'), P.poles, [Matrix(r') for r in P.residues], P.Eg, P.Γ)
end

Base.adjoint(L::LanczosResponse) = adjoint(to_pole(L))
Base.adjoint(gf::GreensFunction) = _map_channels(adjoint, gf)

function Base.adjoint(G::GridResponse{T,N}) where {T,N}
    N >= 3 || throw(ArgumentError("adjoint requires a grid with row and column axes"))
    data = permutedims(G.data, (2, 1, 3:N...))
    return GridResponse{T,N}(conj!(data), G.ω, G.Eg, G.Γ)
end

"""
    +(A::PoleResponse, B::PoleResponse)

Add responses in a common energy frame and linewidth. Sort by pole energy
and combine residues only at exactly equal energies, preserving close levels.
"""
function Base.:+(A::PoleResponse, B::PoleResponse)
    size(A) == size(B) || throw(DimensionMismatch("pole response dimensions differ"))
    (A.Eg, A.Γ) == (B.Eg, B.Γ) ||
        throw(ArgumentError("pole responses must share their energy reference and broadening"))
    a0 = A.a0 + B.a0
    S = eltype(a0)
    energies = vcat(A.poles, B.poles)
    poles = Float64[]
    residues = Matrix{S}[]
    for i in sortperm(energies)
        e = energies[i]
        r = i <= length(A.poles) ? A.residues[i] : B.residues[i-length(A.poles)]
        if !isempty(poles) && e == last(poles)
            residues[end] .+= r
        else
            push!(poles, e)
            push!(residues, Matrix{S}(r))
        end
    end
    return PoleResponse{S}(a0, poles, residues, A.Eg, A.Γ)
end

Base.:+(A::LanczosResponse, B::LanczosResponse) = to_pole(A) + to_pole(B)
Base.:+(A::LanczosResponse, B::PoleResponse) = to_pole(A) + B
Base.:+(A::PoleResponse, B::LanczosResponse) = A + to_pole(B)

function Base.:+(A::GridResponse, B::GridResponse)
    size(A) == size(B) || throw(DimensionMismatch("grid response dimensions differ"))
    (A.ω, A.Eg, A.Γ) == (B.ω, B.Eg, B.Γ) ||
        throw(ArgumentError("sampled responses must share their grid, energy reference and broadening"))
    return GridResponse(A.data + B.data, A.ω, A.Eg, A.Γ)
end

function Base.:+(A::GreensFunction, B::GreensFunction)
    return GreensFunction(_channel_add(A.addition, B.addition), _channel_add(A.removal, B.removal))
end

_channel_add(a, b) = isnothing(a) ? b : isnothing(b) ? a : a + b
_channel_add(::GridResponse, ::Union{LanczosResponse,PoleResponse}) =
    throw(ArgumentError("sample both channels on the same grid before adding"))
_channel_add(a::Union{LanczosResponse,PoleResponse}, b::GridResponse) = _channel_add(b, a)

function _gf_promote_channels(add, rem)
    if add isa Union{LanczosResponse,PoleResponse} && rem isa Union{LanczosResponse,PoleResponse}
        if (add isa LanczosResponse) != (rem isa LanczosResponse)
            add, rem = to_pole(add), to_pole(rem)
        end
    elseif !(add isa GridResponse && rem isa GridResponse && ndims(add.data) == ndims(rem.data))
        throw(ArgumentError("incompatible Green function channels, convert to a common representation"))
    end
    S = promote_type(eltype(add), eltype(rem))
    widen(r) = eltype(r) === S ? r : one(S) * r
    return widen(add), widen(rem)
end
