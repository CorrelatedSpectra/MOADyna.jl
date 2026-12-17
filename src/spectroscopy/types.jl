"""
    LanczosChunk{T}

Projected Hamiltonian blocks `α`, `β` and the source factor `R` from one
Lanczos run. Columns of `R` retain the original transition order even after
rank deflation. `ψ_index` selects the initial state and `ω_in_index` selects
the incident energy for RIXS (zero for XAS and fluorescence yield).
A dark transition has zero `R`, zero iterations and no spectral weight.
"""
struct LanczosChunk{T<:Number}
    α::Vector{Matrix{T}}
    β::Vector{Matrix{T}}
    R::Matrix{T}
    raw_block_size::Int
    ψ_index::Int
    ω_in_index::Int
    n_iter::Int
    converged::Bool
end

"""
    SpectraTensor{S,T,N,F}

A spectrum with an `N`-dimensional array `tensor` of element type `S`,
sampled on `ω_grid` of type `F`. RIXS uses a pair of incident and energy-loss
grids. Frequency axes come last, preceded by any polarisation and state axes.
`Eg` is the reference energy. `block_size` counts the source columns before
deflation. `metadata` records the observable and calculation settings.

When available, `chunks` stores Lanczos data with real precision `T`.
Algebraic combinations and thermal averages retain only the sampled tensor.
"""
struct SpectraTensor{S<:Number, T<:Real, N, F}
    tensor::Array{S, N}
    chunks::Union{Nothing, Vector{LanczosChunk{Complex{T}}}}
    ω_grid::F
    Eg::Float64
    block_size::Int
    metadata::Dict{Symbol,Any}

    function SpectraTensor{S, T, N, F}(tensor, chunks, ω_grid, Eg,
                                       block_size, metadata) where {S<:Number, T<:Real, N, F}
        return new{S, T, N, F}(tensor, chunks, ω_grid, Eg, block_size, metadata)
    end
end

# Derived results keep the Lanczos precision even when they drop the chunks.
function _derived_spectrum(s::SpectraTensor{S,T}, tensor, metadata;
                           chunks=nothing, grid=s.ω_grid, Eg=s.Eg) where {S,T}
    return SpectraTensor{eltype(tensor),T,ndims(tensor),typeof(grid)}(
        tensor, chunks, grid, Eg, s.block_size, metadata)
end

"""
    find_chunk(result; ψ_index=1, ω_in_index=0)

Find the retained Lanczos data for a state and, for RIXS, an incident grid index.
"""
function find_chunk(result::SpectraTensor; ψ_index::Int=1, ω_in_index::Int=0)
    result.chunks === nothing && throw(ArgumentError("this spectrum has no retained chunks"))
    for c in result.chunks
        c.ψ_index == ψ_index && c.ω_in_index == ω_in_index && return c
    end
    throw(ArgumentError("no chunk for ψ_index=$ψ_index and ω_in_index=$ω_in_index"))
end

struct BlockTriDiagonal{T<:Number}
    α::Vector{Matrix{T}}
    β::Vector{Matrix{T}}
    R::Matrix{T}
end
tridiagonal(c::LanczosChunk) = BlockTriDiagonal(c.α, c.β, c.R)

function _chunk_response(c::LanczosChunk{T}, Eg, Γ) where {T}
    β = length(c.β) == length(c.α) ? c.β[1:end-1] : c.β
    return Responses.LanczosResponse{T}(c.α, β, c.R, Float64(Eg), Float64(Γ), 1,
                                        one(T), c.converged)
end

"""
    poles(result; ψ_index=1, ω_in_index=0)

Return the absolute energies `E` and residue matrices `weight` of one chunk.
Its response is the sum of `weight / (ω + result.Eg + im*Γ/2 - E)`.
"""
function poles(result::SpectraTensor; ψ_index::Int=1, ω_in_index::Int=0)
    c = find_chunk(result; ψ_index, ω_in_index)
    P = Responses.to_pole(_chunk_response(c, result.Eg, 0))
    return [(E=p + P.Eg, weight=r) for (p, r) in zip(P.poles, P.residues)]
end

function Base.show(io::IO, c::LanczosChunk{T}) where {T}
    print(io, "LanczosChunk{", T, "}(",
          "n_iter=", c.n_iter, ", ",
          "block=", size(c.R, 1), "×", c.raw_block_size,
          c.ω_in_index == 0 ? "" : ", ω_in_index=$(c.ω_in_index)",
          ", ψ_index=", c.ψ_index,
          ", converged=", c.converged, ")")
end

function Base.show(io::IO, st::SpectraTensor{S,T,N}) where {S,T,N}
    print(io, "SpectraTensor{", S, ", ", T, "}(")
    print(io, "tensor=Array{", S, ",", N, "} of size ", size(st.tensor))
    if st.chunks !== nothing
        print(io, ", chunks=", length(st.chunks))
    else
        print(io, ", chunks=nothing")
    end
    print(io, ", Eg=", st.Eg, ", block_size=", st.block_size, ")")
end
