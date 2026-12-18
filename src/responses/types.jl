"""
    AbstractResponse{T}

Abstract supertype for frequency-dependent responses with coefficient type `T`.
"""
abstract type AbstractResponse{T<:Number} end

Base.eltype(::Type{<:AbstractResponse{T}}) where {T} = T
Base.eltype(::AbstractResponse{T}) where {T} = T
Base.size(R::AbstractResponse, d::Integer) = d <= length(size(R)) ? size(R)[d] : 1

"""
    LanczosResponse(α, β, R, Eg, Γ, sign, prefactor, converged=true)

Store a block-tridiagonal Lanczos Hamiltonian with diagonal blocks `α`
and lower off-diagonal blocks `β`. The initial QR factor `R` maps the
original source columns to the first active block.

At frequency `z` the response is `sign * prefactor * R' * G₁ * R`, where
`G₁` is the first diagonal block of the resolvent at `Eg + sign*z`.
Use `sign = 1` for neutral and addition channels and `-1` for removal.
Calling the response at `ω` sets `z = ω + im*Γ/2`, with `Γ` the full width
at half maximum. Check `converged` before converting to poles or samples.
"""
struct LanczosResponse{T} <: AbstractResponse{T}
    α::Vector{Matrix{T}}
    β::Vector{Matrix{T}}
    R::Matrix{T}
    Eg::Float64
    Γ::Float64
    sign::Int
    prefactor::T
    converged::Bool

    function LanczosResponse{T}(α::Vector{Matrix{T}}, β::Vector{Matrix{T}},
                                 R::Matrix{T}, Eg::Float64, Γ::Float64,
                                 sign::Int, prefactor::T, converged::Bool=true) where {T}
        isempty(α) && throw(ArgumentError("LanczosResponse requires at least one diagonal block"))
        length(β) == length(α) - 1 || throw(ArgumentError("length(β) must equal length(α) - 1"))
        for (k, a) in enumerate(α)
            size(a, 1) == size(a, 2) || throw(ArgumentError("α[$k] must be square"))
        end
        for (k, b) in enumerate(β)
            size(b) == (size(α[k+1], 1), size(α[k], 1)) ||
                throw(ArgumentError("β[$k] must connect blocks $k and $(k+1)"))
        end
        size(R, 1) == size(first(α), 1) || throw(ArgumentError("R must have as many rows as α[1]"))
        sign in (1, -1) || throw(ArgumentError("sign must be +1 or -1"))
        return new{T}(α, β, R, Eg, Γ, sign, prefactor, converged)
    end
end

function LanczosResponse(α::Vector{<:AbstractMatrix{T}}, β::Vector{<:AbstractMatrix{T}},
                         R::AbstractMatrix{T}, Eg::Real, Γ::Real, sign::Integer,
                         prefactor::T, converged::Bool=true) where {T}
    return LanczosResponse{T}(Vector{Matrix{T}}(α), Vector{Matrix{T}}(β), Matrix{T}(R),
                               Float64(Eg), Float64(Γ), Int(sign), prefactor, converged)
end

Base.size(L::LanczosResponse) = (size(L.R, 2), size(L.R, 2))

function Base.show(io::IO, L::LanczosResponse{T}) where {T}
    print(io, "LanczosResponse{$T}(K=$(length(L.α)), B_active=$(size(L.R, 1)), " *
              "B_raw=$(size(L.R, 2)), Eg=$(L.Eg), Γ=$(L.Γ), sign=$(L.sign), converged=$(L.converged))")
end

"""
    PoleResponse(poles, residues; a0=nothing, Eg=0.0, Γ)
    PoleResponse(a0, poles, residues, Eg, Γ)

Represent `a0 + Σₙ residues[n] / (z - poles[n])`. The stored poles are
already relative to the reference energy `Eg`. All residues have the same
shape as the constant term `a0`, which defaults to zero. Supply `a0`
explicitly for a constant response without poles.
"""
struct PoleResponse{T} <: AbstractResponse{T}
    a0::Matrix{T}
    poles::Vector{Float64}
    residues::Vector{Matrix{T}}
    Eg::Float64
    Γ::Float64

    function PoleResponse{T}(a0::Matrix{T}, poles::Vector{Float64},
                             residues::Vector{Matrix{T}}, Eg::Float64, Γ::Float64) where {T}
        length(poles) == length(residues) || throw(ArgumentError("supply one residue per pole"))
        all(r -> size(r) == size(a0), residues) ||
            throw(ArgumentError("all residues must have the same size as a0"))
        new{T}(a0, poles, residues, Eg, Γ)
    end
end

function PoleResponse(poles::AbstractVector{<:Real}, residues::AbstractVector{<:AbstractMatrix{T}};
                      a0::Union{AbstractMatrix{T},Nothing}=nothing, Eg::Real=0.0, Γ::Real) where {T}
    if a0 === nothing
        isempty(residues) && throw(ArgumentError("supply a0 explicitly for empty residues"))
        a0 = zeros(T, size(first(residues)))
    end
    return PoleResponse(a0, poles, residues, Eg, Γ)
end

function PoleResponse(a0::AbstractMatrix{T}, poles::AbstractVector{<:Real},
                      residues::AbstractVector{<:AbstractMatrix{T}}, Eg::Real, Γ::Real) where {T}
    return PoleResponse{T}(Matrix{T}(a0), Vector{Float64}(poles),
                           Vector{Matrix{T}}(residues), Float64(Eg), Float64(Γ))
end

Base.size(P::PoleResponse) = size(P.a0)

function Base.show(io::IO, P::PoleResponse{T}) where {T}
    print(io, "PoleResponse{$T}(n_poles=$(length(P.poles)), size=$(size(P)), Eg=$(P.Eg), Γ=$(P.Γ))")
end

"""
    GridResponse(data, ω; Eg=0.0, Γ)
    GridResponse(data, ω, Eg, Γ)

Store samples along the last axis of `data` at the frequencies `ω`,
relative to `Eg` with Lorentzian width `Γ`. The response size excludes
the frequency axis.
"""
struct GridResponse{T,N} <: AbstractResponse{T}
    data::Array{T,N}
    ω::Vector{Float64}
    Eg::Float64
    Γ::Float64

    function GridResponse{T,N}(data::Array{T,N}, ω::Vector{Float64},
                               Eg::Float64, Γ::Float64) where {T,N}
        N > 0 && size(data, N) == length(ω) ||
            throw(ArgumentError("the last data dimension must match the frequency grid"))
        new{T,N}(data, ω, Eg, Γ)
    end
end

GridResponse(data::Array, ω::AbstractVector{<:Real}; Eg::Real=0.0, Γ::Real) =
    GridResponse(data, ω, Eg, Γ)

GridResponse(data::Array{T,N}, ω::AbstractVector{<:Real}, Eg::Real, Γ::Real) where {T,N} =
    GridResponse{T,N}(data, Vector{Float64}(ω), Float64(Eg), Float64(Γ))

Base.size(G::GridResponse) = Base.front(size(G.data))

function Base.show(io::IO, G::GridResponse{T,N}) where {T,N}
    grid = isempty(G.ω) ? "[]" : "[$(first(G.ω)), $(last(G.ω))]"
    print(io, "GridResponse{$T,$N}(size=$(size(G.data)), ω=$grid ($(length(G.ω)) pts), " *
              "Eg=$(G.Eg), Γ=$(G.Γ))")
end

"""
    GreensFunction(addition, removal)

Combine particle-addition and particle-removal responses. Use `nothing`
for an omitted channel. The canonical Green function is
`addition(z) + transpose(removal(z))`, with no complex conjugation.
The channels must agree in orbital dimensions after transposition.
Compatible coefficient types are promoted, and a Lanczos channel paired
with a pole response is converted to poles.
"""
struct GreensFunction{T,R<:AbstractResponse{T}} <: AbstractResponse{T}
    addition::Union{Nothing,R}
    removal::Union{Nothing,R}

    function GreensFunction{T,R}(addition::Union{Nothing,R},
                                 removal::Union{Nothing,R}) where {T,R<:AbstractResponse{T}}
        if isnothing(addition) && isnothing(removal)
            throw(ArgumentError("GreensFunction requires at least one channel"))
        elseif !isnothing(addition) && !isnothing(removal) &&
               applicable(size, addition) && applicable(size, removal)
            size(addition) == reverse(size(removal)) ||
                throw(DimensionMismatch("addition and transposed removal must have matching dimensions"))
        end
        return new{T,R}(addition, removal)
    end
end

function GreensFunction(addition::AbstractResponse, removal::AbstractResponse)
    if typeof(addition) !== typeof(removal)
        addition, removal = _gf_promote_channels(addition, removal)
    end
    return GreensFunction{eltype(addition),typeof(addition)}(addition, removal)
end

GreensFunction(add::R, ::Nothing) where {R<:AbstractResponse} =
    GreensFunction{eltype(R),R}(add, nothing)
GreensFunction(::Nothing, rem::R) where {R<:AbstractResponse} =
    GreensFunction{eltype(R),R}(nothing, rem)
GreensFunction(::Nothing, ::Nothing) = throw(ArgumentError("GreensFunction requires at least one channel"))

Base.size(gf::GreensFunction) = isnothing(gf.addition) ? reverse(size(gf.removal)) : size(gf.addition)

function Base.show(io::IO, GF::GreensFunction{T,R}) where {T,R}
    channels = String[]
    isnothing(GF.addition) || push!(channels, "addition")
    isnothing(GF.removal)  || push!(channels, "removal")
    print(io, "GreensFunction{$T,$R}(channels=$(join(channels, ", ")))")
end
