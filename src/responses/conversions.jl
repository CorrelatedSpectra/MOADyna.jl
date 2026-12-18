"""
    to_pole(response)

Diagonalize the retained Lanczos Hamiltonian. Each eigenvalue `λ` gives
a pole at `sign * (λ - Eg)` with residue `prefactor * v * v'`, where `v`
is the eigenvector's first block multiplied by `R'`. An existing pole
response is returned unchanged.
"""
function to_pole(L::LanczosResponse{T}) where {T}
    if iszero(L.R)
        return PoleResponse{T}(zeros(T, size(L)), Float64[], Matrix{T}[], L.Eg, L.Γ)
    end
    F = eigen!(Hermitian(_build_T_K(L.α, L.β, T)))
    poles = L.sign .* (F.values .- L.Eg)
    V = L.R' * view(F.vectors, axes(L.R, 1), :)
    residues = [L.prefactor * (v * v') for v in eachcol(V)]
    return PoleResponse{T}(zeros(T, size(L)), poles, residues, L.Eg, L.Γ)
end

to_pole(P::PoleResponse) = P

"""
    to_pole(gf::GreensFunction)

Combine retained analytic channels into a single pole response. The raw
removal residues are transposed without conjugation. Individual pole
frequencies, including repeated ones, are preserved.
"""
function to_pole(gf::GreensFunction)
    add = isnothing(gf.addition) ? nothing : to_pole(gf.addition)
    isnothing(gf.removal) && return add
    raw = to_pole(gf.removal)
    rem = PoleResponse(permutedims(raw.a0), raw.poles, permutedims.(raw.residues), raw.Eg, raw.Γ)
    isnothing(add) && return rem
    (add.Eg, add.Γ) == (rem.Eg, rem.Γ) ||
        throw(ArgumentError("GF channels must share their energy reference and broadening"))
    return PoleResponse(add.a0 + rem.a0, vcat(add.poles, rem.poles),
                        vcat(add.residues, rem.residues), add.Eg, add.Γ)
end

"""
    to_grid(response, ω; Γ)

Sample a response at `ω + im*Γ/2` with frequencies along the last axis.
Lanczos and pole responses use their stored `Γ` by default.
"""
function to_grid(L::LanczosResponse{T}, ω::AbstractVector{<:Real}; Γ::Real=L.Γ) where {T}
    Tc = complex(float(T))
    grid = Vector{Float64}(ω)
    width = Float64(Γ)
    z_at = w -> L.Eg + L.sign * complex(w, width / 2)
    data = _cf_grid(L.α, L.β, L.R, grid, z_at, Tc; sign=L.sign, prefactor=L.prefactor)
    return GridResponse{Tc,3}(data, grid, L.Eg, width)
end

function to_grid(P::PoleResponse{T}, ω::AbstractVector{<:Real}; Γ::Real=P.Γ) where {T}
    Tc = complex(float(T))
    grid = Vector{Float64}(ω)
    width = Float64(Γ)
    data = Array{Tc,3}(undef, size(P)..., length(grid))
    for (i, w) in enumerate(grid)
        data[:, :, i] = _evaluate(P, complex(w, width / 2))
    end
    return GridResponse{Tc,3}(data, grid, P.Eg, width)
end

function to_grid(G::GridResponse, ω::AbstractVector{<:Real}; Γ::Real=G.Γ)
    ω == G.ω && Γ == G.Γ || throw(ArgumentError(
        "use the original analytic response to change the frequency grid or linewidth"))
    return G
end

"""
    to_grid(gf::GreensFunction, ω; Γ)

Sample the canonical Green function, transposing the removal orbital
indices before addition. The default linewidth is taken from the first
populated channel.
"""
function to_grid(gf::GreensFunction, ω::AbstractVector{<:Real}; Γ::Real=_gf_γ(gf))
    isnothing(gf.removal) && return to_grid(gf.addition, ω; Γ)
    raw = to_grid(gf.removal, ω; Γ)
    data = permutedims(raw.data, (2, 1, 3:ndims(raw.data)...))
    rem = GridResponse(data, raw.ω; Eg=raw.Eg, Γ=raw.Γ)
    return isnothing(gf.addition) ? rem : to_grid(gf.addition, ω; Γ) + rem
end

function _gf_γ(gf::GreensFunction)
    channel = something(gf.addition, gf.removal)
    hasproperty(channel, :Γ) || throw(ArgumentError("supply Γ for channels without a stored linewidth"))
    return channel.Γ
end
