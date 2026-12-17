function _chunk_grid(c::LanczosChunk{T}, grid, Eg, Γ::Real) where {T}
    return Responses._cf_grid(c.α, c.β, c.R, grid, w -> complex(w + Eg, Γ/2), T;
                              raw_block_size=c.raw_block_size)
end

function _interp_clamped(ω, energies, widths)
    ω <= first(energies) && return first(widths)
    ω >= last(energies) && return last(widths)
    i = searchsortedlast(energies, ω)
    t = (ω - energies[i]) / (energies[i+1] - energies[i])
    return widths[i] + t * (widths[i+1] - widths[i])
end

function _chunk_grid(c::LanczosChunk{T}, grid, Eg, table::Tuple) where {T}
    P = Responses.to_pole(_chunk_response(c, Eg, 0))
    result = zeros(T, c.raw_block_size, c.raw_block_size, length(grid))
    for (pole, residue) in zip(P.poles, P.residues)
        half_width = _interp_clamped(pole, table...) / 2
        for (k, w) in enumerate(grid)
            factor = inv(complex(w - pole, half_width))
            @views result[:, :, k] .+= factor .* residue
        end
    end
    return result
end

"""
    re_broaden(result; Γ, σ_gauss=0)
    re_broaden(result; Γ_final, σ_gauss=0)

Re-evaluate the retained XAS or RIXS response at a new Lorentzian full
width. For RIXS this changes the energy-loss axis only. Changing the
intermediate lifetime requires a new calculation. An optional Gaussian
standard deviation `σ_gauss` applies a convolution on a uniform grid.
ASCII aliases are `Gamma`, `Gamma_final` and `sigma_gauss`.
"""
function re_broaden(result::SpectraTensor; Γ=nothing, Gamma=nothing,
                    Γ_final=nothing, Gamma_final=nothing, Γ_intermediate=nothing,
                    Gamma_intermediate=nothing, σ_gauss=nothing, sigma_gauss=nothing)
    method = result.metadata[:function]
    method === :fluorescence_yield && throw(ArgumentError(
        "fluorescence yield is integrated over final energies, rerun with a new Γ_intermediate"))
    Γ_intermediate === nothing && Gamma_intermediate === nothing ||
        throw(ArgumentError("rerun the intermediate calculation to change Γ_intermediate"))
    width = _resolve_pair(Γ, Gamma; default=nothing, name="Γ")
    final = _resolve_pair(Γ_final, Gamma_final; default=nothing, name="Γ_final")
    method === :rixs || final === nothing || throw(ArgumentError("Γ_final applies only to RIXS"))
    γ = _linewidth(width, final, nothing, "Γ")
    σ = _linewidth(σ_gauss, sigma_gauss, 0.0, "σ_gauss")
    return _rebroaden_dispatch(result, γ, σ)
end

"""
    re_broaden_table(result; lorentz_table, gauss=0)

Assign each excitation pole its own Lorentzian full width by linearly
interpolating `[energy => width, …]` in excitation energy. Outside the
table, use the nearest endpoint. For RIXS the table describes energy loss.
Apply optional Gaussian smoothing on a uniform grid with standard deviation
`gauss` (aliases `σ_gauss` and `sigma_gauss`).
"""
function re_broaden_table(result::SpectraTensor; gauss=nothing, σ_gauss=nothing,
                          sigma_gauss=nothing, lorentz_table=nothing, Lorentz_table=nothing)
    table = _resolve_pair(lorentz_table, Lorentz_table; default=nothing, name="lorentz_table")
    table !== nothing && !isempty(table) || throw(ArgumentError("supply a nonempty lorentz_table"))
    σ_alias = _resolve_pair(σ_gauss, sigma_gauss; default=nothing, name="σ_gauss")
    σ = _linewidth(gauss, σ_alias, 0.0, "gauss")
    points = sort(collect(table); by=first)
    energies = Float64[first(p) for p in points]
    widths = Float64[last(p) for p in points]
    all(isfinite, energies) && allunique(energies) ||
        throw(ArgumentError("table energies must be finite and distinct"))
    all(w -> isfinite(w) && w >= 0, widths) ||
        throw(ArgumentError("table widths must be finite and nonnegative"))
    return _rebroaden_dispatch(result, (energies, widths), σ)
end

function _rebroaden_dispatch(result, width, σ)
    md = copy(result.metadata)
    method = md[:function]
    method in (:xas, :rixs) || throw(ArgumentError("only XAS and RIXS have an output linewidth"))
    result.chunks === nothing && throw(ArgumentError("re-broadening requires retained Lanczos chunks"))
    rixs = method === :rixs
    grid = rixs ? last(result.ω_grid) : result.ω_grid
    evaluate(c) = _chunk_grid(c, grid, result.Eg, width)
    pack = rixs ? _rixs_pack : _xas_pack
    tensor = pack(evaluate, result.chunks, result.ω_grid, md)
    if σ > 0
        tensor = _convolve_gaussian(tensor, grid, σ)
        md[:σ_gauss] = σ
    else
        delete!(md, :σ_gauss)
    end
    key = rixs ? :Γ_final : :Γ
    table = rixs ? :Γ_final_table : :Γ_table
    old = get(md, key, nothing)
    md[:rebroadened_from] = rixs ? (Γ_final=old,) : (Γ=old,)
    delete!(md, :lorentz_table)
    if width isa Real
        md[key] = width
        delete!(md, table)
    else
        md[table] = collect(zip(width...))
        delete!(md, key)
    end
    return _derived_spectrum(result, tensor, md; chunks=result.chunks)
end

function _convolve_gaussian(tensor, grid::AbstractVector{<:Real}, σ::Real)
    n = length(grid)
    (n <= 1 || iszero(σ)) && return copy(tensor)
    step = (last(grid) - first(grid)) / (n - 1)
    !iszero(step) && all(i -> isapprox(grid[i] - grid[i-1], step), 2:n) ||
        throw(ArgumentError("Gaussian convolution requires a uniformly spaced frequency grid"))
    radius = ceil(Int, 5σ / abs(step))
    kernel = [exp(-0.5 * (k * step / σ)^2) for k in -radius:radius]
    kernel ./= sum(kernel)
    x = reshape(tensor, :, n)
    y = zeros(eltype(x), size(x))
    for i in 1:n, j in max(1, i-radius):min(n, i+radius)
        w = kernel[j-i+radius+1]
        @inbounds @simd for row in axes(x, 1)
            y[row, i] += w * x[row, j]
        end
    end
    return reshape(y, size(tensor))
end
