function Base.:+(a::SpectraTensor, b::SpectraTensor)
    _check_alg_compat(a, b, "+")
    new_tensor = a.tensor .+ b.tensor
    return _alg_result(new_tensor, a, b)
end

function Base.:-(a::SpectraTensor, b::SpectraTensor)
    _check_alg_compat(a, b, "-")
    new_tensor = a.tensor .- b.tensor
    return _alg_result(new_tensor, a, b)
end

Base.:*(α::Number, a::SpectraTensor) = _scalar_mul(α, a)
Base.:*(a::SpectraTensor, α::Number) = _scalar_mul(α, a)
Base.:/(a::SpectraTensor, α::Number) = _scalar_mul(inv(α), a)

function _scalar_mul(α::Number, a::SpectraTensor)
    new_tensor = α .* a.tensor
    return _alg_result(new_tensor, a)
end

function _check_alg_compat(a::SpectraTensor, b::SpectraTensor, op::String)
    a.ω_grid == b.ω_grid ||
        throw(ArgumentError("SpectraTensor $op: ω_grid mismatch"))
    size(a.tensor) == size(b.tensor) ||
        throw(DimensionMismatch("SpectraTensor $op: tensor shape mismatch ($(size(a.tensor)) vs $(size(b.tensor)))"))
    Symbol(get(a.metadata, :function, :unknown)) == Symbol(get(b.metadata, :function, :unknown)) ||
        throw(ArgumentError("SpectraTensor $op: incompatible spectroscopy methods"))
    for key in (:T_is_vector_input, :T_in_is_vector_input,
                :T_out_is_vector_input, :ψ_is_list_input, :n_T, :n_T_in, :n_T_out,
                :n_ψ, :n_ops, :n_A, :n_B, :observable)
        isequal(get(a.metadata, key, nothing), get(b.metadata, key, nothing)) ||
            throw(ArgumentError("SpectraTensor $op: incompatible spectroscopy method or tensor layout ($key)"))
    end
end

function _alg_result(tensor, prototype::SpectraTensor, other::Union{Nothing,SpectraTensor}=nothing)
    new_meta = copy(prototype.metadata)
    if other !== nothing
        filter!(pair -> haskey(other.metadata, first(pair)) &&
                       isequal(last(pair), other.metadata[first(pair)]), new_meta)
    end
    # Polarization needs the observable and axis metadata after averaging.
    new_meta[:function] = Symbol(get(prototype.metadata, :function, :unknown))
    new_meta[:algebraic_combination] = true
    new_meta[:Eg] = prototype.Eg
    delete!(new_meta, :converged)
    delete!(new_meta, :n_iter_per_ψ)
    return _derived_spectrum(prototype, tensor, new_meta)
end

"""
    average(results)

Equal-weight mean of spectra sharing a grid, observable and tensor layout.
See [`weighted_sum`](@ref) for arbitrary weights.
"""
function average(results::AbstractVector{<:SpectraTensor})
    isempty(results) && throw(ArgumentError("average requires at least one spectrum"))
    return weighted_sum(results, fill(inv(length(results)), length(results)))
end

"""
    weighted_sum(results, weights)

Compute `Σᵢ weights[i] * results[i]` on a common grid. The result keeps
the polarisation axes, shared metadata and the first energy reference.
Re-broaden the individual spectra before combining them.
"""
function weighted_sum(results::AbstractVector{<:SpectraTensor},
                      weights::AbstractVector{<:Number})
    length(results) == length(weights) ||
        throw(DimensionMismatch("supply one weight per spectrum"))
    isempty(results) && throw(ArgumentError("weighted_sum requires at least one spectrum"))
    out = weights[1] * results[1]
    for i in 2:length(results)
        out = out + weights[i] * results[i]
    end
    return out
end

_output_grid(result) = result.ω_grid isa Tuple ? last(result.ω_grid) : result.ω_grid

"""
    restrict_to_window(result, (ω_min, ω_max))

Keep samples in the given energy interval on the last frequency axis
(energy loss for RIXS). The cropped spectrum contains no Lanczos chunks.
"""
function restrict_to_window(result::SpectraTensor, window::Tuple{<:Real,<:Real})
    ω = _output_grid(result)
    indices = findall(w -> first(window) <= w <= last(window), ω)
    isempty(indices) && throw(ArgumentError("window contains no frequency samples"))
    keep = ω isa AbstractRange ? (first(indices):last(indices)) : indices
    cropped = ω[keep]
    grid = result.ω_grid isa Tuple ? (first(result.ω_grid), cropped) : cropped
    tensor = copy(selectdim(result.tensor, ndims(result.tensor), keep))
    md = copy(result.metadata)
    md[:restrict_window] = window
    return _derived_spectrum(result, tensor, md; grid)
end

# Trace polarisation pairs before summing over states and incident frequencies.
function _plot_intensity(result, n)
    x, md = result.tensor, result.metadata
    weight(v::Complex) = -imag(v)
    weight(v::Real) = v
    intensity = zeros(n)
    if md[:function] === :rixs && _has_polarisation(md)
        ni, no = md[:n_T_in], md[:n_T_out]
        data = reshape(x, ni, no, no, ni, :, n)
        for k in 1:n, p in axes(data, 5), j in 1:no, i in 1:ni
            intensity[k] += weight(data[i,j,j,i,p,k])
        end
    elseif ndims(x) >= 3 && md[:function] !== :rixs
        data = reshape(x, size(x,1), size(x,2), :, n)
        for k in 1:n, p in axes(data, 3), i in 1:min(size(x,1), size(x,2))
            intensity[k] += weight(data[i,i,p,k])
        end
    else
        data = reshape(x, :, n)
        for k in 1:n, i in axes(data, 1)
            intensity[k] += weight(data[i,k])
        end
    end
    return intensity
end

"""
    plot_range(result; rule=:peak, threshold=0.01, q=0.05)

Suggest an energy interval on the last frequency axis. Sum over states
and incident energies and trace polarisation pairs. The peak rule keeps
samples above `threshold` times the maximum. The integrated rule uses
the `q` and `1-q` quantiles of nonnegative sampled intensity.
"""
function plot_range(result::SpectraTensor; threshold::Real=0.01, rule::Symbol=:peak, q::Real=0.05)
    ω = _output_grid(result)
    spec = _plot_intensity(result, length(ω))
    if rule === :peak
        above = >(threshold * maximum(spec))
        lo, hi = findfirst(above, spec), findlast(above, spec)
        lo === nothing && return extrema(ω)
    elseif rule === :integrated
        0 <= q <= 0.5 || throw(ArgumentError("q must lie in [0, 0.5]"))
        cum = cumsum(max.(spec, 0))
        total = last(cum)
        total > 0 || return extrema(ω)
        lo = findfirst(>=(q * total), cum)
        hi = findfirst(>=((1 - q) * total), cum)
    else
        throw(ArgumentError("plot_range rule must be :peak or :integrated"))
    end
    return minmax(Float64(ω[lo]), Float64(ω[hi]))
end
