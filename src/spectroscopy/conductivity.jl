_to_op_list(op::OperatorSum) = [op]
_to_op_list(ops::Vector{<:OperatorSum}) = ops

function _response_grid(H, basis, op, grid; Γ=nothing, Gamma=nothing, T=nothing,
                        temperature=nothing, N_states=nothing, degen_tol=nothing,
                        ψ₀=nothing, Eg=nothing, threaded=:auto, kwargs...)
    T = _resolve_pair(temperature, T; default=nothing, name="temperature")
    Γ = _linewidth(Γ, Gamma, DEFAULTS.Γ_response, "Γ")
    state = ψ₀ === nothing ? :ground_state : ψ₀
    G = Responses.correlator(H, basis, _to_op_list(op); form=:grid, ω=grid, Γ,
                             state, Eg, T, N_states, degen_tol, threaded, kwargs...)
    return G, T
end

function _one_sided_result(G, data, T, name, observable; kwargs...)
    n = size(data, 1)
    tensor = n == 1 ? vec(data) : data
    md = Dict{Symbol,Any}(:function => name, :observable => observable, :Γ => G.Γ,
                          :T => T, :n_ops => n, kwargs...)
    return SpectraTensor{Float64,Float64,ndims(tensor),typeof(G.ω)}(
        tensor, nothing, G.ω, G.Eg, n, md)
end

"""
    optical_conductivity(H, basis, j; ω_grid, Γ, volume=1, temperature=nothing, kwargs...)

Return the regular real optical conductivity for positive frequencies.
For a current correlator `Λ`, the result is `-Im Λ(ω) / (ω * volume)` at
zero temperature. At finite `temperature` (alias `T`, in energy units)
it includes the factor `1 - exp(-ω/T)`. The Drude weight is excluded.

Supply `ψ₀` and `Eg` together to use an existing ground state. Thermal
calculations accept `N_states` and `degen_tol`. A vector of currents gives
elementwise `-Im` for each matrix entry. For circular or Hall channels,
contract the complex `correlator` before taking its imaginary part or use
[`kubo_response`](@ref) for the retarded susceptibility.
"""
function optical_conductivity(H, basis::AbstractBasis, j;
                              ω_grid=nothing, omega_grid=nothing, volume::Real=1.0, kwargs...)
    isfinite(volume) && volume > 0 || throw(ArgumentError("volume must be finite and positive"))
    grid = _frequency_grid(ω_grid, omega_grid, "ω_grid"; auto=false)
    positive = filter(>(0), grid)
    isempty(positive) && throw(ArgumentError("ω_grid must include positive frequencies"))
    G, T = _response_grid(H, basis, j, positive; kwargs...)
    data = Array{Float64}(undef, size(G.data))
    for (k, ω) in enumerate(G.ω)
        factor = T === nothing || iszero(T) ? 1.0 : -expm1(-ω / T)
        @views data[:, :, k] .= (-factor / (ω * volume)) .* imag.(G.data[:, :, k])
    end
    return _one_sided_result(G, data, T, :optical_conductivity, :sigma_regular;
                             volume=Float64(volume), dropped_nonpositive_ω=length(grid)-length(positive))
end
