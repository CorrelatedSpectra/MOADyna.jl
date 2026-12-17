"""
    dynamical_structure_factor(H, basis, O_q; ω_grid, Γ, temperature=nothing, kwargs...)

Return `S(q,ω) = -Im G(ω)/π` on the supplied grid for the one-sided
correlator of `O_q`. Supply `ψ₀` and `Eg` together for an existing ground
state, or `temperature` (alias `T`) with optional `N_states` and `degen_tol`
for a thermal trace.

For multiple operators, `-Im` acts elementwise. For circular or Hall
channels, contract the complex `correlator` before taking the imaginary
part or use [`kubo_response`](@ref) for the retarded susceptibility.
"""
function dynamical_structure_factor(H, basis::AbstractBasis, O_q;
                                    ω_grid=nothing, omega_grid=nothing, kwargs...)
    grid = _frequency_grid(ω_grid, omega_grid, "ω_grid"; auto=false)
    G, T = _response_grid(H, basis, O_q, grid; kwargs...)
    data = (-1 / π) .* imag.(G.data)
    return _one_sided_result(G, data, T, :dynamical_structure_factor, :S_q_omega)
end
