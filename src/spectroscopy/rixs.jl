"""
    rixs(H_final, H_intermediate, basis, T_in, T_out, ψ; kwargs...)

Compute the resonant inelastic X-ray scattering response. At each incident
energy the scattering operator is

    R = T_out' * ((ω_in + Eg + im*Γ_intermediate/2)*I - H_intermediate)⁻¹ * T_in.

The response is the matrix of final-state resolvents at energy loss
`ω_out` between the columns of `R * ψ`, with full width `Γ_final`.
Use [`polarise`](@ref) to obtain intensities.

`basis` is the final space and `intermediate_basis` defaults to it. Supply
`initial_basis` if the initial states live in a different space from the
intermediate states. Both symbolic operators and matrix actions use absorption
orientation. `T_in` maps initial to intermediate states and `T_out` maps final
to intermediate states. Optional `restrictions_intermediate` and
`restrictions_final` project the respective dynamics.

Scalar transitions give a map with axes `(ω_in, ω_out)`. A vector for either
transition retains the polarisation axes `(in, out, out, in, ω_in, ω_out)`.
A list of states with a common `Eg` adds a state axis before the two grids.
A single vector also requires `Eg`. An eigensystem supplies the ground
state or, with `temperature` (alias `T`), a thermal average as in [`xas`](@ref).

`ω_in_grid` and `ω_out_grid` accept real vectors or ranges and default to
`:auto`. Thermal spectra require both grids explicitly. Automatic grids
require positive widths. ASCII keywords use `omega` and `Gamma` in place
of `ω` and `Γ`. The two recurrences share `krylovdim`, `reorth`, `tol` and
`threaded`.
"""
function rixs(H_f, H_i, basis::AbstractBasis, T_in, T_out, ψ;
              initial_basis=nothing, intermediate_basis=basis,
              ω_in_grid=nothing, omega_in_grid=nothing, ω_out_grid=nothing, omega_out_grid=nothing,
              Γ_intermediate=nothing, Gamma_intermediate=nothing, Γ_final=nothing, Gamma_final=nothing,
              Eg=nothing, temperature=nothing, T=nothing, N_states=nothing, degen_tol=nothing,
              krylovdim=nothing, reorth=nothing, tol=nothing, restrictions_intermediate=nothing,
              restrictions_final=nothing, threaded=:auto)
    _validate_action_basis(H_f, basis)
    _validate_action_basis(H_i, intermediate_basis)
    options = _lanczos_options(krylovdim, reorth, tol, threaded)
    Γi = _linewidth(Γ_intermediate, Gamma_intermediate, DEFAULTS.Γ_intermediate, "Γ_intermediate")
    Γf = _linewidth(Γ_final, Gamma_final, DEFAULTS.Γ_final, "Γ_final")
    ωi = _frequency_grid(ω_in_grid, omega_in_grid, "ω_in_grid")
    ωf = _frequency_grid(ω_out_grid, omega_out_grid, "ω_out_grid")
    initial = _initial_states(ψ, Eg, temperature, T, N_states, degen_tol, ωi, ωf)
    Ai = _prepare_action(H_i; threaded)
    Af = _prepare_action(H_f; threaded)
    incoming = _transition_actions(T_in, intermediate_basis, Ai; source_basis=initial_basis,
                                    source_length=length(first(initial.states)), threaded)
    outgoing = _transition_actions(T_out, intermediate_basis, Ai; source_basis=basis, threaded)
    width = length(incoming) * length(outgoing)
    return _ensemble_spectrum(initial) do states, energy
        chunks = LanczosChunk{ComplexF64}[]
        grid_in, converged = _inner_lanczos_pass(Ai, intermediate_basis, incoming, states, ωi,
                                                  energy, Γi, restrictions_intermediate, options) do inner, i, grid
            if inner === nothing
                for j in eachindex(grid)
                    push!(chunks, _chunk(nothing, width, i, j))
                end
            else
                _decay_sources(inner, outgoing, grid, energy, Γi) do X, j
                    outer = _spectrum_lanczos(Af, X, basis, restrictions_final, options)
                    push!(chunks, _chunk(outer, width, i, j))
                end
            end
        end
        grid_out = ωf === :auto ? _pole_grid(chunks, energy, Γf) : ωf
        grids = (grid_in, grid_out)
        md = Dict{Symbol,Any}(
            :function => :rixs, :Γ_intermediate => Γi, :Γ_final => Γf, :Eg => energy,
            :krylovdim => options.krylovdim, :reorth => options.reorth, :tol => options.tol,
            :restrictions_intermediate => restrictions_intermediate,
            :restrictions_final => restrictions_final,
            :converged => converged && all(c -> c.converged, chunks),
            :n_T_in => length(incoming), :n_T_out => length(outgoing), :n_ψ => length(states),
            :T_in_is_vector_input => T_in isa AbstractVector,
            :T_out_is_vector_input => T_out isa AbstractVector, :ψ_is_list_input => initial.list,
            :auto_range => ωi === :auto || ωf === :auto, :basis_id => basis_id(basis),
            :intermediate_basis_id => basis_id(intermediate_basis))
        tensor = _rixs_pack(chunks, grids, md) do c
            _chunk_grid(c, grid_out, energy, Γf)
        end
        SpectraTensor{ComplexF64,Float64,ndims(tensor),typeof(grids)}(
            tensor, chunks, grids, energy, width, md)
    end
end

# Each raw column is indexed by (out, in) with out varying fastest.
function _rixs_pack(evaluate, chunks::Vector{LanczosChunk{S}}, grids, md) where {S}
    ni, no, nψ = md[:n_T_in], md[:n_T_out], md[:n_ψ]
    wi, wo = length.(grids)
    data = Array{S}(undef, ni, no, no, ni, nψ, wi, wo)
    for c in chunks
        raw = reshape(evaluate(c), no, ni, no, ni, wo)
        dest = view(data, :, :, :, :, c.ψ_index, c.ω_in_index, :)
        permutedims!(dest, raw, (2, 1, 3, 4, 5))
    end
    polarisation = md[:T_in_is_vector_input] || md[:T_out_is_vector_input] ? (ni, no, no, ni) : ()
    states = md[:ψ_is_list_input] ? (nψ,) : ()
    return reshape(data, polarisation..., states..., wi, wo)
end
