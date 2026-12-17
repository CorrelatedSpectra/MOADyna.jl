"""
    fluorescence_yield(H_intermediate, basis, T_excite, T_decay, ψ; kwargs...)

Compute the emission yield integrated over final-state energy,

    FY(ω_in) = π * Σₖₗ ‖T_decay[k]' * G_intermediate(ω_in) * T_excite[l] * ψ‖².

`basis` is the intermediate space. Both transitions use absorption
orientation. Supply `initial_basis` for excitation from a separate initial
space and `final_basis` for decay to a separate final space. Transitions
can be symbolic operators or rectangular matrix actions. Vector inputs sum
the yields over all pairs of excitation and decay channels.

Supply `Eg` for a vector or a list of states with a common energy. The
output axes are `(ω_in,)` for one state and `(ψ, ω_in)` for a list. For an
eigensystem the lowest state is used by default. Supply `temperature`
(alias `T`) with an explicit `ω_in_grid` for a thermal average as in
[`xas`](@ref). The default `:auto` grid needs a positive intermediate
linewidth. `Γ_intermediate`, `restrictions_intermediate` and the Lanczos
keywords follow [`rixs`](@ref).
"""
function fluorescence_yield(H_i, basis::AbstractBasis, T_excite, T_decay, ψ;
                            initial_basis=nothing, final_basis=nothing,
                            ω_in_grid=nothing, omega_in_grid=nothing,
                            Γ_intermediate=nothing, Gamma_intermediate=nothing,
                            Eg=nothing, temperature=nothing, T=nothing,
                            N_states=nothing, degen_tol=nothing, krylovdim=nothing,
                            reorth=nothing, tol=nothing, restrictions_intermediate=nothing,
                            threaded=:auto)
    _validate_action_basis(H_i, basis)
    options = _lanczos_options(krylovdim, reorth, tol, threaded)
    Γ = _linewidth(Γ_intermediate, Gamma_intermediate, DEFAULTS.Γ_intermediate, "Γ_intermediate")
    ω = _frequency_grid(ω_in_grid, omega_in_grid, "ω_in_grid")
    initial = _initial_states(ψ, Eg, temperature, T, N_states, degen_tol, ω)
    action = _prepare_action(H_i; threaded)
    incoming = _transition_actions(T_excite, basis, action; source_basis=initial_basis,
                                    source_length=length(first(initial.states)), threaded)
    decay = _transition_actions(T_decay, basis, action; source_basis=final_basis, threaded)
    return _ensemble_spectrum(initial) do states, energy
        chunks = LanczosChunk{ComplexF64}[]
        yields = Vector{Float64}[]
        frequencies, converged = _inner_lanczos_pass(action, basis, incoming, states, ω,
                                                      energy, Γ, restrictions_intermediate, options) do inner, i, grid
            push!(chunks, _chunk(inner, length(incoming), i))
            values = zeros(length(grid))
            if inner !== nothing
                _decay_sources(inner, decay, grid, energy, Γ) do X, j
                    values[j] = π * sum(abs2, X)
                end
            end
            push!(yields, values)
        end
        tensor = initial.list ? stack(yields; dims=1) : only(yields)
        md = Dict{Symbol,Any}(
            :function => :fluorescence_yield, :Γ_intermediate => Γ, :Eg => energy,
            :krylovdim => options.krylovdim, :reorth => options.reorth, :tol => options.tol,
            :restrictions_intermediate => restrictions_intermediate, :converged => converged,
            :n_T_excite => length(incoming), :n_T_decay => length(decay),
            :n_ψ => length(states), :ψ_is_list_input => initial.list,
            :auto_range => ω === :auto, :basis_id => basis_id(basis))
        SpectraTensor{Float64,Float64,ndims(tensor),typeof(frequencies)}(
            tensor, chunks, frequencies, energy, length(incoming), md)
    end
end
