# Only an explicit state list contributes a state axis. Thermal states
# instead carry separate energy references and are summed after propagation.
function _initial_states(input, Eg, temperature, T, N_states, degen_tol, grids...)
    temp = _resolve_pair(temperature, T; default=nothing, name="temperature")
    if temp !== nothing
        temp isa Real || throw(ArgumentError("temperature must be real"))
        input isa LinearAlgebra.Eigen && Eg === nothing ||
            throw(ArgumentError("temperature requires an eigensystem without an explicit Eg"))
        any(g -> g === :auto, grids) && throw(ArgumentError("thermal spectra require explicit frequency grids"))
        tol = something(degen_tol, Responses._DEFAULT_DEGEN_TOL)
        states, energies, weights, E0 = Responses._boltzmann_ensemble(
            input.values, input.vectors, temp, N_states, tol)
        ensemble = (; temperature=temp, energies, weights)
        return (; states, Eg=E0, list=false, ensemble)
    end
    N_states === nothing && degen_tol === nothing ||
        throw(ArgumentError("N_states and degen_tol require temperature"))
    if input isa LinearAlgebra.Eigen
        Eg === nothing || throw(ArgumentError("the eigensystem supplies Eg"))
        k = argmin(real.(input.values))
        Eg, input = real(input.values[k]), view(input.vectors, :, k)
    end
    Eg isa Real && isfinite(Eg) || throw(ArgumentError("supply one finite energy Eg for the initial states"))
    list = input isa AbstractVector{<:AbstractVector{<:Number}}
    list || input isa AbstractVector{<:Number} ||
        throw(ArgumentError("supply a state vector, a list of vectors or an eigensystem"))
    states = list ? input : [input]
    isempty(states) && throw(ArgumentError("supply at least one initial state"))
    all(ψ -> length(ψ) == length(first(states)), states) ||
        throw(DimensionMismatch("initial states must have the same dimension"))
    return (; states, Eg=Float64(Eg), list, ensemble=nothing)
end

function _ensemble_spectrum(calculate, initial)
    ensemble = initial.ensemble
    ensemble === nothing && return calculate(initial.states, initial.Eg)
    states = initial.states
    first_result = calculate([first(states)], first(ensemble.energies))
    result = _relabel_thermal(first_result, initial.Eg, ensemble)
    result.tensor .*= first(ensemble.weights)
    for i in 2:length(states)
        spectrum = calculate([states[i]], ensemble.energies[i])
        result.tensor .+= ensemble.weights[i] .* spectrum.tensor
        result.metadata[:converged] &= spectrum.metadata[:converged]
    end
    return result
end

function _relabel_thermal(s::SpectraTensor, E0, ensemble)
    md = copy(s.metadata)
    delete!(md, :n_iter_per_ψ)
    md[:thermal] = true
    md[:temperature] = ensemble.temperature
    md[:ensemble_energies] = ensemble.energies
    md[:ensemble_weights] = ensemble.weights
    md[:N_kept] = length(ensemble.weights)
    md[:Eg] = E0
    return _derived_spectrum(s, s.tensor, md; Eg=E0)
end
