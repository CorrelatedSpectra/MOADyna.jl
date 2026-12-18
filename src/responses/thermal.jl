const _DEFAULT_DEGEN_TOL = 1e-8

function _check_ensemble(T, N_states, degen_tol)
    T isa Real && T >= 0 || throw(ArgumentError("T must be a nonnegative temperature"))
    degen_tol isa Real && isfinite(degen_tol) && degen_tol > 0 ||
        throw(ArgumentError("degen_tol must be finite and positive"))
    N_states === nothing || (N_states isa Integer && !(N_states isa Bool) && N_states >= 1) ||
        throw(ArgumentError("N_states must be a positive integer"))
end

function _thermal_states(H, basis, T::Real, N_states, degen_tol; threaded=:auto)
    n = length(basis)
    if N_states !== nothing
        requested = min(n, N_states + 1)
    elseif iszero(T)
        requested = min(n, 2)
    elseif n <= 1024
        requested = n
    else
        throw(ArgumentError("supply N_states for a thermal trace on more than 1024 basis states"))
    end
    E = _response_eigen(H, basis, requested, threaded)
    # At zero temperature only the complete ground manifold and one gap are needed.
    while iszero(T) && N_states === nothing && requested < n &&
          last(E.values) - first(E.values) < degen_tol
        requested = min(2requested, n)
        E = _response_eigen(H, basis, requested, threaded)
    end
    return _boltzmann_ensemble(E.values, E.vectors, T, N_states, degen_tol)
end

function _boltzmann_ensemble(energies_in::AbstractVector, vectors::AbstractMatrix,
                             T::Real, N_states, degen_tol)
    _check_ensemble(T, N_states, degen_tol)
    isempty(energies_in) && throw(ArgumentError("the ensemble must contain at least one state"))
    length(energies_in) == size(vectors, 2) ||
        throw(DimensionMismatch("supply one energy per ensemble state"))
    energies = Float64.(real.(energies_in))
    all(isfinite, energies) || throw(ArgumentError("ensemble energies must be finite"))
    perm = sortperm(energies)
    energies = energies[perm]
    E0 = first(energies)
    if N_states !== nothing && N_states < length(energies)
        excluded = energies[N_states+1]
        excluded - energies[N_states] >= degen_tol || throw(ArgumentError(
            "N_states=$N_states splits a degenerate manifold, include all its states"))
        if T > 0 && exp((E0 - excluded) / T) > 1e-3
            @warn "The first excluded Boltzmann weight exceeds 1e-3. Increase N_states."
        end
        resize!(energies, N_states)
    end
    weights = if iszero(T)
        Float64.(energies .- E0 .< degen_tol)
    else
        exp.((E0 .- energies) ./ T)
    end
    weights ./= sum(weights)
    keep = findall(!iszero, weights)
    states = [vectors[:, perm[j]] for j in keep]
    return states, energies[keep], weights[keep], E0
end

# Each pole already contains its own initial energy Eₘ. Only the label changes.
_reframe_eg(P::PoleResponse{T}, Eg) where {T} =
    PoleResponse{T}(P.a0, P.poles, P.residues, Float64(Eg), P.Γ)
_reframe_eg(gf::GreensFunction, Eg) = _map_channels(P -> _reframe_eg(P, Eg), gf)

function _thermal_response(H, action, transitions, channel, Γ, form, ω;
                           T, N_states, degen_tol, ensemble_states, ensemble_energies,
                           basis, threaded, kwargs...)
    states, energies, weights, E0 = if ensemble_states === nothing
        _thermal_states(H, basis, T, N_states, degen_tol; threaded)
    else
        isempty(ensemble_states) && throw(ArgumentError("ensemble_states cannot be empty"))
        all(ψ -> length(ψ) == length(basis), ensemble_states) ||
            throw(DimensionMismatch("ensemble states and basis disagree"))
        _boltzmann_ensemble(ensemble_energies, stack(ensemble_states), T, N_states, degen_tol)
    end
    weighted = AbstractResponse[]
    for m in eachindex(states)
        L = _state_lanczos(action, transitions, states[m], energies[m], Γ, channel;
                           basis, threaded, kwargs...)
        # Dark states contribute to the partition function but carry no spectral weight.
        isnothing(L) && continue
        P = _response_form(L, :pole, nothing)
        push!(weighted, weights[m] * _reframe_eg(P, E0))
    end
    isempty(weighted) && _dark_error(channel)
    folded = reduce(+, weighted)
    return form === :pole ? folded : _thermal_to_grid(folded, ω, Γ)
end

_thermal_to_grid(P::PoleResponse, ω, Γ) = to_grid(P, ω; Γ)
_thermal_to_grid(gf::GreensFunction, ω, Γ) = _map_channels(P -> to_grid(P, ω; Γ), gf)
