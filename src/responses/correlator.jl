"""
    correlator(H, basis, ops; Γ, channel=:neutral, form=:lanczos, kwargs...)
    correlator(H, basis, As, Bs; kwargs...)

Build the matrix response of the source columns `ops[j] * ψ`. With
`X` the source block and `s` the channel sign, the analytic response is
`s * X' * ((Eg + s*z)*I - H)⁻¹ * X`. The four-argument form requires
`As === Bs`. Include every particle sector reached by the operators in
`basis`, since a missing sector projects the corresponding transitions to zero.

By default, solve for the ground state and its energy once. To use an
existing state, supply `state=ψ, Eg=E`. For precomputed columns, use
`OperatorSum[]` as the third argument and pass `state=nothing`,
`source_block=X` and `Eg=E` for a single channel.

- `channel=:neutral` and `:addition` use `s=1`, and `:removal` uses `s=-1`.
  Use `addition_indices` or `removal_indices` to select a subset of `ops`.
- `channel=:both` returns a [`GreensFunction`](@ref). Supply disjoint index
  lists in matching orbital order. An omitted channel remains absent.
  An explicitly requested dark channel carries zero weight if the other
  channel is active.
- `form` selects `:lanczos`, `:pole` or `:grid`. A grid requires `ω`.
  `Γ` is the Lorentzian full width at half maximum.
- `T` selects a thermal trace in energy units, with `form=:pole` or `:grid`.
  At `T=0`, average the ground manifold with equal weights. `N_states`
  limits the ensemble without splitting levels within `degen_tol` (default
  `1e-8`). Charged thermal channels require `ensemble_states` and
  `ensemble_energies` from the initial sector, embedded in `basis`.
- `threaded=:auto` selects parallel products by workload. Use `true` or
  `false` to override it. Additional keywords such as `krylovdim`, `reorth`,
  `tol` and `restrictions` are passed to `block_lanczos`.
"""
correlator(H::AbstractMatrix, basis::AbstractBasis, ops::Vector{<:OperatorSum}; kwargs...) =
    correlator(H, basis, ops, ops; kwargs...)

function correlator(H::AbstractMatrix, basis::AbstractBasis,
                    As::Vector{<:OperatorSum}, Bs::Vector{<:OperatorSum};
                    ω=nothing, Γ::Real, Eg=nothing, state=:ground_state, source_block=nothing,
                    channel::Symbol=:neutral, addition_indices=nothing, removal_indices=nothing,
                    form::Symbol=:lanczos, T=nothing, N_states=nothing, degen_tol=nothing,
                    ensemble_states=nothing, ensemble_energies=nothing, threaded=:auto, kwargs...)
    _validate_threading(threaded)
    _validate_action_basis(H, basis)
    As === Bs || throw(ArgumentError("correlator requires the same operator vector on both sides"))
    channel in (:neutral, :addition, :removal, :both) ||
        throw(ArgumentError("channel must be :neutral, :addition, :removal or :both"))
    form in (:lanczos, :pole, :grid) ||
        throw(ArgumentError("form must be :lanczos, :pole or :grid"))
    form === :grid && ω === nothing && throw(ArgumentError("form=:grid requires ω"))
    if T === nothing
        N_states === nothing && ensemble_states === nothing && ensemble_energies === nothing ||
            throw(ArgumentError("N_states and ensemble inputs require T"))
        # Conductivity and structure factor forward the default tolerance even at T=nothing.
        degen_tol === nothing || (form === :grid && channel === :neutral && degen_tol == _DEFAULT_DEGEN_TOL) ||
            throw(ArgumentError("degen_tol requires T"))
    else
        state === :ground_state && source_block === nothing && Eg === nothing ||
            throw(ArgumentError("a thermal trace uses ensemble states and their own energies"))
        form !== :lanczos || throw(ArgumentError("a thermal trace requires form=:pole or :grid"))
        degen_tol = something(degen_tol, _DEFAULT_DEGEN_TOL)
        _check_ensemble(T, N_states, degen_tol)
        if ensemble_states === nothing && ensemble_energies === nothing
            channel === :neutral || throw(ArgumentError(
                "only :neutral can infer a thermal ensemble, supply the initial sector for charged channels"))
        elseif ensemble_states === nothing || ensemble_energies === nothing
            throw(ArgumentError("supply ensemble_states and ensemble_energies together"))
        end
    end

    options = (; basis, threaded, kwargs...)
    if source_block !== nothing
        channel === :both && throw(ArgumentError("source_block is single-channel only"))
        state === nothing && Eg isa Real ||
            throw(ArgumentError("source_block requires state=nothing and explicit Eg"))
        source_block isa AbstractMatrix || throw(ArgumentError("source_block must be a matrix"))
        size(source_block, 1) == length(basis) || throw(DimensionMismatch("source and basis disagree"))
        W = float(promote_type(eltype(H), eltype(source_block)))
        X = convert(Matrix{W}, source_block)
        iszero(X) && _dark_error(channel)
        L = _channel_lanczos(H, X, Eg, Γ, channel === :removal ? -1 : 1; options...)
        return _response_form(L, form, ω)
    end

    isempty(Bs) && throw(ArgumentError("provide at least one source operator"))
    indices = _channel_indices(Bs, channel, addition_indices, removal_indices)
    if T === nothing
        if state === :ground_state
            Eg === nothing || throw(ArgumentError("Eg is computed with the ground state"))
            E = _response_eigen(H, basis, 1, threaded)
            state, Eg = view(E.vectors, :, 1), first(E.values)
        else
            state isa AbstractVector && Eg isa Real ||
                throw(ArgumentError("supply a state vector and its energy Eg"))
            length(state) == length(basis) || throw(DimensionMismatch("state and basis disagree"))
        end
    end

    action = _prepare_action(H; threaded)
    transitions = map(indices) do ids
        [_transition_action(Bs[i], basis, action; threaded) for i in ids]
    end
    if T !== nothing
        return _thermal_response(H, action, transitions, channel, Γ, form, ω;
                                 T, N_states, degen_tol, ensemble_states, ensemble_energies, options...)
    end
    L = _state_lanczos(action, transitions, state, Eg, Γ, channel; options...)
    isnothing(L) && _dark_error(channel)
    return _response_form(L, form, ω)
end

_response_eigen(H, basis, n, threaded) = eigen(H, basis; n, threaded)
function _response_eigen(H::StridedMatrix, basis, n, threaded)
    ishermitian(H) || throw(ArgumentError("correlator requires a Hermitian Hamiltonian"))
    return eigen(Hermitian(H), 1:n)
end

function _channel_indices(ops, channel, addition, removal)
    channel === :neutral && return (eachindex(ops), Int[])
    function checked(ids, name)
        if ids === nothing
            return channel === :both ? Int[] : eachindex(ops)
        end
        ids isa AbstractVector{<:Integer} || throw(ArgumentError("$name indices must be integers"))
        isempty(ids) && channel !== :both && throw(ArgumentError("$name indices cannot be empty"))
        all(i -> i in eachindex(ops), ids) || throw(ArgumentError("out-of-bounds $name index"))
        allunique(ids) || throw(ArgumentError("duplicate $name indices"))
        return ids
    end
    add = channel === :removal ? Int[] : checked(addition, :addition)
    rem = channel === :addition ? Int[] : checked(removal, :removal)
    isempty(add) && isempty(rem) && throw(ArgumentError(
        "channel=:both requires explicit addition_indices or removal_indices"))
    if !isempty(add) && !isempty(rem)
        isdisjoint(add, rem) || throw(ArgumentError("addition and removal indices overlap"))
        length(add) == length(rem) || throw(ArgumentError("addition and removal indices have unequal length"))
    end
    return add, rem
end

function _transition_block(action, transitions, state)
    isempty(transitions) && return nothing
    T = float(mapreduce(eltype, promote_type, transitions;
                        init=promote_type(eltype(action), eltype(state))))
    X = Matrix{T}(undef, length(state), length(transitions))
    for (j, transition) in enumerate(transitions)
        mul!(view(X, :, j), transition, state)
    end
    return X
end

function _state_lanczos(action, transitions, state, Eg, Γ, channel; kwargs...)
    add, rem = map(ops -> _transition_block(action, ops, state), transitions)
    (isnothing(add) || iszero(add)) && (isnothing(rem) || iszero(rem)) && return nothing
    A = _channel_lanczos(action, add, Eg, Γ, 1; kwargs...)
    B = _channel_lanczos(action, rem, Eg, Γ, -1; kwargs...)
    return channel === :both ? GreensFunction(A, B) : something(A, B)
end

function _channel_lanczos(action, X, Eg, Γ, sign; kwargs...)
    isnothing(X) && return nothing
    T = eltype(X)
    if iszero(X)
        return LanczosResponse{T}([zeros(T, 1, 1)], Matrix{T}[], zeros(T, 1, size(X, 2)),
                                  Float64(Eg), Float64(Γ), sign, one(T), true)
    end
    L = block_lanczos(action, X; kwargs...)
    # A capped recurrence also returns the coupling to the next block.
    length(L.β) == length(L.α) && pop!(L.β)
    return LanczosResponse{T}(L.α, L.β, L.R, Float64(Eg), Float64(Γ), sign, one(T), L.converged)
end

_dark_error(channel) = throw(ArgumentError(
    "correlator(:$channel): starting block has rank zero, check the source operators and basis sectors"))

function _response_form(L, form, ω)
    form === :lanczos && return L
    form === :pole && return to_pole(L)
    return to_grid(L, ω)
end
_response_form(gf::GreensFunction, form, ω) = _map_channels(R -> _response_form(R, form, ω), gf)
