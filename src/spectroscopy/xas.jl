"""
    xas(H, basis, transition, ψ; Γ, ω_grid=:auto, initial_basis=nothing, kwargs...)
    xas(H, basis, source; Eg, kwargs...)

Compute the absorption tensor `X' * ((ω + Eg + im*Γ/2)*I - H)⁻¹ * X`,
where each column of `X` is a transition applied to the initial state.
Pass a single operator for a vector of complex samples, or a vector of
operators to retain both polarisation axes `(a, b, ω)`. Use [`polarise`](@ref)
to contract these axes before taking the negative imaginary part.

`basis` is the propagation space for the sparse or matrix-free Hamiltonian
`H`. Supply `initial_basis` when symbolic transitions act on a different
initial space. Rectangular matrix actions and pre-applied sources are also
accepted. `restrictions` projects the source and each Hamiltonian product.

Supply `Eg` with a state vector or a list of vectors sharing one energy.
A list inserts a state axis before frequency. An eigensystem supplies
its own energy and defaults to its lowest state. For a thermal average,
pass the eigensystem, `temperature` (alias `T`) and an explicit grid.
`N_states` limits the ensemble without splitting a degenerate multiplet
within `degen_tol` (default `1e-8`). A state with zero transition amplitude
retains its thermal weight.

`Γ` (alias `Gamma`) is the Lorentzian full width at half maximum.
`ω_grid` (alias `omega_grid`) accepts a real vector or range. An automatic
grid needs a positive width. `krylovdim`, `reorth` and `tol` default to
the corresponding fields of `MOADyna.Spectroscopy.DEFAULTS`.
"""
function xas(H, basis::AbstractBasis, transition, ψ;
             initial_basis=nothing, ω_grid=nothing, omega_grid=nothing,
             Γ=nothing, Gamma=nothing, Eg=nothing, temperature=nothing, T=nothing,
             N_states=nothing, degen_tol=nothing, krylovdim=nothing,
             reorth=nothing, tol=nothing, restrictions=nothing, threaded=:auto)
    _validate_action_basis(H, basis)
    options = _lanczos_options(krylovdim, reorth, tol, threaded)
    grid = _frequency_grid(ω_grid, omega_grid, "ω_grid")
    width = _linewidth(Γ, Gamma, DEFAULTS.Γ_xas, "Γ")
    initial = _initial_states(ψ, Eg, temperature, T, N_states, degen_tol, grid)
    action = _prepare_action(H; threaded)
    source_length = length(first(initial.states))
    ops = if transition === nothing
        source_length == length(basis) || throw(DimensionMismatch("source and basis disagree"))
        nothing
    else
        _transition_actions(transition, basis, action; source_basis=initial_basis, source_length, threaded)
    end
    n = ops === nothing ? 1 : length(ops)
    vector = transition isa AbstractVector
    return _ensemble_spectrum(initial) do states, energy
        chunks = LanczosChunk{ComplexF64}[]
        for (i, state) in enumerate(states)
            X = ops === nothing ? reshape(ComplexF64.(state), :, 1) : _excitation_block(ops, state)
            L = _spectrum_lanczos(action, X, basis, restrictions, options)
            if L === nothing && initial.ensemble === nothing && !initial.list
                throw(ArgumentError("xas: starting block has rank zero, check the transition and basis"))
            end
            push!(chunks, _chunk(L, n, i))
        end
        frequencies = grid === :auto ? _pole_grid(chunks, energy, width) : grid
        md = Dict{Symbol,Any}(
            :function => :xas, :Γ => width, :Eg => energy, :krylovdim => options.krylovdim,
            :reorth => options.reorth, :tol => options.tol, :restrictions => restrictions,
            :converged => all(c -> c.converged, chunks), :n_iter_per_ψ => [c.n_iter for c in chunks],
            :n_T => n, :n_ψ => length(states), :T_is_vector_input => vector,
            :ψ_is_list_input => initial.list, :auto_range => grid === :auto, :basis_id => basis_id(basis))
        grid === :auto && (md[:auto_range_bandwidth] = (first(frequencies), last(frequencies)))
        tensor = _xas_pack(chunks, frequencies, md) do c
            _chunk_grid(c, frequencies, energy, width)
        end
        SpectraTensor{ComplexF64,Float64,ndims(tensor),typeof(frequencies)}(
            tensor, chunks, frequencies, energy, n, md)
    end
end

function xas(H, basis::AbstractBasis, source::AbstractVector{<:Number}; kwargs...)
    return xas(H, basis, nothing, source; kwargs...)
end

function _xas_pack(evaluate, chunks::Vector{LanczosChunk{S}}, grid, md) where {S}
    n, count = md[:n_T], md[:n_ψ]
    data = if md[:ψ_is_list_input]
        values = Array{S}(undef, n, n, count, length(grid))
        for c in chunks
            values[:, :, c.ψ_index, :] = evaluate(c)
        end
        values
    else
        evaluate(only(chunks))
    end
    return md[:T_is_vector_input] ? data : dropdims(data; dims=(1, 2))
end
