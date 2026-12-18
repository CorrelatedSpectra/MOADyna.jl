_to_T_list(T::Union{OperatorSum,AbstractMatrix}) = [T]
function _to_T_list(Ts::AbstractVector)
    isempty(Ts) && throw(ArgumentError("provide at least one transition"))
    all(T -> T isa Union{OperatorSum,AbstractMatrix}, Ts) ||
        throw(ArgumentError("transitions must be symbolic operators or matrix actions"))
    return Ts
end

# All transitions use absorption orientation, including the decay channels.
function _transition_actions(transitions, basis, H; source_basis=nothing,
                             source_length=nothing, threaded=:auto)
    ops = _to_T_list(transitions)
    ket = source_basis === nothing && any(op -> op isa OperatorSum, ops) ? basis : source_basis
    if ket !== nothing
        source_length === nothing || source_length == length(ket) ||
            throw(DimensionMismatch("state length does not match the source basis"))
        source_length = length(ket)
    end
    actions = map(ops) do op
        if op isa OperatorSum
            H isa MatrixFreeOperator ? matrixfree(op, basis, ket; threaded) : assemble(op, basis, ket)
        else
            _transition_action(op, basis, H; threaded)
        end
    end
    source_id = ket === nothing ? nothing : basis_id(ket)
    for op in actions
        size(op, 1) == length(basis) ||
            throw(DimensionMismatch("transition destination and propagation basis disagree"))
        if op isa MatrixFreeOperator
            basis_id(op.bra) == basis_id(basis) || throw(ArgumentError(
                "transition destination basis does not match the propagation basis"))
            source_id === nothing && (source_id = basis_id(op.ket))
            basis_id(op.ket) == source_id ||
                throw(ArgumentError("transitions must agree on the source basis"))
        end
        source_length === nothing && (source_length = size(op, 2))
        size(op, 2) == source_length ||
            throw(DimensionMismatch("transition has $(size(op, 2)) source states, expected $source_length"))
    end
    return actions
end

function _excitation_block(ops, ψ)
    X = Matrix{ComplexF64}(undef, size(first(ops), 1), length(ops))
    for (k, op) in enumerate(ops)
        mul!(view(X, :, k), op, ψ)
    end
    return X
end

function _spectrum_lanczos(action, X, basis, restrictions, options; retain_basis=false)
    # Check darkness in the projected sector, including Pauli-blocked sources.
    restrictions === nothing || Responses._apply_to_columns!(X, restrictions, basis)
    iszero(X) && return nothing
    return Responses.block_lanczos(action, X; basis, restrictions, retain_basis, options...)
end

function _chunk(L, width, state, incident=0)
    if L === nothing
        return LanczosChunk([zeros(ComplexF64, 1, 1)], Matrix{ComplexF64}[],
                            zeros(ComplexF64, 1, width), width, state, incident, 0, true)
    end
    β = length(L.β) == length(L.α) ? L.β[1:end-1] : L.β
    return LanczosChunk(L.α, β, L.R, width, state, incident, L.n_iter, L.converged)
end

function _pole_grid(records, Eg, Γ)
    lo, hi = Inf, -Inf
    for L in records
        (L === nothing || iszero(L.R)) && continue
        # Only eigenvalues enter the window. The final coupling lies outside T_K.
        energies = eigvals!(Hermitian(_build_T_K(L.α, L.β)))
        lo = min(lo, first(energies) - Eg)
        hi = max(hi, last(energies) - Eg)
    end
    lo <= hi || throw(ArgumentError("all sources have rank zero, no automatic pole window exists"))
    return auto_grid(lo, hi, Γ)
end

# A single automatic grid reuses the retained solve. For a state list the
# preliminary pass determines the common window without storing every basis.
function _inner_lanczos_pass(f, action, basis, ops, states, grid, Eg, Γ, restrictions, options)
    solve(ψ, retain) = _spectrum_lanczos(action, _excitation_block(ops, ψ), basis,
                                          restrictions, options; retain_basis=retain)
    single = length(states) == 1
    retained = single ? solve(only(states), true) : nothing
    frequencies = if grid === :auto
        records = single ? (retained,) : (solve(ψ, false) for ψ in states)
        _pole_grid(records, Eg, Γ)
    else
        grid
    end
    converged = true
    for (i, ψ) in enumerate(states)
        inner = single ? retained : solve(ψ, true)
        converged &= inner === nothing || inner.converged
        f(inner, i, frequencies)
    end
    return frequencies, converged
end

# Group incident energies for matrix products without concatenating the
# retained Krylov vectors. Only the first K blocks enter the resolvent.
function _decay_sources(consume, inner, decay, grid, Eg, Γ)
    n_in = size(inner.R, 2)
    n_out = length(decay)
    rows = sum(a -> size(a, 1), inner.α)
    # Limit the full-space workspace for long scans to one panel of incident energies.
    batch = min(length(grid), max(1, 32 ÷ n_in))
    W = Matrix{ComplexF64}(undef, rows, batch*n_in)
    Y = Matrix{ComplexF64}(undef, size(first(inner.V_basis), 1), batch*n_in)
    X = Matrix{ComplexF64}(undef, size(first(decay), 2), n_out*n_in)
    for indices in Iterators.partition(eachindex(grid), batch)
        for (p, i) in enumerate(indices)
            z = complex(grid[i] + Eg, Γ/2)
            W[:, (p-1)*n_in+1:p*n_in] = _block_resolvent_action(inner.α, inner.β, z, inner.R)
        end
        cols = 1:length(indices)*n_in
        offset = 0
        for k in eachindex(inner.α)
            V = inner.V_basis[k]
            block = offset+1:offset+size(V, 2)
            mul!(view(Y, :, cols), V, view(W, block, cols), true, k > 1)
            offset += size(V, 2)
        end
        for (p, i) in enumerate(indices)
            incoming = view(Y, :, (p-1)*n_in+1:p*n_in)
            for (j, op) in enumerate(decay)
                mul!(view(X, :, j:n_out:n_out*n_in), op', incoming)
            end
            consume(X, i)
        end
    end
end
