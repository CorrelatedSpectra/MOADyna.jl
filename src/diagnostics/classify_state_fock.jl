using ..PointGroups: PointGroup, lift
import ..PointGroups: classify_state

# Each shell contributes two spin blocks in down-then-up order.
function _lift_blocks(basis, m)
    blocks = Vector{ModeEntry}[]
    mask = zeros(UInt64, basis.nwords)
    for shell in m.shells
        entries = _shell_entries(basis, m, shell)
        for e in entries
            mask[e.word_idx] |= UInt64(1) << e.bit_offset
        end
        push!(blocks, entries[1:2:end], entries[2:2:end])
    end
    return blocks, mask
end

# All size-k subsets of 1:n, as ascending Vector{Int}s (small n; no dep).
function _subsets(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    k < 0 && return out
    k == 0 && return push!(out, Int[])
    k > n && return out
    idx = collect(1:k)
    while true
        push!(out, copy(idx))
        i = k
        while i ≥ 1 && idx[i] == n - k + i
            i -= 1
        end
        i == 0 && break
        idx[i] += 1
        for j in (i + 1):k
            idx[j] = idx[j - 1] + 1
        end
    end
    return out
end

"""
    classify_state(ψ, basis, m, G; tol=1e-6)
    classify_state(states, m, G; state=1, tol=1e-6)

Return the spatial point-group weights, dominant irrep and its weight for
a many-body state. For `Eigenstates` or `SelectedEigen`, `state` selects the
eigenvector column. Only shells in `m` rotate. Spins and any additional
sites in the basis remain fixed.

With spin-orbit coupling or a magnetic field, spatial symmetry alone may
not be conserved. In a restricted or selected basis, an error is raised if
any rotation leaves a fraction of the state's weight greater than `tol`
outside the basis.
"""
classify_state(sys::Union{Eigenstates,SelectedEigen}, m::ShellModel, G::PointGroup; kwargs...) =
    classify_state(sys, sys.basis, m, G; kwargs...)

function classify_state(sys::Union{Eigenstates,SelectedEigen}, basis::AbstractBasis,
                        m::ShellModel, G::PointGroup; state::Int=1, tol::Real=1e-6)
    E = _eigenpairs(sys, basis)
    return classify_state(view(E.vectors, :, state), basis, m, G; tol)
end

function classify_state(ψ::AbstractVector, basis::AbstractBasis, m::ShellModel,
                        G::PointGroup; tol::Real=1e-6)
    length(ψ) == length(basis) || throw(DimensionMismatch(
        "classify_state: length(ψ) = $(length(ψ)) != length(basis) = $(length(basis))"))
    isfinite(tol) && tol >= 0 || throw(ArgumentError("tol must be finite and nonnegative."))
    v = ComplexF64.(ψ)
    nrm = norm(v)
    isfinite(nrm) && nrm > 0 || throw(ArgumentError("The state must have finite, nonzero norm."))
    v ./= nrm
    return classify_state(_lift_matrix_elements(v, basis, m, G; tol), G; tol)
end

function _lift_matrix_elements(ψ, basis, m, G; tol=1e-6)
    blocks, mask = _lift_blocks(basis, m)
    rep = lift(G, [m.ell[s] for s in m.shells])
    weight = norm(ψ)^2
    me = Vector{ComplexF64}(undef, length(G.elements))
    for g in eachindex(G.elements)
        φ, projected = _apply_lift(g, ψ, basis, rep, blocks, mask)
        if projected
            # Amplitudes may cancel outside the retained space. Compare norms
            # only when the rotation actually reaches a missing determinant.
            lost = weight - norm(φ)^2
            lost <= tol * weight || error(
                "classify_state: rotation $(G.elements[g].tag) leaves $(lost / weight) " *
                "of the state weight outside the basis (tol=$tol).")
        end
        me[g] = dot(ψ, φ)
    end
    return me
end

# A Slater overlap factors into minors of the shell and spin blocks.
# Discard numerical zeros before taking the product across blocks.
function _block_minors(D, source)
    choices = Tuple{Vector{Int},ComplexF64}[]
    for target in _subsets(size(D, 1), length(source))
        amplitude = det(D[target, source])
        abs(amplitude) > 1e-12 && push!(choices, (target, amplitude))
    end
    return choices
end

# Grouping all down modes before the up modes in a shell exchanges each
# down orbital with the occupied up orbitals preceding it. Shell occupations
# and spectator bits are unchanged, so their source and target signs cancel.
function _spin_sign(down, up)
    swaps = 0
    for d in down, u in up
        swaps += u < d
    end
    return isodd(swaps) ? -1 : 1
end

function _apply_lift(g, ψ, basis, rep, blocks, mask)
    φ = zeros(ComplexF64, length(ψ))
    projected = false
    buf = similar(mask)
    Ds = [rep.mode_action[(g, cld(k, 2))] for k in eachindex(blocks)]
    source = [Int[] for _ in blocks]
    for i in eachindex(ψ)
        iszero(ψ[i]) && continue
        off = (i - 1) * basis.nwords + 1
        for (k, entries) in enumerate(blocks)
            empty!(source[k])
            for (a, e) in enumerate(entries)
                get_bit(basis.states, off, e.word_idx, e.bit_offset) == 1 && push!(source[k], a)
            end
        end
        c = ψ[i]
        for k in 1:2:length(blocks)
            c *= _spin_sign(source[k], source[k+1])
        end
        choices = _block_minors.(Ds, source)
        for target in Iterators.product(choices...)
            _pack_target!(buf, basis, off, mask, blocks, target)
            j = get_index(basis, buf)
            if j == 0
                projected = true
                continue
            end
            A = prod(last, target)
            for k in 1:2:length(blocks)
                A *= _spin_sign(first(target[k]), first(target[k+1]))
            end
            φ[j] += A * c
        end
    end
    return φ, projected
end

function _pack_target!(buf, basis, off, mask, blocks, target)
    for w in eachindex(mask)
        buf[w] = basis.states[off + w - 1] & ~mask[w]
    end
    for k in eachindex(blocks), a in first(target[k])
        e = blocks[k][a]
        buf[e.word_idx] |= UInt64(1) << e.bit_offset
    end
    return buf
end
