# =====================================================================
# assemble — parallel sparse matrix construction
# =====================================================================
#
# Two-pass construction writes CSC directly without a COO scratch buffer:
#   Pass 1: each chunk produces a *mini-CSC* (colptr, rowval, nzval)
#           for its column slab, with grouped elements sorted by row.
#   Pass 2: stitch the mini-CSCs into the final SparseMatrixCSC by
#           concatenating rowval/nzval and offsetting each chunk's
#           colptr. No global COO triplets, no sparse(I,J,V) scratch.
#
# Index type Idx is auto-selected: Int32 when length(basis) <= typemax(Int32)-1
# AND nnz fits Int32, else Int. Int32 halves index storage in colptr and rowval;
# the numerical nzval element type is unchanged.

function _projection_plan(A, bra, ket)
    _same_encoding(bra.encoding, ket.encoding) || throw(ArgumentError(
        "source and destination bases must have identical site and mode encodings"))
    H = A isa OperatorSum ? compile(A, ket) : A
    H.basis_id == basis_id(ket) || throw(ArgumentError(
        "compiled operator does not belong to the source basis"))
    return H
end

"""
    assemble(A, basis) -> SparseMatrixCSC
    assemble(A, bra, ket) -> SparseMatrixCSC

Build the sparse matrix of `A` with rows in `bra` and columns in `ket`.
The two bases may have different restrictions but must share a mode
encoding. Supply an `OperatorSum` or a [`CompiledHamiltonian`](@ref)
compiled against `ket`. The one-basis form uses the same basis on both sides.
"""
assemble(A::Union{OperatorSum,CompiledHamiltonian}, basis::EagerBasis) =
    assemble(A, basis, basis)

function assemble(A::Union{OperatorSum,CompiledHamiltonian}, bra::EagerBasis, ket::EagerBasis)
    H = _projection_plan(A, bra, ket)
    return _assemble_projected(H, ket, _StateIndex(bra))
end

function _assemble_projected(H, basis, index)
    largest_dimension = max(length(basis), length(index.basis))
    Idx = largest_dimension <= typemax(Int32) - 1 ? Int32 : Int
    return _assemble_with_idx(H, basis, index, Idx)
end

function _assemble_with_idx(H::CompiledHamiltonian{T}, basis::EagerBasis, index,
                            ::Type{Idx}) where {T, Idx<:Integer}
    N = length(basis)
    chunks = collect(Iterators.partition(1:N, _assemble_chunk_size(N)))

    # Contiguous column slabs need no cross-chunk element merge.
    locals = tmap(chunks; scheduler = :dynamic) do chunk
        _assemble_chunk(chunk, H, basis, index, T, Idx)
    end

    # If Idx is Int32 but nnz overflows it, retry with Int. We can't
    # know nnz before pass-1, so this is the natural place to check.
    total_nnz_int = 0
    @inbounds for k in eachindex(locals)
        total_nnz_int += length(locals[k][2])
    end
    if Idx === Int32 && total_nnz_int > typemax(Int32) - 1
        # Repack and retry. Rare path; not worth optimizing.
        locals = nothing
        GC.gc()
        return _assemble_with_idx(H, basis, index, Int)
    end

    return _pass2_stitch(locals, chunks, N, total_nnz_int, T, Idx, length(index.basis))
end

# Helper kept out-of-line so the inner `@tasks` does not capture local
# variables of `_assemble_with_idx` (OhMyThreads' boxing detector
# otherwise refuses to compile the loop).
function _pass2_stitch(locals, chunks, N::Int, total_nnz::Int,
                       ::Type{T}, ::Type{Idx}, nrows::Int=N) where {T, Idx<:Integer}
    n_chunks = length(locals)

    # Per-chunk row offset into the global rowval/nzval arrays.
    row_offsets = Vector{Int}(undef, n_chunks)
    acc = 0
    @inbounds for k in 1:n_chunks
        row_offsets[k] = acc
        acc += length(locals[k][2])
    end
    @assert acc == total_nnz

    colptr = Vector{Idx}(undef, N + 1)
    rowval = Vector{Idx}(undef, total_nnz)
    nzval  = Vector{T}(undef, total_nnz)
    colptr[1] = Idx(1)

    @tasks for k in 1:n_chunks
        @set scheduler = :dynamic
        chunk = chunks[k]
        local_colptr, local_rowval, local_nzval = locals[k]
        row_off = row_offsets[k]
        n_cols = length(chunk)

        # Stitch colptr: column j of the global matrix ends at
        # local_colptr[j_local+1] + row_off. (local_colptr is Int and
        # 1-based within the chunk; row_off shifts it into global row
        # position. The conversion to `Idx` is safe here because the
        # caller has verified `total_nnz ≤ typemax(Idx) - 1`.)
        @inbounds for j_local in 1:n_cols
            j = chunk[j_local]
            colptr[j + 1] = Idx(local_colptr[j_local + 1] + row_off)
        end

        # Copy rowval / nzval into global slot.
        n_chunk = length(local_rowval)
        @inbounds for t in 1:n_chunk
            rowval[row_off + t] = local_rowval[t]
            nzval[row_off + t]  = local_nzval[t]
        end
    end

    return SparseMatrixCSC{T, Idx}(nrows, N, colptr, rowval, nzval)
end

@inline _assemble_chunk_size(N::Int) = max(64, N ÷ (8 * Threads.nthreads()))

# Per-chunk worker. Lifted out of `_assemble_with_idx` so the generic
# compiler specializes on (CompiledHamiltonian{T}, EagerBasis, T, Idx).
#
# Returns a chunk-local mini-CSC:
#   colptr_chunk : Vector{Int}  of length n_cols+1, 1-based, local positions
#   rowval_chunk : Vector{Idx}  of length nnz_chunk, sorted within each column
#   nzval_chunk  : Vector{T}    of length nnz_chunk
#
# Note `colptr_chunk` uses `Int` (not `Idx`) so a chunk whose local nnz
# would temporarily exceed `typemax(Idx)` does not throw before
# `_assemble_with_idx` has had a chance to verify the *global* nnz against
# `typemax(Idx)` and (if needed) retry with `Idx = Int`. Row indices are
# bounded by the destination basis size (checked at the call site),
# so converting them to `Idx` here is always safe.
function _assemble_chunk(chunk, H::CompiledHamiltonian{T}, basis::EagerBasis,
                         index, ::Type{T}, ::Type{Idx}) where {T, Idx<:Integer}
    n_cols = length(chunk)
    elements = Tuple{Int,T}[]

    colptr_chunk = Vector{Int}(undef, n_cols + 1)
    rowval_chunk = Idx[]
    nzval_chunk  = T[]
    new_state    = Vector{UInt64}(undef, basis.nwords)

    colptr_chunk[1] = 1

    for (j_local, j) in enumerate(chunk)
        empty!(elements)
        _foreach_projected_element(H, basis, j, index, new_state) do i, value
            push!(elements, (i, value))
        end

        # Groups have distinct row indices, so sorting needs no stability buffer.
        sort!(elements; by=first, alg=QuickSort)
        for (i, value) in elements
            push!(rowval_chunk, Idx(i))
            push!(nzval_chunk, value)
        end

        colptr_chunk[j_local + 1] = length(rowval_chunk) + 1
    end

    # Drop push!-grown capacity slack (up to ~2× length) so it does not
    # coexist with the final CSC arrays during pass-2 stitch. `copy(v)`
    # allocates a fresh, tight-capacity buffer; the original goes to GC.
    # Equivalent to `sizehint!(v, length(v); shrink=true)` but works on
    # Julia 1.10 (the `shrink` keyword was added in 1.11).
    rowval_chunk = copy(rowval_chunk)
    nzval_chunk  = copy(nzval_chunk)

    return (colptr_chunk, rowval_chunk, nzval_chunk)
end

# =====================================================================
# _apply_chain_rtl! — walk a compiled term right-to-left
# =====================================================================
#
# Returns the accumulated phase as a value of the same eltype as
# H.terms[i].coef. Phase 0 means "term vanishes on this state".
#
# The rightmost entry acts on |ψ⟩ first.
# Mutates `state` in place to the resulting |φ⟩.

function _apply_chain_rtl!(state::AbstractVector{UInt64},
                           H::CompiledHamiltonian{T},
                           term::CompiledTerm{T})::T where {T}
    if term.kind === EMPTY_CHAIN
        return one(T)
    elseif term.kind === FERM_CHAIN
        return _apply_fermion_chain!(state, H, term)
    end
    phase = one(T)
    # Walk entries from chain_length down to 1 (right-to-left).
    @inbounds for k in term.chain_length:-1:1
        ce = H.entries[term.chain_offset + k]
        kind = ce.kind
        if kind === FERM_C
            # Annihilate fermion at (word_idx, bit_offset). Must be set;
            # phase ×= JW sign from occupied fermion bits below this position.
            v = get_bit(state, 1, ce.word_idx, ce.bit_offset)
            v == 0 && return zero(T)
            sgn = _jw_parity(state, ce.word_idx, ce.bit_offset, H.fermion_mask)
            clear_bit!(state, 1, ce.word_idx, ce.bit_offset)
            phase = sgn == 0 ? phase : -phase
        elseif kind === FERM_CDAG
            v = get_bit(state, 1, ce.word_idx, ce.bit_offset)
            v == 1 && return zero(T)
            sgn = _jw_parity(state, ce.word_idx, ce.bit_offset, H.fermion_mask)
            set_bit!(state, 1, ce.word_idx, ce.bit_offset)
            phase = sgn == 0 ? phase : -phase
        elseif kind === BOS_B
            n = get_span(state, 1, ce.word_idx, ce.bit_offset, ce.nbits)
            n == 0 && return zero(T)
            phase *= T(sqrt(n))
            set_span!(state, 1, ce.word_idx, ce.bit_offset, ce.nbits, n - 1)
        elseif kind === BOS_BDAG
            n = get_span(state, 1, ce.word_idx, ce.bit_offset, ce.nbits)
            n >= ce.max_val && return zero(T)
            phase *= T(sqrt(n + 1))
            set_span!(state, 1, ce.word_idx, ce.bit_offset, ce.nbits, n + 1)
        elseif kind === SPIN_SZ
            mz_enc = get_span(state, 1, ce.word_idx, ce.bit_offset, ce.nbits)
            mz_enc == ce.target_value || return zero(T)
            # max_val = 2S; mz = encoded - S → 2·mz = 2·encoded - max_val.
            mz_doubled = 2 * mz_enc - ce.max_val
            phase *= T(mz_doubled // 2)
        elseif kind === SPIN_SPLUS
            mz_enc = get_span(state, 1, ce.word_idx, ce.bit_offset, ce.nbits)
            mz_enc == ce.target_value || return zero(T)
            mz_enc >= ce.max_val && return zero(T)
            # S+|S, m⟩ = √((S-m)(S+m+1)) |S, m+1⟩
            # m = mz_enc - S, S = max_val/2.
            S_f = ce.max_val / 2
            m_f = mz_enc - S_f
            coef = sqrt((S_f - m_f) * (S_f + m_f + 1))
            phase *= T(coef)
            set_span!(state, 1, ce.word_idx, ce.bit_offset, ce.nbits, mz_enc + 1)
        elseif kind === SPIN_SMINUS
            mz_enc = get_span(state, 1, ce.word_idx, ce.bit_offset, ce.nbits)
            mz_enc == ce.target_value || return zero(T)
            mz_enc == 0 && return zero(T)
            # S-|S, m⟩ = √((S+m)(S-m+1)) |S, m-1⟩
            S_f = ce.max_val / 2
            m_f = mz_enc - S_f
            coef = sqrt((S_f + m_f) * (S_f - m_f + 1))
            phase *= T(coef)
            set_span!(state, 1, ce.word_idx, ce.bit_offset, ce.nbits, mz_enc - 1)
        end
    end
    return phase
end

@inline function _apply_fermion_chain!(state, H::CompiledHamiltonian{T}, term) where {T}
    negative = term.negative_phase
    @inbounds for w in 1:H.nwords
        word = state[w]
        required = H.masks_flat[term.ann_mask_offset + w]
        forbidden = H.masks_flat[term.cre_forbid_mask_offset + w]
        (word & required) == required && iszero(word & forbidden) || return zero(T)
        negative ⊻= isodd(count_ones(word & H.masks_flat[term.action_mask_offset + H.nwords + w]))
        state[w] = word ⊻ H.masks_flat[term.action_mask_offset + w]
    end
    return negative ? -one(T) : one(T)
end

# Jordan-Wigner parity: count occupied fermion bits *strictly below*
# (word_idx, bit_offset). Boson/spin spans and padding never contribute.
# Returns 0 for even parity (no sign flip), 1 for odd.
@inline function _jw_parity(state::AbstractVector{UInt64}, word_idx::Int,
                            bit_offset::Int, fermion_mask::Vector{UInt64})
    n = 0
    @inbounds for w in 1:word_idx-1
        n += count_ones(state[w] & fermion_mask[w])
    end
    @inbounds if bit_offset > 0
        mask_below = (UInt64(1) << bit_offset) - UInt64(1)
        n += count_ones(state[word_idx] & fermion_mask[word_idx] & mask_below)
    end
    return n & 1
end

# =====================================================================
# Per-term prechecks
# =====================================================================

@inline function _term_precheck_fails(H::CompiledHamiltonian, term::CompiledTerm,
                                      buf::AbstractVector{UInt64}, off::Int)
    # Fermionic prechecks.
    if term.ann_mask_offset >= 0
        @inbounds for w in 1:H.nwords
            ann = H.masks_flat[term.ann_mask_offset + w]
            if (buf[off + w - 1] & ann) != ann
                return true
            end
        end
    end
    if term.cre_forbid_mask_offset >= 0
        @inbounds for w in 1:H.nwords
            cre = H.masks_flat[term.cre_forbid_mask_offset + w]
            if (buf[off + w - 1] & cre) != UInt64(0)
                return true
            end
        end
    end
    # Boson prechecks.
    if term.boson_req_count > 0
        @inbounds for k in 0:term.boson_req_count-1
            (entry_idx, min_occ, _max) = H.boson_reqs[term.boson_req_start + k]
            ce = H.entries[entry_idx]
            occ = get_span(buf, off, ce.word_idx, ce.bit_offset, ce.nbits)
            occ < min_occ && return true
        end
    end
    return false
end
