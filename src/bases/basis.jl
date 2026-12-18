# =====================================================================
# EagerBasis — sorted-vector enumeration of restricted Hilbert sectors
# =====================================================================

"Supertype for bases that label the states of a Hilbert space."
abstract type AbstractBasis end

# --- basis_id token ---------------------------------------------------------

const _BASIS_ID_COUNTER = Threads.Atomic{UInt64}(UInt64(0))
_next_basis_id() = Threads.atomic_add!(_BASIS_ID_COUNTER, UInt64(1)) + UInt64(1)

# --- EagerBasis -------------------------------------------------------------

"""
    EagerBasis(hilbert, restrictions...)

Enumerate the states satisfying all restrictions and store their packed
occupations in sorted order. Use [`basis`](@ref) to construct a basis,
[`get_state`](@ref) to inspect a state and [`get_index`](@ref) to look up its index.
"""
struct EagerBasis <: AbstractBasis
    hilbert::Hilbert
    restrictions::Vector{Restriction}
    encoding::EncodingMap
    nwords::Int
    states::Vector{UInt64}        # flat: nwords × N, sorted lex ascending
    basis_id::UInt64
end

Base.length(b::EagerBasis) = length(b.states) ÷ b.nwords
encoding(b::EagerBasis) = b.encoding

"Return the unique identifier used to match a compiled operator to its source basis."
basis_id(b::EagerBasis) = b.basis_id

@inline state_offset(b::EagerBasis, i::Int) = (i - 1) * b.nwords + 1

"""
    get_state(b, i) -> view of length nwords

Return a view of the packed words of the `i`-th basis state. Treat this
view as read-only to preserve the basis ordering and state lookups.
"""
@inline function get_state(b::EagerBasis, i::Int)
    o = state_offset(b, i)
    return @view b.states[o : o + b.nwords - 1]
end

"""
    copy_state!(buf, src, off, nwords)

Copy `nwords` words from `src` starting at `off` (1-based) into `buf[1:nwords]`.
"""
@inline function copy_state!(buf::AbstractVector{UInt64},
                             src::AbstractVector{UInt64}, off::Int, nwords::Int)
    @inbounds for k in 1:nwords
        buf[k] = src[off + k - 1]
    end
    return buf
end

# --- get_index --------------------------------------------------------------

@inline function _state_less_query(b::EagerBasis, i::Int, q::AbstractVector{UInt64})
    # true iff b[i] < q
    o = state_offset(b, i)
    @inbounds for k in 0:b.nwords-1
        a, c = b.states[o + k], q[k + 1]
        a == c || return a < c
    end
    return false
end

@inline function _query_less_state(q::AbstractVector{UInt64}, b::EagerBasis, i::Int)
    # true iff q < b[i]
    o = state_offset(b, i)
    @inbounds for k in 0:b.nwords-1
        a, c = q[k + 1], b.states[o + k]
        a == c || return a < c
    end
    return false
end

"""
    get_index(b, q) -> Int

Return the position of state `q` (a length-`nwords` vector of `UInt64`)
inside `b`, or `0` if absent. Binary search; O(nwords · log N).
"""
function get_index(b::EagerBasis, q::AbstractVector{UInt64})
    length(q) == b.nwords ||
        throw(DimensionMismatch("query state has length $(length(q)); basis nwords=$(b.nwords)"))
    lo, hi = 1, length(b)
    @inbounds while lo ≤ hi
        mid = (lo + hi) >> 1
        if _state_less_query(b, mid, q)
            lo = mid + 1
        elseif _query_less_state(q, b, mid)
            hi = mid - 1
        else
            return mid
        end
    end
    return 0
end

# --- Construction -----------------------------------------------------------

function EagerBasis(hilbert::Hilbert, restrictions::Restriction...)
    rs = collect(Restriction, restrictions)
    enc = EncodingMap(hilbert)

    compiled = CompiledRestriction[compile_restriction(r, enc) for r in rs]
    partitions = _plan_partitions(enc, compiled)
    part_lists = [_enumerate_partition(p, enc.nwords) for p in partitions]
    part_radices = [length(list) ÷ enc.nwords for list in part_lists]
    M = reduce(Base.checked_mul, part_radices; init=1)
    nslots = Base.checked_mul(M, enc.nwords)
    if length(partitions) == 1
        states = only(part_lists)
    else
        states = zeros(UInt64, nslots)
        if M > 0 && !isempty(partitions)
            _enumerate_all!(states, part_lists, part_radices, enc.nwords, M)
        end
    end
    M > 1 && (states = _sort_flat_states!(states, enc.nwords, M))
    return EagerBasis(hilbert, rs, enc, enc.nwords, states, _next_basis_id())
end

# --- Partition planning -----------------------------------------------------

# Each partition owns its modes and every restriction that touches them.
# Restrictions sharing a mode are merged before enumeration.

struct _Partition
    mode_entries::Vector{ModeEntry}
    restrictions::Vector{CompiledRestriction}
end

function _plan_partitions(enc::EncodingMap, compiled::Vector{CompiledRestriction})
    # Union restrictions that share modes before enumerating independent sectors.
    nrestr = length(compiled)
    parent = collect(1:nrestr)
    function uf_find(x)
        while parent[x] != x
            parent[x] = parent[parent[x]]   # path compression
            x = parent[x]
        end
        return x
    end
    function uf_union(a::Int, b::Int)
        ra, rb = uf_find(a), uf_find(b)
        ra != rb && (parent[ra] = rb)
    end

    # First mode-occupant wins; subsequent occupants union into it.
    mode_owner = Dict{Tuple{Symbol,Tuple}, Int}()
    for (i, c) in enumerate(compiled)
        for e in c.mode_entries
            key = (e.site_name, e.label)
            if haskey(mode_owner, key)
                uf_union(mode_owner[key], i)
            else
                mode_owner[key] = i
            end
        end
    end

    # Bucket restrictions by their UF root.
    components = Dict{Int, Vector{Int}}()
    for i in 1:nrestr
        push!(get!(components, uf_find(i), Int[]), i)
    end

    partitions = _Partition[]
    for idxs in values(components)
        rs = compiled[idxs]
        modes = unique(ModeEntry[e for c in rs for e in c.mode_entries])
        push!(partitions, _Partition(modes, rs))
    end
    free = ModeEntry[e for (key, e) in enc.entries if !haskey(mode_owner, key)]
    isempty(free) || push!(partitions, _Partition(free, CompiledRestriction[]))
    return partitions
end

# Particle counts restrict combinations of fermion modes. Additional
# weighted constraints filter those combinations after all groups are set.
function _enumerate_partition(p::_Partition, nwords::Int)
    out = UInt64[]
    rec = zeros(UInt64, nwords)
    counts = filter(c -> c.op === POPCOUNT, p.restrictions)
    if isempty(p.restrictions)
        _walk_unrestricted!(out, rec, p.mode_entries, 1)
    elseif isempty(counts)
        _walk_weighted_pruned!(out, rec, p)
    else
        others = filter(c -> c.op !== POPCOUNT, p.restrictions)
        if length(counts) == 1 && length(only(counts).mode_entries) == length(p.mode_entries)
            _walk_popcount_with_filter!(out, rec, p.mode_entries, only(counts), others)
        else
            _walk_popcount_grouped!(out, rec, p.mode_entries, counts, others)
        end
    end
    return out
end

function _walk_unrestricted!(out::Vector{UInt64}, rec::Vector{UInt64},
                             modes::Vector{ModeEntry}, pos::Int)
    if pos > length(modes)
        # Emit a copy of `rec`.
        append!(out, rec)
        return
    end
    e = modes[pos]
    for v in 0:e.max_val
        set_span!(rec, 1, e, v)
        _walk_unrestricted!(out, rec, modes, pos + 1)
    end
    return
end

# Enumerate k occupied modes in lexicographic order across any number of words.
function _walk_popcount_with_filter!(out, rec, modes, count, others)
    n = length(modes)
    groups = [modes]
    counts = [0]
    indices = [Vector{Int}(undef, n)]
    for k in max(count.min, 0):min(count.max, n)
        counts[1] = k
        _emit_group_combinations!(out, rec, groups, counts, indices, others, 1)
    end
    return
end

# Modes with the same incidence across particle counts form one group.
function _walk_popcount_grouped!(out, rec, modes, restrictions, others)
    groups = Vector{ModeEntry}[]
    keys = Tuple[]
    group_index = Dict{Tuple,Int}()
    for e in modes
        key = Tuple((c.mask[e.word_idx] >> e.bit_offset) & UInt64(1)
                    for c in restrictions)
        g = get(group_index, key, 0)
        if g == 0
            push!(groups, ModeEntry[])
            push!(keys, key)
            g = length(groups)
            group_index[key] = g
        end
        push!(groups[g], e)
    end

    R, G = length(restrictions), length(groups)
    incidence = Bool[keys[g][r] != 0 for r in 1:R, g in 1:G]
    remaining = zeros(Int, R, G + 1)
    for g in G:-1:1, r in 1:R
        remaining[r, g] = remaining[r, g+1] + (incidence[r, g] ? length(groups[g]) : 0)
    end
    running = zeros(Int, R)
    counts = zeros(Int, G)
    indices = [Vector{Int}(undef, length(group)) for group in groups]
    _walk_group_counts!(out, rec, restrictions, others, groups, incidence, remaining,
                        running, counts, indices, 1)
    nothing
end

function _walk_group_counts!(out::Vector{UInt64}, rec::Vector{UInt64},
                             restrictions::Vector{CompiledRestriction}, others,
                             groups::Vector{Vector{ModeEntry}},
                             incidence::Matrix{Bool}, remaining::Matrix{Int},
                             running::Vector{Int}, counts::Vector{Int},
                             indices::Vector{Vector{Int}}, g::Int)
    if g > length(groups)
        for r in eachindex(restrictions)
            c = restrictions[r]
            c.min <= running[r] <= c.max || return
        end
        _emit_group_combinations!(out, rec, groups, counts, indices, others, 1)
        return
    end

    lo, hi = 0, length(groups[g])
    for r in eachindex(restrictions)
        c = restrictions[r]
        running[r] > c.max && return
        running[r] + remaining[r,g] < c.min && return
        if incidence[r,g]
            lo = max(lo, max(c.min,running[r]) - running[r] - remaining[r,g+1])
            hi = min(hi, c.max - running[r])
        end
    end
    lo > hi && return
    for k in lo:hi
        counts[g] = k
        for r in eachindex(restrictions)
            incidence[r,g] && (running[r] += k)
        end
        _walk_group_counts!(out, rec, restrictions, others, groups, incidence, remaining,
                            running, counts, indices, g+1)
        for r in eachindex(restrictions)
            incidence[r,g] && (running[r] -= k)
        end
    end
    nothing
end

function _emit_group_combinations!(out::Vector{UInt64}, rec::Vector{UInt64},
                                   groups::Vector{Vector{ModeEntry}},
                                   counts::Vector{Int}, indices::Vector{Vector{Int}},
                                   others, g::Int)
    if g > length(groups)
        all(c -> _check(c, rec, 1), others) && append!(out, rec)
        return
    end
    modes, index, k = groups[g], indices[g], counts[g]
    for j in 1:k
        index[j] = j
    end
    while true
        for j in 1:k
            set_span!(rec, 1, modes[index[j]], 1)
        end
        _emit_group_combinations!(out, rec, groups, counts, indices, others, g+1)
        for j in 1:k
            set_span!(rec, 1, modes[index[j]], 0)
        end
        _next_group_combination!(index, length(modes), k) || break
    end
    nothing
end

function _next_group_combination!(index::Vector{Int}, n::Int, k::Int)
    i = k
    while i >= 1 && index[i] == n - k + i
        i -= 1
    end
    i == 0 && return false
    index[i] += 1
    for j in i+1:k
        index[j] = index[j-1] + 1
    end
    true
end

# Suffix bounds prune branches that cannot reach the target weighted sums.
function _walk_weighted_pruned!(out::Vector{UInt64}, rec::Vector{UInt64}, p::_Partition)
    n = length(p.mode_entries)
    R = length(p.restrictions)

    # Per-restriction weight vector aligned to p.mode_entries: weights[r][k]
    # is the scaled-int weight for mode k under restriction r. Modes not
    # mentioned by a particular restriction get weight 0.
    weights = Vector{Vector{Int}}(undef, R)
    for r_idx in 1:R
        c = p.restrictions[r_idx]
        w = zeros(Int, n)
        for (k, ce) in enumerate(c.mode_entries)
            for (i, pe) in enumerate(p.mode_entries)
                if pe.site_name == ce.site_name && pe.label == ce.label
                    w[i] = c.weights[k]
                    break
                end
            end
        end
        weights[r_idx] = w
    end

    # Suffix bounds: suffix_lo[r][pos] = min Σ_{k=pos..n} w_{r,k} v_k;
    # similarly suffix_hi. v_k ∈ 0..max_val_k. Indexed 1..n+1; entry n+1 is 0.
    suffix_lo = [zeros(Int, n + 1) for _ in 1:R]
    suffix_hi = [zeros(Int, n + 1) for _ in 1:R]
    for r_idx in 1:R
        for pos in n:-1:1
            e = p.mode_entries[pos]
            w = weights[r_idx][pos]
            contrib_lo = min(0, w * e.max_val)
            contrib_hi = max(0, w * e.max_val)
            suffix_lo[r_idx][pos] = suffix_lo[r_idx][pos + 1] + contrib_lo
            suffix_hi[r_idx][pos] = suffix_hi[r_idx][pos + 1] + contrib_hi
        end
    end

    running = zeros(Int, R)
    _weighted_walk!(out, rec, p, weights, suffix_lo, suffix_hi, running, 1, n, R)

    return
end

function _weighted_walk!(out::Vector{UInt64}, rec::Vector{UInt64},
                         p::_Partition, weights::Vector{Vector{Int}},
                         suffix_lo::Vector{Vector{Int}}, suffix_hi::Vector{Vector{Int}},
                         running::Vector{Int}, pos::Int, n::Int, R::Int)
    if pos > n
        for r_idx in 1:R
            c = p.restrictions[r_idx]
            (c.min ≤ running[r_idx] ≤ c.max) || return
        end
        append!(out, rec)
        return
    end
    e = p.mode_entries[pos]
    @inbounds for v in 0:e.max_val
        # Update running sums.
        for r_idx in 1:R
            running[r_idx] += weights[r_idx][pos] * v
        end
        # Pruning: any restriction whose [running + suffix_lo, running + suffix_hi]
        # is disjoint from [c.min, c.max] cannot be satisfied — skip.
        prune = false
        for r_idx in 1:R
            c = p.restrictions[r_idx]
            lo = running[r_idx] + suffix_lo[r_idx][pos + 1]
            hi = running[r_idx] + suffix_hi[r_idx][pos + 1]
            if hi < c.min || lo > c.max
                prune = true
                break
            end
        end
        if !prune
            set_span!(rec, 1, e, v)
            _weighted_walk!(out, rec, p, weights, suffix_lo, suffix_hi,
                            running, pos + 1, n, R)
        end
        # Restore running sums for the next v.
        for r_idx in 1:R
            running[r_idx] -= weights[r_idx][pos] * v
        end
    end
    # Reset this mode's bits before returning to the parent frame.
    set_span!(rec, 1, e, 0)
    return
end

# --- Mixed-radix unranking enumeration of the global product ---------------
#
# `part_lists[p]` stores partition p's records flat (each record has stride
# enc.nwords). `part_radices[p] = length(part_lists[p]) ÷ enc.nwords` is the
# per-partition cardinality. Each global candidate r ∈ 0:M-1 decomposes into
# (k_1, k_2, …) where k_p = r % radices[p]; r ÷= radices[p].

function _enumerate_all!(states::Vector{UInt64},
                         part_lists::Vector{Vector{UInt64}},
                         part_radices::Vector{Int},
                         nwords::Int, M::Int)
    # Each task fills a disjoint range of packed states.
    chunks = collect(Iterators.partition(0:M-1, _enum_chunk_size(M)))
    @tasks for r_chunk in chunks
        @set scheduler = :dynamic
        buf = zeros(UInt64, nwords)
        for r in r_chunk
            fill!(buf, UInt64(0))
            rr = r
            @inbounds for p in eachindex(part_lists)
                radix = part_radices[p]
                k = rr % radix
                rr ÷= radix
                src_off = k * nwords + 1
                src = part_lists[p]
                for w in 1:nwords
                    buf[w] |= src[src_off + w - 1]
                end
            end
            dst_off = r * nwords + 1
            @inbounds for w in 1:nwords
                states[dst_off + w - 1] = buf[w]
            end
        end
    end
    return states
end

@inline _enum_chunk_size(M::Int) = max(64, M ÷ (8 * Threads.nthreads()))

# --- Sort: index-permutation sort, then threaded gather --------------------

function _sort_flat_states!(states::Vector{UInt64}, nwords::Int, N::Int)
    nwords == 1 && return sort!(states)
    perm = collect(1:N)
    sort!(perm; alg = QuickSort,
          lt = (i, j) -> _state_less_flat(states, nwords, i, j))
    sorted = similar(states)
    @tasks for k in 1:N
        @set scheduler = :dynamic
        src_off = (perm[k] - 1) * nwords + 1
        dst_off = (k - 1) * nwords + 1
        @inbounds for w in 0:nwords-1
            sorted[dst_off + w] = states[src_off + w]
        end
    end
    return sorted
end

# --- show -------------------------------------------------------------------

Base.show(io::IO, b::EagerBasis) = print(io,
    "EagerBasis(", length(b), " states, nwords=", b.nwords,
    ", restrictions=", length(b.restrictions), ", id=", b.basis_id, ")")

# =====================================================================
# basis() — lowercase factory function (user-facing API)
# =====================================================================

"""
    basis(h::Hilbert, restrictions...; lazy::Bool = false) -> AbstractBasis

Construct a basis enumerating all states in `h` that satisfy the given
`restrictions` (which are `Restriction` objects from `MOADyna.Algebra`).

By default returns an [`EagerBasis`](@ref): all states are enumerated
upfront and stored as a sorted list of bit-packed states. Suitable for
problems with up to ~10⁷ states.

`lazy = true` is reserved for a future streaming/lazy basis implementation
and currently throws `ArgumentError`.

# Example
```julia
m = ShellModel([:Ni_2p, :Ni_3d, :L_3d])
b = basis(m.hilbert, n_fermion(m.hilbert) == 24,
                     n_fermion([m.sites[:Ni_2p]]) == 6)
```

For shell-keyed restrictions see also the `basis(m::ShellModel, ...)`
overload in `MOADyna.Shells`.
"""
function basis(h::Hilbert, restrictions...; lazy::Bool = false)
    if lazy
        throw(ArgumentError(
            "lazy basis not yet implemented; this kwarg is reserved for a " *
            "future streaming-basis implementation. Use `basis(h, ...; lazy=false)` " *
            "(the default) for the eager enumeration."))
    end
    return EagerBasis(h, restrictions...)
end

# =====================================================================
# apply_restriction! — public projection API
# =====================================================================

"""
    apply_restriction!(v, R, basis) -> v

Zero the amplitudes of states that violate any supplied restriction.
`R` may be a single restriction, a vector of restrictions, or `nothing` to
leave the vector unchanged. Restrictions are compiled once per call.
"""
apply_restriction!(v::AbstractVector, ::Nothing, ::AbstractBasis) = v

function apply_restriction!(v::AbstractVector, R::Union{Restriction,AbstractVector{<:Restriction}},
                            basis::EagerBasis)
    Base.require_one_based_indexing(v)
    length(v) == length(basis) || throw(DimensionMismatch(
        "v has length $(length(v)), basis has $(length(basis))"))
    rs = R isa Restriction ? (R,) : R
    isempty(rs) && return v
    compiled = map(r -> compile_restriction(r, basis.encoding), rs)
    @inbounds for i in 1:length(basis)
        off = state_offset(basis, i)
        for c in compiled
            if !_check(c, basis.states, off)
                v[i] = zero(eltype(v))
                break
            end
        end
    end
    return v
end
