# =====================================================================
# EncodingMap — site/label/mode → bit position in packed Vector{UInt64}
# =====================================================================

# --- Per-mode entry inside the EncodingMap ---

"""
    ModeEntry(site_name, label, word_idx, bit_offset, nbits, max_val, kind)

Locates one mode of one site inside a packed `Vector{UInt64}` state. Used by
`compile` (to lower `LadderEntry`s) and by `CompiledRestriction` (to build
masks).

* `word_idx`     — 1-based UInt64 word index inside the packed state
* `bit_offset`   — bit offset (0..63) inside that word
* `nbits`        — width of the bit span (1 for fermion; ≥1 for boson/spin)
* `max_val`      — maximum value the span can hold (1 for fermion; Nmax for
                   boson; 2S for spin's encoded mz)
* `kind`         — :fermion, :boson, or :spin
"""
struct ModeEntry
    site_name::Symbol
    label::Tuple                 # canonical label tuple, matches LadderEntry.label
    word_idx::Int
    bit_offset::Int
    nbits::Int
    max_val::Int
    kind::Symbol                 # :fermion | :boson | :spin
end

"""
    EncodingMap

A precomputed mapping from `(site_name, canonical_label) → ModeEntry`, plus
the global `nwords` count and the total bit width. Built once at basis
construction and consumed by `compile` and the basis enumerator.

Each mode fits in a single 64-bit word. Sites of at most 64 bits start
on the next word if they would straddle a boundary. Larger fermionic
sites fill consecutive bits across as many words as needed.
"""
struct EncodingMap
    entries::Dict{Tuple{Symbol, Tuple}, ModeEntry}   # (site_name, label) → entry
    site_kind::Dict{Symbol, Symbol}                  # site_name → :fermion/:boson/:spin
    nwords::Int
    total_bits::Int
end

function EncodingMap(hilbert::Hilbert)
    entries = Dict{Tuple{Symbol, Tuple}, ModeEntry}()
    site_kind = Dict{Symbol, Symbol}()
    bit_cursor = 0     # global bit position into the packed state

    for (site_name, site) in pairs(hilbert)
        kind = _site_kind(site)
        site_kind[site_name] = kind
        site_total = encoding_bits(site)

        offset = bit_cursor % 64
        if offset > 0 && site_total <= 64 && offset + site_total > 64
            bit_cursor += 64 - offset
        end
        for (label, span) in _mode_spans(site)
            offset = bit_cursor % 64
            if offset + span.nbits > 64
                bit_cursor += 64 - offset
            end
            entries[(site_name, label)] = ModeEntry(site_name, label,
                bit_cursor ÷ 64 + 1, bit_cursor % 64, span.nbits, span.max_val, kind)
            bit_cursor += span.nbits
        end
    end
    return EncodingMap(entries, site_kind, max(1, cld(bit_cursor, 64)), bit_cursor)
end

struct _ModeSpan
    nbits::Int
    max_val::Int
end

_site_kind(::FermionSite) = :fermion
_site_kind(::BosonSite)   = :boson
_site_kind(::SpinSite)    = :spin

_mode_spans(s::FermionSite) = (((i,), _ModeSpan(1, 1)) for i in mode_labels(s))
# A spin projection selects a value within one span, just like boson occupation.
_mode_spans(s::Union{BosonSite,SpinSite}) = (((), _ModeSpan(encoding_bits(s), local_dim(s) - 1)),)

# --- Mode lookup ------------------------------------------------------------

"""
    mode_entry(enc, site_name, label) -> ModeEntry

Resolve an entry. For sites whose canonical label is `()` (boson, spin), the
caller may pass either `()` or any other label; only the site is used for
those kinds.
"""
function mode_entry(enc::EncodingMap, site_name::Symbol, label::Tuple)
    kind = enc.site_kind[site_name]
    if kind === :fermion
        return enc.entries[(site_name, label)]
    else
        return enc.entries[(site_name, ())]
    end
end

# --- Bit get/set on a flat buffer -------------------------------------------
#
# All hot-path accesses use a flat Vector{UInt64} `buf` plus a 1-based offset
# `off` (the start of the encoded state's `nwords` slice). This keeps the
# interface uniform across direct buffer access and basis-state access.

@inline function get_span(buf::AbstractVector{UInt64}, off::Int,
                          word_idx::Int, bit_offset::Int, nbits::Int)
    @inbounds w = buf[off + word_idx - 1]
    mask = (UInt64(1) << nbits) - UInt64(1)
    return Int((w >> bit_offset) & mask)
end

@inline function set_span!(buf::AbstractVector{UInt64}, off::Int,
                           word_idx::Int, bit_offset::Int, nbits::Int, value::Int)
    mask = (UInt64(1) << nbits) - UInt64(1)
    @inbounds w = buf[off + word_idx - 1]
    w &= ~(mask << bit_offset)
    w |= (UInt64(value) & mask) << bit_offset
    @inbounds buf[off + word_idx - 1] = w
    return nothing
end

@inline get_span(buf::AbstractVector{UInt64}, off::Int, e::ModeEntry) =
    get_span(buf, off, e.word_idx, e.bit_offset, e.nbits)

@inline set_span!(buf::AbstractVector{UInt64}, off::Int, e::ModeEntry, value::Int) =
    set_span!(buf, off, e.word_idx, e.bit_offset, e.nbits, value)

# --- Single-fermion-bit helpers (the hot-path case) -------------------------

@inline function get_bit(buf::AbstractVector{UInt64}, off::Int,
                         word_idx::Int, bit_offset::Int)
    @inbounds w = buf[off + word_idx - 1]
    return Int((w >> bit_offset) & UInt64(1))
end

@inline function set_bit!(buf::AbstractVector{UInt64}, off::Int,
                          word_idx::Int, bit_offset::Int)
    @inbounds buf[off + word_idx - 1] |= UInt64(1) << bit_offset
    return nothing
end

@inline function clear_bit!(buf::AbstractVector{UInt64}, off::Int,
                            word_idx::Int, bit_offset::Int)
    @inbounds buf[off + word_idx - 1] &= ~(UInt64(1) << bit_offset)
    return nothing
end

# --- Lexicographic comparator over flat storage -----------------------------
#
# Used both at sort time (before any EagerBasis exists) and post-construction
# via the basis-aware wrapper.

@inline function _state_less_flat(buf::AbstractVector{UInt64}, nwords::Int, i::Int, j::Int)
    oi = (i - 1) * nwords + 1
    oj = (j - 1) * nwords + 1
    @inbounds for k in 0:nwords-1
        a, c = buf[oi + k], buf[oj + k]
        a == c || return a < c
    end
    return false
end
