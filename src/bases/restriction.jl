@enum RestrictionOp POPCOUNT BYTESUM WEIGHTED_SUM

"""
    CompiledRestriction

An inclusive integer interval on encoded occupations. Fermion counts
use a bit mask. Other quantities use integer weights in mode order,
with spin offsets absorbed into the bounds.
"""
struct CompiledRestriction
    mask::Vector{UInt64}
    min::Int
    max::Int
    scale::Int
    op::RestrictionOp
    weights::Vector{Int}
    mode_entries::Vector{ModeEntry}
end

compile_restriction(r::Restriction, enc::EncodingMap) =
    _compile_quantity(r.quantity, r.bounds, enc)

# Divide the common denominator first to keep exact intermediate values small.
function _scaled_integer(x, scale)
    d = denominator(x)
    iszero(rem(scale, d)) || throw(ArgumentError("cannot represent $x in units of 1/$scale"))
    return Base.checked_mul(Int(numerator(x)), scale ÷ Int(d))
end

function _scaled_bounds(bounds, scale; spin=false)
    eltype(bounds) <: Union{Integer,Rational} ||
        throw(ArgumentError("restriction bounds must be integers or rationals"))
    isempty(bounds) && return 1, 0
    if first(bounds) != last(bounds) && step(bounds) != 1 // scale &&
       !(spin && step(bounds) == 1)
        throw(ArgumentError("a restriction cannot skip quantum numbers (step $(step(bounds)))"))
    end
    return _scaled_integer(first(bounds), scale), _scaled_integer(last(bounds), scale)
end

_fermion_entries(q, enc) = ModeEntry[mode_entry(enc, name(s), (i,))
                                    for s in q.sites for i in mode_labels(s)]

function _compile_quantity(q::ParticleCount{Fermionic}, bounds::AbstractRange, enc::EncodingMap)
    entries = _fermion_entries(q, enc)
    mask = zeros(UInt64, enc.nwords)
    for e in entries
        mask[e.word_idx] |= UInt64(1) << e.bit_offset
    end
    lo, hi = _scaled_bounds(bounds, 1)
    return CompiledRestriction(mask, lo, hi, 1, POPCOUNT, Int[], entries)
end

function _compile_quantity(q::ParticleCount{Bosonic}, bounds::AbstractRange, enc::EncodingMap)
    entries = ModeEntry[mode_entry(enc, name(s), ()) for s in q.sites]
    lo, hi = _scaled_bounds(bounds, 1)
    return CompiledRestriction(UInt64[], lo, hi, 1, BYTESUM, ones(Int, length(entries)), entries)
end

_spin_S(::SpinSite{S}) where {S} = Rational{Int}(S)

function _compile_quantity(q::TotalSz, bounds::AbstractRange, enc::EncodingMap)
    entries = ModeEntry[mode_entry(enc, name(s), ()) for s in q.sites]
    # Encoded spin occupations are m + S, so both doubled bounds shift by Σ 2S.
    offset = mapreduce(e -> e.max_val, Base.checked_add, entries; init=0)
    lo, hi = _scaled_bounds(bounds, 2; spin=true)
    if first(bounds) != last(bounds) && step(bounds) == 1 && isodd(lo) != isodd(offset)
        lo, hi = 1, 0
    end
    return CompiledRestriction(UInt64[], Base.checked_add(lo, offset), Base.checked_add(hi, offset),
                               2, BYTESUM, fill(2, length(entries)), entries)
end

function _compile_quantity(q::WeightedParticleCount, bounds::AbstractRange, enc::EncodingMap)
    entries = _fermion_entries(q, enc)
    length(entries) == length(q.weights) ||
        throw(ArgumentError("expected one weight per fermion mode"))
    scale = reduce(lcm, (denominator(w) for w in q.weights); init=1)
    weights = [_scaled_integer(w, scale) for w in q.weights]
    lo, hi = _scaled_bounds(bounds, scale)
    return CompiledRestriction(UInt64[], lo, hi, scale, WEIGHTED_SUM, weights, entries)
end

@inline function _check(c::CompiledRestriction, buf::AbstractVector{UInt64}, off::Int)
    value = 0
    if c.op === POPCOUNT
        @inbounds for k in eachindex(c.mask)
            value += count_ones(buf[off + k - 1] & c.mask[k])
        end
    else
        @inbounds for i in eachindex(c.mode_entries)
            value += c.weights[i] * get_span(buf, off, c.mode_entries[i])
        end
    end
    return c.min ≤ value ≤ c.max
end
