# =====================================================================
# Sites — local Hilbert spaces
# =====================================================================
#
# Generic site types with no domain-specific physics. Multiplet semantics
# (atomic shells, orbital labels, point-group machinery) live in higher
# modules (MOADyna.Shells) and produce these primitive sites with auxiliary
# label maps.

# --- Statistics tags ---

"Statistics tag governing the exchange of operators on distinct sites."
abstract type Statistics end
"Fermionic ladder operators anticommute on different modes."
struct Fermionic <: Statistics end
"Bosonic and spin operators commute on different sites."
struct Bosonic <: Statistics end

const _MAX_SITE_OCCUPATION = (Int(1) << 62) - 1

# --- Abstract site ---

"""
    AbstractSite

Supertype for the local Hilbert spaces ("sites") a `Hilbert` is built from.
Concrete sites — `FermionSite`, `BosonSite`, `SpinSite` — carry a `name` and
define their local dimension, particle statistics, and mode labelling. Two
sites are equal iff they have the same type and the same name.
"""
abstract type AbstractSite end

"""
    name(site::AbstractSite) -> Symbol

Human-readable identifier for the site. Two sites are equal iff they have
the same type and the same name.
"""
function name end

"Return the exchange statistics tag of a site, `Fermionic()` or `Bosonic()`."
function statistics end

"Return the number of local basis states, using `BigInt` for large fermionic sites."
function local_dim end

"Iterate over a site's mode indices, spin projections, or the single boson label `()`."
function mode_labels end

"Iterate over the site's labels in the tuple form used by operator chains."
function mode_labels_canonical end

"Validate a mode label or spin projection and return its canonical tuple."
function normalize_label end

"Return the number of bits needed to encode one local basis state, excluding padding."
function encoding_bits end

Base.:(==)(a::AbstractSite, b::AbstractSite) = typeof(a) == typeof(b) && name(a) == name(b)
Base.hash(s::AbstractSite, h::UInt) = hash(name(s), hash(typeof(s), h))

# --- FermionSite{N} ---

"""
    FermionSite{N}(name::Symbol)

A site with `N` fermionic modes labelled `1:N`, such as the spin-orbitals
of a shell. A positive `Int` mode count gives `2^N` local states encoded
in `N` bits. Use `c` and `cdag` for annihilation and creation.

```julia
s = FermionSite{2}(:imp)   # 2-mode (↑,↓) fermion site; local_dim(s) == 4
```
"""
struct FermionSite{N} <: AbstractSite
    name::Symbol
    function FermionSite{N}(name::Symbol) where {N}
        N isa Int && N >= 1 || throw(ArgumentError("FermionSite requires a positive Int mode count"))
        return new{N}(name)
    end
end

name(s::FermionSite) = s.name
local_dim(::FermionSite{N}) where {N} = N < 63 ? (Int(1) << N) : (BigInt(1) << N)
statistics(::FermionSite) = Fermionic()
encoding_bits(::FermionSite{N}) where {N} = N

mode_labels(::FermionSite{N}) where {N} = 1:N
mode_labels_canonical(::FermionSite{N}) where {N} = ((i,) for i in 1:N)

function normalize_label(::FermionSite{N}, i::Integer) where {N}
    1 <= i <= N || throw(ArgumentError(
        "mode $i out of range for FermionSite{$N}: valid labels are 1:$N"))
    return (Int(i),)
end
normalize_label(s::FermionSite, i::Tuple{Integer}) = normalize_label(s, i[1])

# --- BosonSite{Nmax} ---
# One bosonic mode per site, occupation 0..Nmax.

"""
    BosonSite{Nmax}(name::Symbol)

A single bosonic mode with occupations `0:Nmax`. The cutoff must be an
`Int` in `1:2^62-1`. Use `b`, `bdag` and `n_b` for its operators.

```julia
s = BosonSite{5}(:ph)   # phonon mode with up to 5 quanta; local_dim(s) == 6
```
"""
struct BosonSite{Nmax} <: AbstractSite
    name::Symbol
    function BosonSite{Nmax}(name::Symbol) where {Nmax}
        Nmax isa Int && 1 <= Nmax <= _MAX_SITE_OCCUPATION ||
            throw(ArgumentError("BosonSite requires an Int cutoff in 1:$_MAX_SITE_OCCUPATION"))
        return new{Nmax}(name)
    end
end

name(s::BosonSite) = s.name
local_dim(::BosonSite{Nmax}) where {Nmax} = Nmax + 1
statistics(::BosonSite) = Bosonic()
encoding_bits(::BosonSite{Nmax}) where {Nmax} = ndigits(Nmax; base=2)

mode_labels(::BosonSite) = ((),)
mode_labels_canonical(::BosonSite) = ((),)

normalize_label(::BosonSite) = ()
normalize_label(::BosonSite, ::Tuple{}) = ()

# --- SpinSite{S} ---
# Spin-S, local dim 2S+1, labeled by mz ∈ -S:1:S.

"""
    SpinSite{S}(name::Symbol)

A site with `2S + 1` spin projections `-S:1:S`. Specify a positive integer
or half-integer spin as `Int` or `Rational{Int}`, with `2S < 2^62`.

```julia
s = SpinSite{1//2}(:q)   # spin-½ site; local_dim(s) == 2
```
"""
struct SpinSite{S} <: AbstractSite
    name::Symbol
    function SpinSite{S}(name::Symbol) where {S}
        # Bound S before doubling so invalid large inputs cannot overflow.
        S isa Union{Int,Rational{Int}} && 0 < S <= _MAX_SITE_OCCUPATION // 2 &&
            denominator(S) in (1, 2) || throw(ArgumentError(
                "SpinSite requires positive integer or half-integer spin with 2S ≤ $_MAX_SITE_OCCUPATION"))
        return new{isinteger(S) ? Int(S) : S}(name)
    end
end

name(s::SpinSite) = s.name
local_dim(::SpinSite{S}) where {S} = Int(2S + 1)
statistics(::SpinSite) = Bosonic()
encoding_bits(::SpinSite{S}) where {S} = ndigits(Int(2S); base=2)

# mode_labels iterates mz from -S to +S in steps of 1
mode_labels(::SpinSite{S}) where {S} = (-S):1:S
mode_labels_canonical(s::SpinSite) = ((Rational{Int}(mz),) for mz in mode_labels(s))

normalize_label(s::SpinSite{S}, mz) where {S} = (_canonical_mz(S, mz),)
normalize_label(s::SpinSite, mz::Tuple) = normalize_label(s, only(mz))

# Canonical mz: a Rational that fits the spin S allowed values
function _canonical_mz(S, mz)
    canonical = Rational{Int}(mz)
    -S <= canonical <= S || throw(ArgumentError("mz=$mz outside allowed range -$S:$S"))
    # Half-integer S allows half-integer mz; integer S allows integer mz.
    isinteger(S - canonical) || throw(
        ArgumentError("mz=$mz incompatible with spin S=$S (step must be integer)")
    )
    return canonical
end

# --- Display ---

Base.show(io::IO, s::FermionSite{N}) where {N} = print(io, "FermionSite{$N}(:", s.name, ")")
Base.show(io::IO, s::BosonSite{Nmax}) where {Nmax} = print(io, "BosonSite{$Nmax}(:", s.name, ")")
Base.show(io::IO, s::SpinSite{S}) where {S} = print(io, "SpinSite{$S}(:", s.name, ")")
