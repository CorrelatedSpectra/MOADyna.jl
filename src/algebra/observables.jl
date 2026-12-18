"""
    QuantumNumber

An additive label diagonal in the occupation basis. Comparing a label to
a value gives a [`Restriction`](@ref) for basis construction. The label
is conserved when its operator commutes with the Hamiltonian.

Use [`ParticleCount`](@ref), [`TotalSz`](@ref) or [`WeightedParticleCount`](@ref)
to select occupations, spin projections or weighted occupations. `QN` is
an alias for `QuantumNumber`.
"""
abstract type QuantumNumber end

function _quantity_sites(sites, kind)
    selected = collect(AbstractSite, sites)
    all(s -> s isa kind, selected) || throw(ArgumentError("expected $kind sites"))
    allunique(name(s) for s in selected) || throw(ArgumentError("site names must be distinct"))
    return selected
end

"Short alias for [`QuantumNumber`](@ref)."
const QN = QuantumNumber

# --- ParticleCount ---

"""
    ParticleCount{Stat}(sites)

Count particles on the specified sites. Use [`n_fermion`](@ref) or
[`n_boson`](@ref) to construct a count with the corresponding statistics.

```julia
n_fermion(hilbert) == 8          # exact sector
n_boson([boson_site]) ∈ 0:4      # bounded sector
```
"""
struct ParticleCount{Stat<:Statistics} <: QuantumNumber
    sites::Vector{AbstractSite}
    function ParticleCount{Stat}(sites) where {Stat<:Statistics}
        Stat in (Fermionic, Bosonic) || throw(ArgumentError("choose Fermionic or Bosonic statistics"))
        return new{Stat}(_quantity_sites(sites, Stat === Fermionic ? FermionSite : BosonSite))
    end
end

# --- TotalSz ---

"""
    TotalSz(sites)

Sum the z components of the specified `SpinSite`s. For fermionic modes use
`WeightedParticleCount` with explicit spin weights.
"""
struct TotalSz <: QuantumNumber
    sites::Vector{AbstractSite}
    function TotalSz(sites)
        return new(_quantity_sites(sites, SpinSite))
    end
end

# --- WeightedParticleCount ---

"""
    WeightedParticleCount(sites, weights)

Sum ``Σᵢ wᵢ nᵢ`` over fermionic modes in site order. Supply one `Int` or
`Rational{Int}` weight per mode. The smallest and largest sums must fit in
`Int` after scaling by the common denominator.

For two sites with modes ordered as spin down, spin up, use
`WeightedParticleCount([s1, s2], [-1//2, 1//2, -1//2, 1//2])` for total spin
projection.
"""
struct WeightedParticleCount{W<:Union{Int, Rational{Int}}} <: QuantumNumber
    sites::Vector{AbstractSite}
    weights::Vector{W}

    function WeightedParticleCount{W}(sites, weights::AbstractVector{W}) where {W<:Union{Int, Rational{Int}}}
        collected_sites = _quantity_sites(sites, FermionSite)
        isempty(collected_sites) && throw(ArgumentError("WeightedParticleCount requires at least one site"))
        all(isfinite, weights) || throw(ArgumentError("weights must be finite"))
        nmodes = mapreduce(_n_modes, Base.checked_add, collected_sites; init=0)
        length(weights) == nmodes || throw(ArgumentError(
            "WeightedParticleCount: weights length $(length(weights)) does not " *
            "match total mode count $nmodes across $(length(collected_sites)) site(s)."))
        q = new{W}(collected_sites, collect(W, weights))
        _extrema(q)  # Validate scaled sums even for a single target sector.
        return q
    end
end

WeightedParticleCount(sites, weights::AbstractVector{W}) where {W<:Union{Int,Rational{Int}}} =
    WeightedParticleCount{W}(sites, weights)
WeightedParticleCount(::Any, ::AbstractVector{<:AbstractFloat}) =
    throw(ArgumentError("Use exact Int or Rational{Int} weights, such as 1//2 for spin up"))

_n_modes(s::FermionSite{N}) where {N} = N

# --- Convenience constructors over a Hilbert ---

"""
    n_fermion(hilbert) -> ParticleCount{Fermionic}
    n_fermion(sites)   -> ParticleCount{Fermionic}

Count fermions on all fermionic sites in a Hilbert space or on the given sites.
"""
n_fermion(h::Hilbert) = ParticleCount{Fermionic}(s for s in values(h) if s isa FermionSite)
n_fermion(sites::AbstractVector{<:AbstractSite}) = ParticleCount{Fermionic}(sites)

"""
    n_boson(hilbert) -> ParticleCount{Bosonic}
    n_boson(sites)   -> ParticleCount{Bosonic}

Count bosons on all `BosonSite`s in a Hilbert space or on the given sites.
Spin sites are excluded.
"""
n_boson(h::Hilbert) = ParticleCount{Bosonic}(s for s in values(h) if s isa BosonSite)
n_boson(sites::AbstractVector{<:AbstractSite}) = ParticleCount{Bosonic}(sites)

"""
    Sz_total(hilbert) -> TotalSz
    Sz_total(sites)   -> TotalSz

Sum the z components of all `SpinSite`s in a Hilbert space or a vector of
spin sites. For fermions, assign spin weights using `WeightedParticleCount`.
"""
Sz_total(h::Hilbert) = TotalSz(s for s in values(h) if s isa SpinSite)
Sz_total(sites::AbstractVector{<:AbstractSite}) = TotalSz(sites)
Sz_total(::FermionSite, args...) = throw(ArgumentError(
    "Sz_total requires SpinSites. Use WeightedParticleCount with explicit ±1//2 weights for fermions."))

# --- Composition: ParticleCount + ParticleCount ---

"""
    +(q₁::ParticleCount, q₂::ParticleCount)

Compose two same-statistics particle counts on (possibly disjoint) site
lists into one ParticleCount over the union.
"""
function Base.:+(q₁::ParticleCount{Stat}, q₂::ParticleCount{Stat}) where {Stat}
    return ParticleCount{Stat}(unique(vcat(q₁.sites, q₂.sites)))
end

# Composition for TotalSz
Base.:+(q₁::TotalSz, q₂::TotalSz) = TotalSz(unique(vcat(q₁.sites, q₂.sites)))

function Base.:+(q₁::WeightedParticleCount, q₂::WeightedParticleCount)
    return WeightedParticleCount(vcat(q₁.sites, q₂.sites), vcat(q₁.weights, q₂.weights))
end

# =====================================================================
# Restriction
# =====================================================================

"""
    Restriction(quantity, bounds)

Constrain a quantum number using integer or rational bounds. One-sided
comparisons clip to the attainable interval and round inward on the exact
quantum-number grid. For example, if the weights are ±1//2, a cutoff of
`q <= 1//3` selects the same states as `q <= 0`.

Explicit ranges must use the grid spacing (one for particle counts, one half
for spin, or the reciprocal of the common denominator for weighted counts).
Spin ranges also allow steps of one, provided the spin projections have the
specified integer or half-integer parity.

Construct via comparison operators on a QuantumNumber:

    n_fermion(hilbert) == 8
    n_fermion(d_sites) ∈ 6:8
    Sz_total(hilbert) == 0
"""
struct Restriction{Q<:QuantumNumber, B<:AbstractRange}
    quantity::Q
    bounds::B

    function Restriction(q::Q, r::AbstractRange) where {Q<:QuantumNumber}
        bounds = _restriction_bounds(q, r)
        return new{Q,typeof(bounds)}(q, bounds)
    end
end

const _ExactBound = Union{Integer,Rational{<:Integer}}
_bound_error() = throw(ArgumentError("Quantum number bounds must be finite integers or rationals"))

Base.in(q::QuantumNumber, r::AbstractRange) = Restriction(q, r)
Base.:(==)(q::QuantumNumber, n::_ExactBound) = isfinite(n) ? Restriction(q, n:n) : _bound_error()
Base.:(==)(::QuantumNumber, ::AbstractFloat) = _bound_error()
Base.:(==)(n::Real, q::QuantumNumber) = q == n

# Scale of the integer grid used to compile each quantity.
_bound_scale(::ParticleCount) = 1
_bound_scale(::TotalSz) = 2
_bound_scale(q::WeightedParticleCount) = mapreduce(denominator, lcm, q.weights; init=1)

function _restriction_bounds(q, r)
    eltype(r) <: _ExactBound && isfinite(first(r)) && isfinite(last(r)) || _bound_error()
    isempty(r) && return 1:0
    scale = _bound_scale(q)
    unit_spin = q isa TotalSz && step(r) == 1
    if first(r) != last(r) && !unit_spin && step(r) != 1 // scale
        throw(ArgumentError("A restriction cannot skip quantum numbers (step $(step(r)))"))
    end
    # A progression offset from the grid contains no allowed values.
    iszero(rem(scale, denominator(first(r)))) || return 1:0
    q isa ParticleCount && eltype(r) === Int && return r

    # Clip before scaling and shifting spin projections to encoded occupations.
    lo, hi = _extrema(q)
    unit_spin && denominator(first(r)) != denominator(hi) && return 1:0
    lo <= first(r) && last(r) <= hi && return r
    a = first(r) < lo ? lo : first(r)
    b = last(r) > hi ? hi : last(r)
    return a > b ? (1:0) : (widen(a):step(r):widen(b))
end

_extrema(q::ParticleCount{Fermionic}) = (0, mapreduce(_n_modes, Base.checked_add, q.sites; init=0))
_extrema(q::ParticleCount{Bosonic}) = (0, mapreduce(s -> local_dim(s)-1, Base.checked_add, q.sites; init=0))

function _extrema(q::TotalSz)
    total = mapreduce(s -> local_dim(s)-1, Base.checked_add, q.sites; init=0) // 2
    return -total, total
end

function _extrema(q::WeightedParticleCount)
    scale = _bound_scale(q)
    lo = hi = 0
    for w in q.weights
        weight = Base.checked_mul(numerator(w), scale ÷ denominator(w))
        lo = Base.checked_add(lo, min(weight, 0))
        hi = Base.checked_add(hi, max(weight, 0))
    end
    return lo // scale, hi // scale
end

function _interval(q, lo, hi)
    lo > hi && return Restriction(q, 1:0)
    scale = _bound_scale(q)
    # Both the scaled cutoffs and the span of a rational range can exceed Int.
    a = cld(widemul(numerator(lo), scale), denominator(lo))
    b = fld(widemul(numerator(hi), scale), denominator(hi))
    return Restriction(q, scale == 1 ? (Int(a):Int(b)) : (a//scale : 1//scale : b//scale))
end

function Base.:(<=)(q::QuantumNumber, n::_ExactBound)
    isfinite(n) || _bound_error()
    lo, hi = _extrema(q)
    return _interval(q, lo, n < hi ? n : hi)
end

function Base.:(>=)(q::QuantumNumber, n::_ExactBound)
    isfinite(n) || _bound_error()
    lo, hi = _extrema(q)
    return _interval(q, n > lo ? n : lo, hi)
end

Base.:(<=)(::QuantumNumber, ::AbstractFloat) = _bound_error()
Base.:(>=)(::QuantumNumber, ::AbstractFloat) = _bound_error()
Base.:(<=)(n::Real, q::QuantumNumber) = q >= n
Base.:(>=)(n::Real, q::QuantumNumber) = q <= n

# --- Display ---

Base.show(io::IO, q::ParticleCount{Fermionic}) =
    print(io, "n_fermion[", join((name(s) for s in q.sites), ", "), "]")
Base.show(io::IO, q::ParticleCount{Bosonic}) =
    print(io, "n_boson[", join((name(s) for s in q.sites), ", "), "]")
Base.show(io::IO, q::TotalSz) =
    print(io, "Sz_total[", join((name(s) for s in q.sites), ", "), "]")
Base.show(io::IO, q::WeightedParticleCount) =
    print(io, "WeightedParticleCount[", join((name(s) for s in q.sites), ", "),
              "; weights=", q.weights, "]")
Base.show(io::IO, r::Restriction) =
    print(io, r.quantity, " ∈ ", r.bounds)
