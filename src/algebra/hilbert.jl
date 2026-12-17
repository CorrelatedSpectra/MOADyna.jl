# =====================================================================
# Hilbert — collection of named sites
# =====================================================================

"""
    Hilbert(pairs...)

An ordered collection of sites. Each key must be a unique `Symbol` matching
the corresponding site's name.

# Examples

    Hilbert(:s1 => FermionSite{2}(:s1), :s2 => FermionSite{2}(:s2))

    sites = [FermionSite{2}(Symbol("s\$i")) for i = 1:8]
    Hilbert(s.name => s for s in sites)
"""
struct Hilbert
    sites::OrderedDict{Symbol, AbstractSite}

    function Hilbert(itr)
        sites = OrderedDict{Symbol, AbstractSite}()
        for (key, site) in itr
            key === name(site) || throw(ArgumentError("Hilbert key :$key must match site :$(name(site))"))
            haskey(sites, key) && throw(ArgumentError("duplicate Hilbert site :$key"))
            sites[key] = site
        end
        return new(sites)
    end
end

# Construction from pairs / iterables of pairs
Hilbert(pairs::Pair{Symbol, <:AbstractSite}...) = Hilbert(pairs)

# --- Accessors ---

Base.getindex(h::Hilbert, k::Symbol) = h.sites[k]
Base.haskey(h::Hilbert, k::Symbol) = haskey(h.sites, k)
Base.keys(h::Hilbert) = keys(h.sites)
Base.values(h::Hilbert) = values(h.sites)
Base.pairs(h::Hilbert) = pairs(h.sites)
Base.length(h::Hilbert) = length(h.sites)
Base.iterate(h::Hilbert, args...) = iterate(h.sites, args...)

"Form the tensor product of two Hilbert spaces with disjoint names, preserving site order."
⊗(h₁::Hilbert, h₂::Hilbert) = Hilbert(Iterators.flatten((h₁, h₂)))

# --- Display ---

function Base.show(io::IO, h::Hilbert)
    print(io, "Hilbert(")
    first = true
    for (k, v) in h.sites
        first || print(io, ", ")
        print(io, ":", k, " => ", v)
        first = false
    end
    print(io, ")")
end
