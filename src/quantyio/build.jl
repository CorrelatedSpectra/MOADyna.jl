"""
    build_operator(parsed::ParsedOperator, hilbert::Hilbert, mode_map) -> OperatorSum

Build a fermionic operator, preserving the order of factors in each term.
The function or dictionary `mode_map` maps each zero-based file index to a
distinct `(site_name, label)` in `hilbert`.
"""
function build_operator(parsed::ParsedOperator, hilbert::Hilbert, mode_map)
    parsed.nboson == 0 || throw(ArgumentError("Bosonic operator dumps are unsupported."))
    T = any(t -> !isreal(t.coefficient), parsed.terms) ? ComplexF64 : Float64
    out = zero(OperatorSum{T})
    modes = _fermion_modes(hilbert, mode_map, (i for t in parsed.terms for i in t.indices))
    for term in parsed.terms
        Algebra._add_inplace!(out, _build_term(term, hilbert, modes, T))
    end
    return out
end

function _build_term(term::ParsedTerm, hilbert::Hilbert, modes, ::Type{T}) where {T}
    op = nothing
    for (kind, i) in zip(term.kinds, term.indices)
        name, label = modes[i]
        site = hilbert[name]
        single = if kind === :cdag
            cdag(site, label)
        elseif kind === :c
            c(site, label)
        else
            throw(ArgumentError("Unsupported ladder operator $kind."))
        end
        op = op === nothing ? single : op * single
    end
    # An empty chain is the identity.
    return T(term.coefficient) * (op === nothing ? one(OperatorSum{T}) : op)
end

function _fermion_modes(hilbert, mode_map, indices)
    modes = Dict{Int,Tuple{Symbol,Tuple{Int}}}()
    for i in indices
        haskey(modes, i) && continue
        if mode_map isa AbstractDict && !haskey(mode_map, i)
            throw(ArgumentError("mode_map is missing mode $i."))
        end
        name, label = mode_map isa AbstractDict ? mode_map[i] : mode_map(i)
        name isa Symbol && haskey(hilbert, name) && hilbert[name] isa FermionSite || throw(ArgumentError(
            "mode_map maps mode $i to :$name, which is not a fermionic site in this Hilbert space."))
        site = hilbert[name]
        applicable(normalize_label, site, label) || throw(ArgumentError(
            "Invalid label $label for mode $i on :$name."))
        modes[i] = (name, normalize_label(site, label))
    end
    allunique(values(modes)) || throw(ArgumentError("mode_map must be one-to-one."))
    return modes
end
