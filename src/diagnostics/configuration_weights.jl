"""
    configuration_weights(psi, basis, m; group_by)
    configuration_weights(states, m; state=1, group_by)

Sum the weights `|ψᵢ|²` of determinants with the same occupations on the
shells listed in `group_by`, a nonempty tuple of shell names. Return
`occupations => weight` pairs in descending order of weight.

For an `Eigenstates` or `SelectedEigen` result, `state` selects an eigenvector
by its one-based column index.

# Example
```julia
m   = ShellModel([:Ni_3d, :L_3d])
bas = basis(m, n_fermion(m.hilbert) == 18)
sys = eigen(H, bas; n = 1)
ψ   = sys.vectors[:, 1]
configuration_weights(ψ, bas, m; group_by = (:Ni_3d, :L_3d))
# e.g. [(Ni_3d=8, L_3d=10) => 0.93, (Ni_3d=9, L_3d=9) => 0.06, ...]
```
"""
configuration_weights(sys::Union{Eigenstates,SelectedEigen}, m::ShellModel; kwargs...) =
    configuration_weights(sys, sys.basis, m; kwargs...)

function configuration_weights(sys::Union{Eigenstates,SelectedEigen}, basis::AbstractBasis,
                               m::ShellModel; state::Int=1, group_by)
    E = _eigenpairs(sys, basis)
    return configuration_weights(view(E.vectors, :, state), basis, m; group_by)
end

function configuration_weights(psi::AbstractVector,
                               basis::AbstractBasis,
                               m::ShellModel;
                               group_by::Tuple{Vararg{Symbol}})
    isempty(group_by) &&
        throw(ArgumentError("configuration_weights: group_by must not be empty"))
    length(psi) == length(basis) ||
        throw(DimensionMismatch(
            "configuration_weights: length(psi) = $(length(psi)) != length(basis) = $(length(basis))"))
    shell_entries = [_shell_entries(basis, m, s) for s in group_by]

    # Bucket dict: NamedTuple → Float64.
    NT = NamedTuple{group_by, NTuple{length(group_by), Int}}
    buckets = Dict{NT, Float64}()
    n_states = length(basis)

    occ_buf = Vector{Int}(undef, length(group_by))
    @inbounds for i in 1:n_states
        weight = abs2(ComplexF64(psi[i]))
        weight == 0.0 && continue
        off = (i - 1) * basis.nwords + 1
        for k in eachindex(shell_entries)
            occ_buf[k] = _count_shell_occupation(basis.states, off, shell_entries[k])
        end
        key = NT(Tuple(occ_buf))
        buckets[key] = get(buckets, key, 0.0) + weight
    end

    pairs = collect(buckets)
    sort!(pairs; by = p -> p.second, rev = true)
    return pairs
end

# Sum the bit values across every mode of one shell.
@inline function _count_shell_occupation(states::AbstractVector{UInt64},
                                         off::Int,
                                         entries::Vector{ModeEntry})
    c = 0
    @inbounds for e in entries
        c += get_bit(states, off, e.word_idx, e.bit_offset)
    end
    return c
end
