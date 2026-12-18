"""
    MOADyna.Diagnostics

Inspect eigenstates with `expectation_table`, `configuration_weights` and
the many-body method of `classify_state`.
"""
module Diagnostics

using ..Algebra: OperatorSum
using ..Bases: AbstractBasis, basis_id, matrixfree, encoding, ModeEntry, get_bit, get_index
using ..ED: Eigenstates, SelectedEigen
using ..Shells: ShellModel
using LinearAlgebra: dot, norm, det

function _eigenpairs(sys, basis)
    if sys isa Union{Eigenstates,SelectedEigen}
        basis_id(sys.basis) == basis_id(basis) ||
            throw(ArgumentError("The supplied basis differs from the eigenstates' basis."))
        sys = sys.eigen
    end
    size(sys.vectors) == (length(basis), length(sys.values)) ||
        throw(DimensionMismatch("Expected one eigenvector per eigenvalue in the supplied basis."))
    return sys
end

function _shell_entries(basis, m, shell)
    haskey(m.sites, shell) || throw(ArgumentError("Shell :$shell is absent from the model."))
    haskey(basis.hilbert, shell) && basis.hilbert[shell] == m.sites[shell] ||
        throw(ArgumentError("Shell :$shell is missing or incompatible with the supplied basis."))
    enc = encoding(basis)
    return [enc.entries[(shell, (i,))] for i in 1:length(m.ranges[shell])]
end

include("expectation_table.jl")
include("configuration_weights.jl")
include("classify_state_fock.jl")

export expectation_table, configuration_weights

end # module
