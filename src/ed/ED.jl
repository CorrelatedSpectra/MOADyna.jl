"""
    MOADyna.ED

Exact diagonalization of Hermitian many-body Hamiltonians with dense,
sparse and matrix-free solvers. The package extends `LinearAlgebra.eigen`
and re-exports it from `MOADyna`.
"""
module ED

using LinearAlgebra
using SparseArrays
using Random: MersenneTwister, AbstractRNG, randn!
using KrylovKit
using HDF5

using ..Algebra: OperatorSum, Hilbert
using ..Shells: ShellModel
using ..Bases: EagerBasis, assemble
using ..Bases: MatrixFreeOperator, _build_action, _validate_action_basis
using ..Bases: _prepare_action, _validate_threading
using ..Bases: matrixfree, _selected_basis, _external_action, _rebind_action, _embed_block, _CandidateLimit
using ..Bases: SelectionConvergenceError, _enrichment_rows
using ..Bases: basis, _restriction_list, _sample_basis, EncodingMap, _same_encoding

include("errors.jl")
include("validation.jl")
include("utils.jl")
include("krylov.jl")
include("eigen.jl")
include("selection.jl")
include("workflow.jl")
include("eigensystem_io.jl")

export ConvergenceError, max_normres
export selected_eigen, SelectedEigen, SelectionConvergenceError
export Eigenstates
export save_eigensystem, load_eigensystem

end # module
