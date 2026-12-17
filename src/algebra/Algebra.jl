"""
    MOADyna.Algebra

Symbolic operators, local Hilbert spaces and occupation constraints for
fermions, bosons and spins. The public names are available through
`using MOADyna`.
"""
module Algebra

using DataStructures: OrderedDict
using HDF5
import LinearAlgebra
using LinearAlgebra: I, opnorm, ishermitian, Hermitian
using SparseArrays: SparseMatrixCSC, nzrange, nonzeros, rowvals, nnz

include("sites.jl")
include("hilbert.jl")
include("operators.jl")
include("operator_sum.jl")
include("canonicalize.jl")
include("spin_expansion.jl")
include("arithmetic.jl")
include("onebody.jl")
include("observables.jl")
include("interactions.jl")
include("rotate.jl")
include("operator_io.jl")

# Statistics
export Statistics, Fermionic, Bosonic, statistics

# Sites
export AbstractSite, FermionSite, BosonSite, SpinSite
export local_dim, mode_labels, mode_labels_canonical, normalize_label
export encoding_bits

# Hilbert space (the type)
export Hilbert, ⊗

# Operators / OperatorSum
export LadderKind, OperatorTerm, OperatorSum
export c, cdag, b, bdag, n, n_b
export Sx, Sy, Sz, Splus, Sminus, S
export chop, add_hc
export rotate
export onebody
export save_operator, load_operator

# Multi-orbital interaction primitives (FermionSite + orbital-pair list)
export density_density, kanamori, Ssqr

# Observables / Restrictions
export QuantumNumber, QN, ParticleCount, TotalSz, WeightedParticleCount
export n_fermion, n_boson, Sz_total
export Restriction

end # module
