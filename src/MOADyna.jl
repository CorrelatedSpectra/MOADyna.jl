"""
    MOADyna — Many-body Operators, Algebra, and Dynamics

Build and solve interacting fermion, boson and spin models in Julia.
MOADyna combines symbolic operators, exact diagonalization, Green functions
and multiplet spectroscopy.

# Quick start

Compute the two lowest energies of a half-filled, four-site Hubbard chain
with open boundaries. Each site has a single orbital with two spin modes.

```julia
using MOADyna

sites = [FermionSite{2}(Symbol(:s, i)) for i in 1:4]
hilbert = Hilbert(s.name => s for s in sites)
t, U = 1.0, 4.0
hop = sum(cdag(sites[i], σ) * c(sites[i+1], σ) for i in 1:3, σ in 1:2)
H = -t * (hop + hop') + U * sum(n(s, 1) * n(s, 2) for s in sites)

# Four particles with equal numbers of up and down spins.
weights = repeat([1, -1], 4)
b = basis(hilbert, n_fermion(hilbert) == 4,
          WeightedParticleCount(sites, weights) == 0)
sys = eigen(H, b; n = 2)
sys.values
```

By default, `eigen` assembles a sparse Hamiltonian. To reuse a compiled
operator, call `plan = compile(H, b)` followed by `assemble(plan, b)` or
`matrixfree(plan, b)`. For a matrix-free eigensolve, pass
`backend=:matrixfree` to `eigen`.

# Submodules

- [`MOADyna.Units`](@ref) provides `convert_energy`, the Boltzmann constant
  `MOADyna.Units.kB_eV` in eV/K and `MOADyna.Units.bohr_angstrom` in Å.
- [`MOADyna.Algebra`](@ref) defines sites, operators, symmetries and basis rotations.
- [`MOADyna.PointGroups`](@ref) provides character tables, projectors and crystal-field expansions.
- [`MOADyna.TightBinding`](@ref) reads Wannier90 models and builds bands and finite clusters.
- [`MOADyna.Bases`](@ref) constructs sectors and provides `assemble`, `matrixfree` and `embed`.
- [`MOADyna.Shells`](@ref) builds multiplet Hamiltonians and transition operators.
- [`MOADyna.QuantyIO`](@ref) reads operator, wavefunction and eigenvalue files.
- [`MOADyna.ED`](@ref) solves eigenproblems on fixed and adaptively selected bases.
- [`MOADyna.Responses`](@ref) computes dynamical correlators and single-particle Green functions.
- [`MOADyna.Spectroscopy`](@ref) calculates XAS, RIXS, fluorescence yield and response spectra.
- [`MOADyna.Diagnostics`](@ref) analyzes expectation values, configurations and symmetry labels.
- [`MOADyna.AtomicParameters`](@ref) supplies atomic interaction and spin-orbit parameters.
- `MOADyna.Gradients` provides zero-temperature XAS derivatives and fitting through its own namespace.
"""
module MOADyna

include("units/Units.jl")
include("algebra/Algebra.jl")
include("pointgroups/PointGroups.jl")
include("tightbinding/TightBinding.jl")
include("bases/Bases.jl")
include("shells/Shells.jl")
include("quantyio/QuantyIO.jl")
include("ed/ED.jl")
include("responses/Responses.jl")
include("spectroscopy/Spectroscopy.jl")
include("diagnostics/Diagnostics.jl")
include("atomic_parameters/AtomicParameters.jl")
include("gradients/Gradients.jl")

using .Units
using .Algebra
using .PointGroups
using .TightBinding: TightBindingModel, hopping, bloch_hamiltonian, bloch_hamiltonian!,
                     KPath, BandStructure, kpath, bandstructure, FiniteCluster, finite_cluster,
                     cluster_sites, cluster_orbitals, supercell, ligand_basis,
                     read_wannier90, read_wannier_path, read_wannier_bands
using .Bases
using .Shells
using .QuantyIO: read_quanty_operator, read_quanty_operators, read_quanty_wavefunction,
                 read_quanty_wavefunctions, read_quanty_eigenvalues
using .ED
using .Responses
using .Spectroscopy
using .Diagnostics
using .AtomicParameters

import LinearAlgebra: eigen
export eigen

# --- Re-export the user-facing surface ---

# From Algebra
export Statistics, Fermionic, Bosonic, statistics
export AbstractSite, FermionSite, BosonSite, SpinSite
export local_dim, mode_labels, mode_labels_canonical, normalize_label
export encoding_bits
export Hilbert, ⊗
export LadderKind, OperatorTerm, OperatorSum
export c, cdag, b, bdag, n, n_b
export Sx, Sy, Sz, Splus, Sminus, S
export chop, add_hc
export rotate
export onebody
export save_operator, load_operator
export QuantumNumber, QN, ParticleCount, TotalSz, WeightedParticleCount
export n_fermion, n_boson, Sz_total
export Restriction
export density_density, kanamori, Ssqr

# From TightBinding
export TightBindingModel, hopping, bloch_hamiltonian, bloch_hamiltonian!
export KPath, BandStructure, kpath, bandstructure
export FiniteCluster, finite_cluster, cluster_sites, cluster_orbitals, supercell
export ligand_basis
export read_wannier90
export read_wannier_path, read_wannier_bands

# From Bases
export AbstractBasis, EagerBasis, basis
export get_state, get_index, basis_id
export apply_restriction!
export CompiledHamiltonian
export compile, assemble
export MatrixFreeOperator, matrixfree
export embed
export SelectionConvergenceError  # Shared by ED.selected_eigen and Responses.selected_response.

# From Shells
export ShellModel, ell_of, range_of, site_of
export nshells, total
export Lz, Lplus, Lminus, Lx, Ly, Lsqr
export Jx, Jy, Jz, Jplus, Jminus, Jsqr
export LS
export onsite_energies, Akm, hop, dipole, coulomb
export multipole, quadrupole_transition, quadrupole
export nixs, radial_integral
export spin_dipole_T
export to_real, to_jlmj, lift_spin

# From QuantyIO
export read_quanty_operator, read_quanty_operators
export read_quanty_wavefunction, read_quanty_wavefunctions, read_quanty_eigenvalues

# From ED
export Eigenstates
export ConvergenceError, max_normres
export selected_eigen, SelectedEigen
export save_eigensystem, load_eigensystem

# From Responses
export AbstractResponse
export LanczosResponse, PoleResponse, GridResponse, GreensFunction
export correlator, to_pole, to_grid
export selected_response, SelectedResponse, resolvent
export save_response, load_response

# From Spectroscopy
export SpectraTensor
export xas, rixs, fluorescence_yield
export optical_conductivity, dynamical_structure_factor, kubo_response
export polarise, poles, re_broaden, re_broaden_table, find_chunk
export average, weighted_sum, restrict_to_window, plot_range
export save_spectra, load_spectra

# From PointGroups
export GroupElement, IRrep, PointGroup
export pointgroup
export subduce, project, wignerd
export expand_clm, expand_clm_central, nparams
export classify_subspace, classify_state
export has_reference_labels, reference_label_groups
export character_table, print_character_table, character_table_compare

# From Diagnostics
export expectation_table, configuration_weights

# From AtomicParameters
export atomic_parameters, radial_wavefunction, covered_elements, covered_configurations

# From Units
export convert_energy

include("precompile_workload.jl")

end # module
