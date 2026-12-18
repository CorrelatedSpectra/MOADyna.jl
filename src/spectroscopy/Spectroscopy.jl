"""
    MOADyna.Spectroscopy

Calculate X-ray absorption (`xas`), resonant inelastic scattering (`rixs`),
`fluorescence_yield`, `optical_conductivity`, `dynamical_structure_factor`
and the retarded `kubo_response`. Results are [`SpectraTensor`](@ref) objects.

MOADyna re-exports all six functions and `SpectraTensor`, along with
`polarise`, `find_chunk`, `poles`, `re_broaden`, `re_broaden_table`, `average`,
`weighted_sum`, `restrict_to_window`, `plot_range`, `save_spectra` and
`load_spectra`. Access the shared defaults as `MOADyna.Spectroscopy.DEFAULTS`.

For iterative solves, `threaded=:auto` chooses parallel sparse products and
block reorthogonalization according to workload and preserves the setting
of matrix-free actions. Use `true` or `false` to override this choice.
Julia thread counts and BLAS settings are independent.
"""
module Spectroscopy

using LinearAlgebra
using Base: @kwdef
using Dates
using Printf
using HDF5

using ..Algebra: OperatorSum
using ..Bases: AbstractBasis, basis_id, basis, assemble, matrixfree, MatrixFreeOperator
using ..Bases: _build_action, _transition_action, _prepare_action, _restriction_list
using ..Bases: _validate_threading, _validate_action_basis
using ..ED: Eigenstates
import ..Responses
import ..Responses: _build_T_K, _block_resolvent_action, block_lanczos, cf_block

include("types.jl")
include("defaults.jl")
include("kwarg_aliases.jl")
include("pretty_step.jl")
include("transitions.jl")
include("thermal.jl")
include("xas.jl")
include("rixs.jl")
include("fluorescence_yield.jl")
include("conductivity.jl")
include("structure_factor.jl")
include("kubo.jl")
include("polarise.jl")
include("algebra.jl")
include("broadening.jl")
include("workflow.jl")
include("io.jl")

export SpectraTensor
export DEFAULTS
export xas, rixs, fluorescence_yield
export optical_conductivity, dynamical_structure_factor, kubo_response
export find_chunk
export poles, re_broaden, re_broaden_table, polarise
export average, weighted_sum, restrict_to_window, plot_range
export save_spectra, load_spectra

end # module
