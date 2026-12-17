"""
    MOADyna.Gradients

Zero-temperature response derivatives for Hamiltonians built from fixed
operators and parameter-dependent coefficients. Supports ground-state
derivatives, complex XAS tensors, spectral moments and least-squares fitting.
"""
module Gradients

using LinearAlgebra
using KrylovKit: linsolve
using ..Bases: MatrixFreeOperator, _linear_combination, _validate_action_basis, basis_id
using ..PointGroups: classify_state

include("affine.jl")
include("groundstate.jl")
include("xas_grad.jl")
include("clusters.jl")

export AbstractCoefficientMap, AffineMap, coeffs, coeff_jacobian
export AffineModel, hamiltonian, dhamiltonian, n_params, n_terms
export zsa_onsite
export groundstate, grad_E0, sternheimer_dψ0
export response_C, response_jvp
export xas_response_C, xas_response_jvp
export GroundState, SectorReport, GroundStateReport
export groundstate_manifold, manifold_gate, lowlying_spectrum, classify_groundstate
export XASGradientModel, spectrum, spectrum_and_jvp, jacobian, spectrum_with_pullback
export SpectralCluster, FrozenWindow, freeze_windows, spectral_clusters, spectral_clusters_jvp
export fit_spectrum

end # module Gradients
