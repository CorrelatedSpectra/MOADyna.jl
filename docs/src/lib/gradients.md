# Gradients

Differentiable ``T = 0`` XAS forward model mapping physical parameters
``\theta`` (Slater integrals, charge-transfer ``\Delta``, crystal-field
splittings, hybridization, and spin-orbit scales) to absorption spectra and
their sensitivities.

Derivatives are evaluated analytically in forward mode through the ground-state
linear response and intermediate-state resolvent rather than differentiating
through an iterative eigensolver. Isolated degenerate ground-state manifolds on
explicit ground Hamiltonians are supported via `allow_degenerate = true`
(provided no parameter splits the multiplet to first order), polarised
contractions via `polarisation = ε`, and separate initial/intermediate Fock
sectors via rectangular `(Nf, Ng)` transition matrices (omitting `embedding`).
Both JVP/Jacobian (`spectrum_and_jvp`, `jacobian`) and VJP/pullback
(`spectrum_with_pullback`) interfaces are provided, together with
degeneracy-clustered spectral-measure derivatives (`spectral_clusters_jvp`).

!!! note "Accessing these names"
    `MOADyna.Gradients` is not re-exported by `using MOADyna` so that generic
    names (`spectrum`, `jacobian`, `hamiltonian`, `groundstate`, …) stay out of
    the top-level namespace. Access them module-qualified or bind an alias:

    ```julia
    using MOADyna
    const G = MOADyna.Gradients

    model = G.XASGradientModel(...)
    S     = G.spectrum(model, θ)
    J     = G.jacobian(model, θ)
    ```

`AffineModel` accepts dense matrices, sparse matrices, or matrix-free operators
on a fixed basis; full-spectrum diagnostics, `allow_degenerate = true`, and
automatic spectral-window construction require explicit (dense or sparse)
matrices. When `Optim.jl` is loaded, the `MOADynaOptimExt` extension enables
deterministic parameter fitting via [`MOADyna.Gradients.fit_spectrum`](@ref).

```@autodocs
Modules = [MOADyna.Gradients]
Private = false
```
