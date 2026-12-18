# Spectroscopy

```@meta
CurrentModule = MOADyna
DocTestSetup  = quote
    using MOADyna
end
```

`MOADyna.Spectroscopy` turns a sparse or matrix-free Hamiltonian and a ground (or thermal) state into a
frequency-resolved spectrum. It covers two families:

- **Core-level spectroscopy** — [`xas`](@ref) (X-ray absorption), [`rixs`](@ref)
  (resonant inelastic X-ray scattering), [`fluorescence_yield`](@ref). These use the
  transition operators from the [Multiplets & Standard Operators](@ref) chapter.
- **Response functions** — [`optical_conductivity`](@ref) (regular ``\operatorname{Re}\sigma_{\alpha\beta}(\omega>0)``),
  [`dynamical_structure_factor`](@ref) (``S(\mathbf{q},\omega)``, including the nIXS spectrum), and
  [`kubo_response`](@ref) (full complex retarded Kubo susceptibility ``\chi_{ab}(\omega)``).

Every entry point returns a [`SpectraTensor`](@ref): a tensor of spectra over an ω grid,
with HDF5 round-trip and a shared broadening convention (Lorentzian FWHM `Γ`) and unified
scalar frequency ``z = \omega + E_g + i\Gamma/2`` and resolvent ``(zI - H)^{-1}`` (see the [Conventions](@ref) appendix). Zero-temperature [`xas`](@ref) and [`rixs`](@ref) retain their Lanczos chunks, so they can be polarization-contracted without recomputing and re-broadened ([`re_broaden`](@ref), [`re_broaden_table`](@ref); along the energy-loss axis for `rixs`). [`fluorescence_yield`](@ref), thermal spectra (`temperature = …`), and the response wrappers ([`optical_conductivity`](@ref), [`dynamical_structure_factor`](@ref), [`kubo_response`](@ref)) return already-evaluated tensors (`chunks = nothing`).

## Spectroscopy from eigenstates

Pass a symbolic Hamiltonian and physical restrictions to `eigen` to keep the
solved states together with their basis. The spectroscopy functions can then
construct their own sectors and transitions automatically:

```julia
gs = eigen(H_GS, m; restrictions=initial_sector, n=1)
T = dipole(m, :Ni_2p => :Ni_3d)
spec = xas(H_XAS, T, gs; restrictions=core_hole_sector,
           omega_grid=incident_grid, Gamma=0.6)
result = rixs(H_final, H_XAS, T, T, gs;
              restrictions_intermediate=core_hole_sector,
              restrictions_final=final_sector,
              omega_in_grid=incident_grid, omega_out_grid=loss_grid,
              Gamma_intermediate=0.6, Gamma_final=0.1)
```

Here `m` is a `ShellModel` (a `Hilbert` also works), and each sector is a
restriction or collection of restrictions on individual determinants. The
initial and core-hole occupations must be specified separately. The default is
sparse storage; `backend=:matrixfree` can be selected in the solve or overridden
in a spectrum call. The same result supports finite-temperature keywords when
enough initial eigenstates have been computed.

Each call enumerates the response sectors specified by its restrictions and
constructs transitions from the initial-state basis. For fluorescence yield,
`restrictions_final` defines the decay destinations. Response basis selection
and its convergence controls are provided by [`selected_response`](@ref).

Use the explicit interfaces below to reuse bases and prepared actions across
calculations.

## X-ray absorption (XAS)

XAS evaluates the response ``\chi_{ab}(\omega) = \langle g|T_a^\dagger (\omega + E_g - H + i\Gamma/2)^{-1} T_b|g\rangle`` for transition
operators `T` (Cartesian [`dipole`](@ref) components) acting on the ground state ``|g\rangle`` (with normalized spectral density ``-\tfrac{1}{\pi}\operatorname{Im}\chi``).
`H` is the *core-hole* Hamiltonian on `basis_xas`, while ``|g\rangle`` lives on `basis_gs` (connected directly via `initial_basis = basis_gs`, or embedded into a union basis with [`embed`](@ref)).

```julia
# (Illustrative — the full runnable workflow is examples/05_nio_xas.jl and the
#  NiO tutorial. T = dipole(m, :Ni_2p => :Ni_3d) is built in the Multiplets chapter.)
gs    = eigen(H_GS, basis_gs; n = 1)
H_xas = assemble(H_XAS, basis_xas)

T = dipole(m, :Ni_2p => :Ni_3d)          # the full Cartesian vector [T_x, T_y, T_z]
spec = xas(H_xas, basis_xas, T, gs;      # ⇒ polarisation tensor χ_ab(ω), shape (3, 3, n_ω)
           initial_basis = basis_gs,
           omega_grid    = range(-15, 25; length = 801),
           Gamma         = 0.6)
```

Pass a **single** operator (e.g. `T[3]`) and `spec.tensor` is the 1-D complex response
(`polarise(spec_scalar)` returns `-imag.(spec_scalar.tensor)`). Pass the **whole vector** `T` and `xas` returns the `(3, 3, n_ω)`
**polarisation tensor** ``\chi_{ab}(\omega)``. Any polarisation then follows from one
contraction with [`polarise`](@ref): for a unit Jones vector ``\boldsymbol\varepsilon``,
`polarise(spec, ε)` returns ``-\operatorname{Im}\sum_{ab}\varepsilon_a^{*}\chi_{ab}(\omega)\varepsilon_b`` (divide by ``\pi`` when normalized spectral density is desired).

```julia
polarise(spec, [0, 0, 1])               # linear ∥ z
polarise(spec, [1, im, 0] / sqrt(2))    # circular (right) → XMCD against its conjugate
```

Linear dichroism is two real ``\boldsymbol\varepsilon``; XMCD is the difference of the two
circular helicities; the isotropic spectrum is the average over any three orthogonal
``\boldsymbol\varepsilon`` (equivalently ``\tfrac13\operatorname{tr}\chi``). The NiO tutorial
works a full magnetic-linear-dichroism (XMLD) example end to end.

## Resonant inelastic X-ray scattering (RIXS)

RIXS is the two-step coherent process: excite with `T_in`, propagate in the intermediate
(core-hole) Hamiltonian, de-excite with `T_out`, and resolve in both incident and
energy-loss axes. [`rixs`](@ref) takes the final- and intermediate-state Hamiltonians
separately.

```julia
# (Illustrative — full runnable workflow: examples/06_nio_rixs.jl.)
result = rixs(H_final, H_intermediate, basis, T_in, T_out, psi0;
              omega_in_grid      = incident_grid,
              omega_out_grid     = loss_grid,
              Gamma_intermediate = 0.6,
              Gamma_final        = 0.1,
              Eg                 = Eg)
```

Scalar `T_in`/`T_out` give a single ``(\omega_\mathrm{in}, \omega_\mathrm{out})`` map. Pass
Cartesian **vectors** for both and `rixs` returns the four-index Kramers–Heisenberg tensor
``\chi_{ijkl}``; [`polarise`](@ref)`(result, ε_in, ε_out)` contracts it for any incoming /
outgoing polarisation pair,
``\sigma = -\operatorname{Im}\sum_{ijkl}\varepsilon^{*}_{\mathrm{in},i}\varepsilon_{\mathrm{out},j}\chi_{ijkl}\varepsilon^{*}_{\mathrm{out},k}\varepsilon_{\mathrm{in},l}`` —
so parallel vs crossed linear channels, or any circular combination, come from one
calculation. The NiO tutorial works a polarisation-resolved RIXS example.

[`fluorescence_yield`](@ref) (`fluorescence_yield(H_i, basis, T_excite, T_decay, ψ; …)`)
gives the integrated decay intensity used for partial-fluorescence-yield detection.

## Matrix-free operators and separate sectors

Pass `matrixfree(H, b)` as the Hamiltonian to use matrix-free propagation.
Symbolic transitions on the shared basis use the same backend. Alternatively,
pass prebuilt sparse matrices or matrix-free transition actions; these can be
reused across calculations.

The basis and solver vectors remain explicit. Choose this backend when avoiding
matrix storage is useful; sparse propagation can be faster when the matrix fits.
See [Matrix-free Calculations](@ref) for a runnable introduction.

Symbolic transitions also connect distinct conserved sectors directly via
`initial_basis` (and `intermediate_basis` on `rixs`, or `final_basis` on
`fluorescence_yield`), assembling rectangular transition actions without a union
basis. Prebuilt rectangular matrices or matrix-free transition actions work the
same way:

```julia
H_int = matrixfree(H_intermediate, basis_int)
T_actions = [matrixfree(t, basis_int, basis_gs) for t in T]
spec = xas(H_int, basis_int, T_actions, gs;
           omega_grid=incident_grid, Gamma=0.6)
```

Here `gs` is an `Eigen` on `basis_gs`. For RIXS, provide the final basis as the
positional argument and set `intermediate_basis=basis_int`:

```julia
H_fin = matrixfree(H_final, basis_final)
incoming = [matrixfree(t, basis_int, basis_gs) for t in T_in]
outgoing = [matrixfree(t, basis_int, basis_final) for t in T_out]
result = rixs(H_fin, H_int, basis_final, incoming, outgoing, gs;
              intermediate_basis=basis_int,
              omega_in_grid=incident_grid, omega_out_grid=loss_grid,
              Gamma_intermediate=0.6, Gamma_final=0.1)
```

Both transition sets use the absorption orientation; RIXS applies the adjoint
of each outgoing action. Use the same basis objects when constructing operators
and calling the solvers. Matrix-free actions carry basis identities that are
checked where available; for ordinary matrices and bare vectors, the caller
must ensure the coordinate ordering agrees. Tensor shapes and polarization
contraction are the same for both backends.

## Response functions: optical conductivity and dynamical structure factor

The response wrappers are statistics-agnostic and operator-agnostic — you supply the
operator. [`dynamical_structure_factor`](@ref) returns ``S(\mathbf{q},\omega) = -\operatorname{Im} C(\mathbf{q},\omega)/\pi`` over the
full ω grid for a momentum-resolved operator `O_q`; the **nIXS** spectrum is exactly this
with `O_q = ` [`nixs`](@ref)`(…)`. The example below is small enough to run at build time.

```@example spec
using MOADyna

# 2-site, 2-orbital Hubbard dimer.
s = [FermionSite{2}(:a), FermionSite{2}(:b)]
h = Hilbert(x.name => x for x in s)
t, U = 1.0, 4.0
H = -t * sum(c'(s[1], σ) * c(s[2], σ) + c'(s[2], σ) * c(s[1], σ) for σ in 1:2) +
     U * sum(n(s[i], 1) * n(s[i], 2) for i in 1:2)

b   = basis(h, n_fermion(h) == 2)
Hsp = assemble(compile(H, b), b)
gs  = eigen(Hsp, b; n = 1)

# Staggered (q = π) charge operator as the probe.
O_q = (n(s[1], 1) + n(s[1], 2)) - (n(s[2], 1) + n(s[2], 2))

S = dynamical_structure_factor(Hsp, b, O_q;
                               omega_grid = range(0.0, 8.0; length = 200),
                               Gamma      = 0.3,
                               ψ₀         = gs.vectors[:, 1],
                               Eg         = gs.values[1])
(ndims(S.tensor), round(maximum(S.tensor); digits = 4))
```

Results are `SpectraTensor`s, and the post-processing toolkit combines them: [`average`](@ref)
and [`weighted_sum`](@ref) build ensembles (orientational, thermal, configurational),
[`restrict_to_window`](@ref) crops the ω axis, and [`save_spectra`](@ref)/[`load_spectra`](@ref)
round-trip to HDF5:

```@example spec
O_spin = (n(s[1], 1) - n(s[1], 2)) - (n(s[2], 1) - n(s[2], 2))   # a second probe
S_spin = dynamical_structure_factor(Hsp, b, O_spin;
                                    omega_grid = range(0.0, 8.0; length = 200),
                                    Gamma = 0.3, ψ₀ = gs.vectors[:, 1], Eg = gs.values[1])
S_avg = average([S, S_spin])                    # equal-weight ensemble
S_w   = weighted_sum([S, S_spin], [0.7, 0.3])   # arbitrary weights
(round(maximum(S_avg.tensor); digits = 4), round(maximum(S_w.tensor); digits = 4))
```

[`optical_conductivity`](@ref) returns the regular part ``\operatorname{Re}\sigma_{\alpha\beta}(\omega>0) = (1 - e^{-\omega/T})\,\dfrac{-\operatorname{Im}\Lambda_{\alpha\beta}}{\omega V}`` from a bring-your-own current operator `j` (excluding the Drude / diamagnetic weight). For multi-operator vectors, both `dynamical_structure_factor` and `optical_conductivity` take elementwise ``-\operatorname{Im}`` across the response matrix. When you need the full complex retarded susceptibility ``\chi_{ab}(\omega)`` (including commutator weights and off-diagonal phase), call [`kubo_response`](@ref):

```@example spec
χ = kubo_response(Hsp, b, [O_q, O_spin], [O_q, O_spin];
                  temperature = 0.0,
                  omega_grid  = range(-8.0, 8.0; length = 201),
                  Gamma       = 0.3)
size(χ.tensor)
```

## Threading in spectroscopy

All spectroscopy entry points accept `threaded = :auto` (default), `true`, or
`false` to control sparse/matrix-free Hamiltonian products and block
reorthogonalization during Lanczos propagation (and partial eigensolves in
`kubo_response`). Start Julia with worker threads (e.g. `julia --threads=4`) to
enable parallel products; see [Multiplication threads](@ref) in the ED manual.

## Restriction-resolved partial excitations

To decompose a spectrum into propagation channels (e.g. the ``d^9`` vs ``d^{10}\underline{L}`` contributions of a
charge-transfer system, or ``t_{2g}``/``e_g`` channels), pass `restrictions` to
[`xas`](@ref) (or `restrictions_intermediate` / `restrictions_final` to [`rixs`](@ref)): the Lanczos recursion applies it after every matvec, projecting
the propagated state into the chosen sector — an *in-recursion* projection of the final-state
dynamics, not a post-hoc filter of the result. The partials sum to the total only when the
restriction is a conserved sector of `H` (otherwise restricting cuts the inter-sector
coupling — a physical, documented caveat). The NiO tutorial works this end to end (the
final-state `nshells(m, :Ni_3d) == 9` channel of the L-edge).

## Finite temperature

The **neutral same-sector response wrappers** —
[`optical_conductivity`](@ref), [`dynamical_structure_factor`](@ref), and
[`kubo_response`](@ref) — accept `temperature = …` (in energy units with
``k_B = 1``; `T = …` is also accepted on `optical_conductivity` and
`dynamical_structure_factor`), replacing the single ground-state expectation by
a Boltzmann-weighted sum over low-lying eigenstates (degeneracy-complete
truncation; see [Responses](@ref)).

For `xas`, `rixs`, and `fluorescence_yield`, pass an `Eigen` or `Eigenstates`
with enough low-lying states (`n = N_states`; include at least one extra state
beyond the retained window if you want an automatic cutoff-weight warning) and
set `temperature = …` along with explicit frequency grids. When using separate sectors (`initial_basis =
basis_gs` or an [`Eigenstates`](@ref) solve), initial states live on `basis_gs`
directly; on a shared union basis, embed the eigenvector columns first. Thermal
averaging evaluates on the common grid (`chunks = nothing`), so re-broadening
requires a new evaluation.
