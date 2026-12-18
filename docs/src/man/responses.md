# Responses

```@meta
CurrentModule = MOADyna
DocTestSetup  = quote
    using MOADyna
end
```

`MOADyna.Responses` is the foundational layer beneath all of [Spectroscopy](@ref): it
represents a matrix-valued frequency response ``C_{ab}(\omega)`` and computes it from a
sparse or matrix-free Hamiltonian with a block-Lanczos / continued-fraction kernel. Every spectrum in MOADyna wraps a shared Lanczos / continued-fraction kernel:
core-level [`xas`](@ref) and [`rixs`](@ref) drive the Lanczos recurrences directly,
while one-sided observables ([`optical_conductivity`](@ref),
[`dynamical_structure_factor`](@ref)) and single-particle Green's functions build
on [`correlator`](@ref).

## The response abstraction

A response is an [`AbstractResponse`](@ref)`{T}` carrying the matrix-of-ω data in one of
three representations, related by exact (or controlled) conversions:

- [`LanczosResponse`](@ref) — the raw block-tridiagonal Lanczos coefficients
  ``(\alpha_k, \beta_k)``. The native output of [`correlator`](@ref); the most compact and the source
  for cheap re-broadening, since ``\Gamma`` is applied only at evaluation.
- [`PoleResponse`](@ref) — the diagonalized `(pole, residue)` representation, from
  [`to_pole`](@ref). Useful for pole arithmetic and exact δ-resolved spectra.
- [`GridResponse`](@ref) — the response evaluated on an explicit ω grid with a chosen
  broadening, from [`to_grid`](@ref) (the array data that spectroscopy wrappers store
  inside a [`SpectraTensor`](@ref)).

[`GreensFunction`](@ref)`{T, R}` retains particle-addition and particle-removal
responses and combines them with canonical orbital indices. Orbital order is
the order of the supplied operators; the wrapper does not store orbital labels.

## The `correlator` constructor

[`correlator`](@ref)`(H, basis, ops; Γ, …)` (or the 4-argument alias
`correlator(H, basis, ops, ops; …)`) computes the autocorrelator matrix
``C_{ab}(\omega) = \langle\psi| A_a^\dagger (\omega + E_0 - H + i\Gamma/2)^{-1} A_b |\psi\rangle``
for a vector `ops` of [`OperatorSum`](@ref)s, where diagonal `a = b` entries are
per-operator spectra and `a ≠ b` entries are coherent cross-terms.
Channels select the physical process:

| `channel` | meaning |
|---|---|
| `:neutral` (default) | one-sided neutral autocorrelator ``C_{ab}(\omega)`` — the building block for XAS, RIXS, ``S(\mathbf q,\omega)``, and regular ``\sigma(\omega)``. For the two-sided retarded Kubo susceptibility (with commutator weights), see [`kubo_response`](@ref) in [Spectroscopy](@ref). |
| `:addition` / `:removal` | raw charged responses from the supplied creation / annihilation operators, with the corresponding frequency sign. |
| `:both` | the full ``G(\omega)`` assembled from both `N±1` blocks. |

The ground state is computed internally (`state = :ground_state`) or supplied as
`state = ψ₀` together with `Eg`. Broadening `Γ` is the Lorentzian FWHM. By default
(`form = :lanczos`) `correlator` returns a [`LanczosResponse`](@ref); pass
`form = :grid` together with an `ω` grid (or call [`to_grid`](@ref)) to evaluate
a [`GridResponse`](@ref), or `form = :pole` (or [`to_pole`](@ref)) for poles.

Single-source calculations automatically dispatch to a scalar Lanczos recurrence
(using real arithmetic whenever the Hamiltonian and source vector are real),
while multi-source calculations run block Lanczos; both return a
[`LanczosResponse`](@ref). The `threaded = :auto` keyword controls Hamiltonian
products and block full reorthogonalization (see [Multiplication threads](@ref)).
See [Matrix-free Calculations](@ref) for matrix-free response evaluation and
[Selecting a response space](@ref) for residual-controlled basis selection.

```@example resp
using MOADyna

# Hubbard dimer, half-filled.
s = [FermionSite{2}(:a), FermionSite{2}(:b)]
h = Hilbert(x.name => x for x in s)
H = -1.0 * sum(c'(s[1], σ) * c(s[2], σ) + c'(s[2], σ) * c(s[1], σ) for σ in 1:2) +
     4.0 * sum(n(s[i], 1) * n(s[i], 2) for i in 1:2)
b   = basis(h, n_fermion(h) == 2)
Hsp = assemble(H, b)

# Neutral (same-sector) charge response of the staggered density.
O = (n(s[1], 1) + n(s[1], 2)) - (n(s[2], 1) + n(s[2], 2))
G = correlator(Hsp, b, [O]; Γ = 0.3)

(G isa AbstractResponse, G isa LanczosResponse)
```

## Representations and conversions

A `LanczosResponse` converts losslessly to poles, or to a grid at any broadening — without
recomputing the Lanczos recursion. This is why re-broadening (e.g.
[`re_broaden_table`](@ref) in spectroscopy) is cheap.

```@example resp
Gpole = to_pole(G)                                 # (pole, residue) form
Ggrid = to_grid(G, range(0.0, 8.0; length = 100))  # evaluate on an ω grid
(Gpole isa PoleResponse, Ggrid isa GridResponse)
```

A response round-trips to HDF5 with [`save_response`](@ref) / [`load_response`](@ref),
preserving the representation and metadata.

`to_pole(GF)` concatenates the canonical addition poles and transposed removal
poles into a single [`PoleResponse`](@ref) without sorting or merging. Adding two
`PoleResponse` objects with `+` sorts poles by energy and coalesces residues at
identical pole energies, preserving closely spaced distinct poles and spectral
moments.

## Selecting a response space

[`selected_response`](@ref) builds a common selected basis for all source
channels and sampled energies. It uses the same sparse or matrix-free kernels
as an ordinary response, enlarging the basis between fixed-space solves.
Ground-state convergence alone is insufficient: a transition can reach states
that contribute little or nothing to the ground state.

```@example selected_response
using MOADyna
a, b = FermionSite{1}(:a), FermionSite{1}(:b)
h = Hilbert(:a => a, :b => b)
allowed = n_fermion(h) == 1
seed = basis(h, allowed, n_fermion([a]) == 1)
H = n(b, 1) + 0.2add_hc(cdag(b, 1) * c(a, 1))
ω = range(-0.5, 1.5; length=41)
Γ = 0.2
selected = selected_response(H, seed, [1.0]; restrictions=allowed,
    shifts=ω .+ im*Γ/2, max_states=2, error_tol=1e-8)
response = to_grid(selected, ω; Γ)
(length(selected.basis), maximum(selected.error_bounds))
```

The source may be a vector or a matrix whose columns are polarization channels.
For symbolic transitions, use
`selected_response(H, source_basis, transitions, state; ...)` to discover their
complete nonzero output support. `restrictions` applies to the destination
space, so particle-changing transitions can start in a different sector.
All channels share the selected basis and retain their input ordering.

For each supplied complex energy ``z``, the solver checks the original source
block ``B`` against the reconstructed action ``X``:

```math
r_P=B-(z-PHP)X,\qquad r_Q=QHX,\qquad
\|X_{\mathrm{exact}}-X\|_F\le
\frac{\sqrt{\|r_P\|_F^2+\|r_Q\|_F^2}}{|\operatorname{Im}z|}.
```

`error_tol` bounds this absolute block error separately at every checked energy.
The bound assumes a Hermitian Hamiltonian throughout the allowed space and a
fixed supplied source and energy reference. It excludes any error in an
approximate initial eigenstate. Resource limits and insufficient Krylov accuracy
raise [`SelectionConvergenceError`](@ref) with inspectable diagnostics.

[`resolvent`](@ref)`(selected, z)` reconstructs vectors on `selected.basis` without
Hamiltonian products. `to_grid(selected, ω; Γ, Eg)` evaluates the channel tensor
using small retained matrices; polarization contraction and re-broadening require
no new Lanczos run. Only the original sampled shifts carry measured bounds.
For the contracted matrix ``B^\dagger X``, multiply the vector bound by
``\|B\|_2``. New, narrower linewidths require a new convergence check.

RIXS requires separate intermediate and final response checks. The intermediate
resolvent vectors can seed outgoing symbolic transitions through the same
four-argument selector. Each resulting bound is conditional on its supplied
source; an end-to-end RIXS error also needs a bound on the full outgoing transition
operator and on the initial state.

## Single-particle Green's function (charged channels)

Beyond the neutral same-sector response, `correlator` computes the ``N\pm 1`` single-particle
Green's function — the photoemission (`:removal`) and inverse-photoemission (`:addition`)
spectral functions ``A(\omega) = -\tfrac1\pi\operatorname{Im}G(\omega)``. Two requirements:
the basis must **span the ``N\pm1`` sectors** reached by the source operators, and the
reference ground state must sit at the target filling (here a particle–hole-symmetric
``\mu = U/2`` keeps the half-filled sector lowest). `Eg` is computed automatically.

```@example resp
μ    = 2.0                                            # particle–hole symmetric: half-filling is GS
Ntot = sum(n(s[i], σ) for i in 1:2, σ in 1:2)
bc   = basis(h, n_fermion(h) in 1:3)                 # spans N−1, N, N+1
Hμsp = assemble(compile(H - μ * Ntot, bc), bc)
cs   = [c(s[1], 1)]                                   # remove a ↑ electron on site a
csdag = [cdag(s[1], 1)]                               # add a ↑ electron on site a
ωs   = range(-8, 8; length = 400)

A_removal  = -imag.(to_grid(correlator(Hμsp, bc, cs; Γ = 0.3, channel = :removal),  ωs).data) ./ π
A_addition = -imag.(to_grid(correlator(Hμsp, bc, csdag; Γ = 0.3, channel = :addition), ωs).data) ./ π
(removal_peak  = round(ωs[argmax(vec(A_removal))];  digits = 2),   # lower Hubbard band (occupied)
 addition_peak = round(ωs[argmax(vec(A_addition))]; digits = 2))   # upper Hubbard band (empty)
```

The two peaks straddle the Fermi level (here at ``\mp 1.82``) — the lower and upper Hubbard
bands separated by the Mott gap. `channel = :both` (with `addition_indices`/`removal_indices`)
assembles the full ``G(\omega)`` as a [`GreensFunction`](@ref).

For matrix GFs, the raw removal Gram response has the reversed orbital indices.
`GreensFunction` evaluation and its conversions transpose that channel at the
same frequency before addition. Supply matching orbital order in the two
operator lists and keep both orbital axes when storing sampled GF channels.

## Finite temperature

Passing `T` (with `k_B = 1`) replaces the single ground-state expectation by a
Boltzmann-weighted average over the low-lying eigenstates. The truncation is
degeneracy-complete (it never splits a degenerate multiplet), and when an
extra state beyond the retained window is available (always fetched by the
internal eigensolve, or supplied in `ensemble_energies`), a warning is emitted if
the lowest excluded state still carries non-negligible weight — increase `N_states` to
converge. Neutral responses can construct this ensemble from their input basis.
For charged channels, supply `ensemble_states` and `ensemble_energies` explicitly,
with the initial states embedded in the response basis. The existing fixed-N
thermal average remains a fixed-N ensemble. A physical finite-temperature
Matsubara GF requires the matching Gibbs ensemble across the charge sectors
under ``H-\mu N``; the frequency-grid helper does not construct that ensemble.
