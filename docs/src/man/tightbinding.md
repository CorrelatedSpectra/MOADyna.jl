# Tight-binding & Wannier90

```@meta
CurrentModule = MOADyna
DocTestSetup  = quote
    using MOADyna
end
```

`MOADyna.TightBinding` connects lattice tight-binding Hamiltonians and Wannier90
downfoldings to many-body cluster and impurity calculations. It stores
real-space hopping tables, evaluates Bloch band structures in either the
periodic or orbital-position gauge, cuts out open finite clusters and periodic
supercells, folds surrounding ligand orbitals into bonding shells, and hands the
resulting one-electron matrices directly to [`onebody`](@ref) and
[`ShellModel`](@ref).

## Real-space models and Bloch gauges

[`TightBindingModel`](@ref) stores hopping matrices
``t_{ij}(R) = \langle 0, i | h | R, j \rangle`` in eV, indexed by integer
lattice translations ``R`` (including both directions of every bond, with
``t(-R) = t(R)^\dagger`` checked on construction). Columns of `lattice` are
direct lattice vectors in Å; columns of `centres` are fractional orbital
coordinates.

```@example tb
using MOADyna, LinearAlgebra

a = 4.0
lattice = reshape([a], 1, 1)
centres = [0.0 0.5]                    # metal at 0, ligand at a/2
hoppings = Dict(
    ( 0,) => [0.5 -1.2; -1.2 -2.0],
    ( 1,) => [0.0  0.0; -1.2  0.0],
    (-1,) => [0.0 -1.2;  0.0  0.0],
)
tb = TightBindingModel(hoppings; lattice, centres, labels = ["M", "L"])
hopping(tb, (0,))
```

For fractional reciprocal coordinates ``\kappa`` (or Cartesian ``\text{Å}^{-1}``
with `coordinates = :cartesian`), [`bloch_hamiltonian`](@ref) evaluates the
periodic-gauge Bloch matrix by default:

```math
h_{ij}(\kappa) = \sum_R t_{ij}(R)\,e^{2\pi i \kappa \cdot R}.
```

Passing `gauge = :orbital` multiplies off-diagonal entries by the intracell
phase ``e^{2\pi i \kappa \cdot (\tau_j - \tau_i)}``; both gauges have identical
band eigenvalues:

```@example tb
path  = kpath(tb, [0.0 0.5]; intervals = 20, labels = ["Γ", "X"])
bands = bandstructure(tb, path)
eigvals(Hermitian(bloch_hamiltonian(tb, [0.25]; gauge = :periodic))) ≈
eigvals(Hermitian(bloch_hamiltonian(tb, [0.25]; gauge = :orbital)))
```

When a `RecipesBase`-compatible plotting package (such as `Plots.jl`) is loaded,
`plot(bands)` plots the dispersion with high-symmetry ticks and path breaks.

## Finite clusters and supercells

To embed an interacting ion or cluster inside a crystal, select atomic images
around one or more centres with [`cluster_sites`](@ref), map those atoms to
their Wannier orbitals via [`cluster_orbitals`](@ref), and cut out the open
one-electron matrix with [`finite_cluster`](@ref). Passing `sites` and
`orbital_atoms` directly to `finite_cluster` combines the orbital lookup and
cutout in one step:

```@example tb
atom_pos      = lattice * centres                      # Cartesian Å
orbital_atoms = [1, 2]                                 # orbital 1 → M, orbital 2 → L
sites         = cluster_sites(lattice, atom_pos; centres = [1], neighbors = [2], radius = 2.1)
cluster       = finite_cluster(tb, sites, orbital_atoms; positions = atom_pos)
(labels = cluster.labels, H = cluster.hamiltonian)
```

For periodic supercells, [`supercell`](@ref)`(tb, S)` folds the real-space
hopping table onto the integer supercell matrix `S`, returning a new
`TightBindingModel` with `abs(det(S))` times as many orbitals.

## Ligand-shell rotations and `onebody`

An open cluster typically contains many surrounding ligand orbitals, whereas
only linear combinations with the same local symmetry couple directly to the
correlated shell. [`ligand_basis`](@ref) performs a unitary rotation on the
environment orbitals so that the `direct` block holds all direct hybridization
with the `correlated` indices (using the polar factor when full column rank so
that each bonding ligand orbital preserves the correlated orbital ordering).
Setting `depth > 1` continues the block-tridiagonal Lanczos chain into the
remaining `tail`:

```@example tb
lig = ligand_basis(cluster, [1])
(correlated = lig.correlated, direct = lig.direct, tail = lig.tail,
 residual = lig.coupling_residual)
```

Retaining the correlated and direct bonding blocks (`keep = [lig.correlated;
lig.direct]`) yields a compact impurity-plus-bath one-electron matrix ready for
second quantization. For spinless spatial orbitals, duplicate spin with
[`lift_spin`](@ref), transform from real cubic to spherical harmonics with
[`to_real`](@ref) when pairing with multiplet operators, and build the symbolic
[`OperatorSum`](@ref) via [`onebody`](@ref):

```@example tb
keep  = [lig.correlated; lig.direct]
h_imp = lig.hamiltonian[keep, keep]

m   = ShellModel([:M_1s, :L_1s])
H_0 = onebody(lift_spin(h_imp), m, [:M_1s, :L_1s]; hermitian = true)
H_0 isa OperatorSum
```

For `p` and `d` shells, pass `order = :wannier90` (or an explicit tuple of
orbital symbols) to `to_real(m, shells; order = ...)` and rotate
`U * lift_spin(h_real) * U'` before calling `onebody(..., hermitian = true)`.

## Reading Wannier90 and DFT band files

[`read_wannier90`](@ref)`(prefix)` reads `prefix_hr.dat` (or `prefix_tb.dat`)
together with optional `prefix.win`, `prefix.wout`, `prefix_centres.xyz`, and
`prefix_wsvec.dat` files into a [`TightBindingModel`](@ref). By default,
`interpolation = :auto` determines `:ws` vs `:plain` from the companion
declarations and version (reading or reconstructing Wigner–Seitz pair shifts and
normalizing degeneracy weights independently); a bare `_hr.dat` without
companions requires passing `interpolation = :plain` or `:ws` explicitly.
Companion readers load reference band dispersions for downfolding verification:

- [`read_wannier_path`](@ref) and [`read_wannier_bands`](@ref) — Wannier90
  `_band.kpt` / `_band.labelinfo.dat` / `_band.dat`,
- [`MOADyna.TightBinding.read_vaspkit_bands`](@ref) — VASPKIT block `BAND.dat`
  or projected `PBAND_*.dat` (with optional `KLABELS`),
- [`MOADyna.TightBinding.read_wien2k_bands`](@ref) — WIEN2k `.spaghetti*_ene`
  (reading the energy unit from `.insp` or `energy_unit` and preserving the
  file's energy zero).

See [Importing calculation data](@ref) for file formats and [Interfacing with Wannier90](@ref)
for a complete ``\mathrm{La_3Ni_2O_7}`` cluster XAS workflow.
