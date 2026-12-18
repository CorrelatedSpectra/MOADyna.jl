# Interfacing with Wannier90

```@meta
CurrentModule = MOADyna
```

This tutorial connects a Wannier90 tight-binding Hamiltonian to an interacting
cluster spectroscopy calculation. We first run a self-contained warm-up showing
the complete pipeline (`TightBindingModel` → `cluster_sites` → `finite_cluster`
→ `ligand_basis` → `ShellModel` → `xas`), and then walk through a realistic
31-orbital Wannier90 model of bilayer ``\mathrm{La_3Ni_2O_7}`` based on
[Chen *et al.*, *Nature Communications* **15**, 9597 (2024)](https://doi.org/10.1038/s41467-024-53863-5).

## Warm-up: from a periodic chain to cluster absorption

Before loading external DFT files, consider a 1D periodic chain with one metal
`s` orbital at ``x = 0`` and one ligand `s` orbital at ``x = a/2`` per cell.
Cutting out a metal site with its two nearest ligands, rotating the two ligand
sites into bonding and nonbonding combinations with [`ligand_basis`](@ref), and
retaining the bonding ligand state yields an impurity-plus-bath Hamiltonian that
feeds directly into [`onebody`](@ref), [`eigen`](@ref), and [`xas`](@ref):

```@example wannier_intro
using MOADyna, LinearAlgebra

a = 4.0
lattice  = reshape([a], 1, 1)
centres  = [0.0 0.5]
hoppings = Dict(
    ( 0,) => [0.2 -1.5; -1.5 -1.8],
    ( 1,) => [0.0  0.0; -1.5  0.0],
    (-1,) => [0.0 -1.5;  0.0  0.0],
)
tb = TightBindingModel(hoppings; lattice, centres, labels = ["M", "L"])

# 1. Cut out the central metal atom (1) and its two neighboring ligands (radius < a)
atoms   = lattice * centres
sites   = cluster_sites(lattice, atoms; centres = [1], neighbors = [2], radius = 2.1)
cluster = finite_cluster(tb, sites, [1, 2]; positions = atoms)

# 2. Rotate the two ligands into 1 bonding orbital (direct) + 1 decoupled orbital (tail)
rot  = ligand_basis(cluster, [1])
keep = [rot.correlated; rot.direct]
h_ml = rot.hamiltonian[keep, keep]

# 3. Add a 2p core shell, interactions, and compute 2p → 1s (L-edge) dipole absorption
m    = ShellModel([:M_2p, :M_1s, :L_1s])
H_0  = onebody(lift_spin(h_ml), m, [:M_1s, :L_1s]; hermitian = true)
H_gs = H_0 + 4.0 * n(site_of(m, :M_1s), 1) * n(site_of(m, :M_1s), 2)
H_ex = H_gs + 5.0 * (n(m, :M_2p) - 6) * n(m, :M_1s) + 1.5 * LS(m, :M_2p)

gs   = eigen(H_gs, m; restrictions = [nshells(m, :M_2p) == 6, total(m) == 8], n = 1)
spec = xas(H_ex, dipole(m, :M_2p => :M_1s), gs;
           restrictions = [nshells(m, :M_2p) == 5, total(m) == 8],
           omega_grid = range(-6.0, 10.0; length = 161), Gamma = 0.4)
(cluster_dim = size(cluster.hamiltonian, 1),
 residual    = round(rot.coupling_residual; digits = 14),
 tensor_size = size(spec.tensor))
```

Every step in the ``\mathrm{La_3Ni_2O_7}`` calculation below follows this same
sequence on 3D ``\mathrm{NiO_6}`` bilayer octahedra.

---

## ``\mathrm{La_3Ni_2O_7}`` input files and scripts

The dataset describes a 31-orbital Wannier90 downfolding of tetragonal
``\mathrm{La_3Ni_2O_7}``: five ``3d`` orbitals on each of the two primitive-cell
Ni atoms (`Ni A`, `Ni B`) and three ``2p`` orbitals on each of the seven O
atoms. Download and unpack the input archive
([`la3ni2o7-wannier.tar.gz`](https://github.com/CorrelatedSpectra/MOADyna.jl/releases/download/v0.3.5/la3ni2o7-wannier.tar.gz),
1.64 MiB):

```sh
tar -xzf la3ni2o7-wannier.tar.gz
```

| File | Role |
|:-----|:-----|
| `model.win`, `model_hr.dat` | Wannier90 primitive lattice, atomic positions, ``k``-mesh, and real-space hoppings (eV). |
| `model_centres.xyz`, `model.wout` | Wrapped Wannier centres in the home cell and unwrapped cell images from the reference Wannier run. |
| `model_band.dat` | Stored Wannier90 interpolated bands along the path in `model.win`. |
| `model.struct`, `dft.klist_band`, `dft.spaghetti_ene`, `model.inwf` | WIEN2k crystal structure, exact band ``k``-list, DFT reference bands, and WIEN2Wannier projection order. |

The runnable scripts live in
[`examples/la3ni2o7/`](https://github.com/CorrelatedSpectra/MOADyna.jl/tree/main/examples/la3ni2o7):

```sh
julia --project=. --threads=8 examples/la3ni2o7/xas.jl la3ni2o7-wannier results
julia --project=. --threads=4 examples/la3ni2o7/bands.jl la3ni2o7-wannier results
julia --project=. examples/la3ni2o7/plot_xas.jl results
```

`model.jl` defines the shared setup (`load_wannier`, `bilayer_cluster`,
`reduced_cluster`, `interacting_cluster`). The interacting bilayer cluster spans
658,008 ground-sector determinants and 548,340 core-hole determinants, requiring
several GB of RAM.

---

## 1. Read the Wannier90 model and orbital map

For a standard Wannier90 run with matching companion files (`seed.win`,
`seed_hr.dat` or `seed_tb.dat`, and optional `seed_wsvec.dat` / `seed.wout`), a
single `read_wannier90(seed)` call imports the model. In this archive,
`model_centres.xyz` holds wrapped Cartesian centres while `model.wout` comes
from an earlier mesh; we unwrap the XYZ centres using the integer cell shifts
from `model.wout` and reconstruct Wigner–Seitz shifts (`interpolation = :ws`):

```julia
using MOADyna, LinearAlgebra, DelimitedFiles

datadir  = "la3ni2o7-wannier"
seed     = joinpath(datadir, "model")
geometry = read_wannier90(seed; interpolation = :plain)

xyz       = readdlm(seed * "_centres.xyz"; skipstart = 2)
cartesian = permutedims(Float64.(xyz[xyz[:, 1] .== "X", 2:4]))
wrapped   = geometry.lattice \ cartesian
centres   = wrapped + round.(Int, geometry.centres - wrapped)

model = read_wannier90(seed; centres, interpolation = :ws)
# ⇒ TightBindingModel(31 orbitals, 565 translations, 3 dimensions)
```

`A = model.lattice` holds the primitive lattice vectors as columns (in Å), and
`atoms = model.metadata[:atoms].positions` holds the 12 primitive-cell nuclear
positions (atoms `1:3` are La, `4:5` are `Ni A` and `Ni B`, and `6:12` are O).
Following `model.inwf`, orbitals `1:5` sit on `Ni A` (atom 4), `6:10` on `Ni B`
(atom 5), and `11:31` in triples on O atoms `6:12`:

```julia
A     = model.lattice
atoms = model.metadata[:atoms].positions
orbital_atoms = vcat(fill(4, 5), fill(5, 5), repeat(collect(6:12); inner = 3))
```

Individual real-space blocks ``t_{ij}(R) = \langle 0, i | h | R, j \rangle`` and
reciprocal-space Bloch matrices ``h(\kappa) = \sum_R t(R) e^{2\pi i \kappa\cdot R}``
are accessed with [`hopping`](@ref) and [`bloch_hamiltonian`](@ref):

```julia
h0      = hopping(model, (0, 0, 0))                  # 31×31 intracell block
h_Gamma = bloch_hamiltonian(model, [0.0, 0.0, 0.0])  # Bloch matrix at Γ
```

---

## 2. Verify the band interpolation against Wannier90 and DFT

First check that `bandstructure` reproduces the stored Wannier90 interpolation
along the path declared in `model.win`:

```julia
wannier_path = read_wannier_path(seed; lattice = A)
reference    = read_wannier_bands(seed; path = wannier_path)
calculated   = bandstructure(model, wannier_path)
maximum(abs, calculated.energies - reference.energies)   # ≈ 3.75e-5 eV
```

To overlay the WIEN2k DFT dispersion at the exact ``k``-points of
`dft.klist_band`, convert its rational conventional-cell reciprocal coordinates
to primitive fractional coordinates ``\boldsymbol\kappa = A^T \mathbf{k} / (2\pi)``
and read `dft.spaghetti_ene` with [`MOADyna.TightBinding.read_wien2k_bands`](@ref)
(for VASP/VASPKIT runs, use [`MOADyna.TightBinding.read_vaspkit_bands`](@ref)):

```julia
cell       = parse.(Float64, split(readlines(joinpath(datadir, "model.struct"))[4]))
lengths    = cell[1:3] .* MOADyna.Units.bohr_angstrom
reciprocal = 2π * Diagonal(1 ./ lengths)

coordinates, labels = Vector{Float64}[], Pair{Int,String}[]
for line in eachline(joinpath(datadir, "dft.klist_band"))
    startswith(strip(line), "END") && break
    ints = [parse(Int, line[i:i+4]) for i in (11, 16, 21, 26)]
    push!(coordinates, ints[1:3] ./ ints[4])
    lbl = strip(line[1:10])
    isempty(lbl) || push!(labels, length(coordinates) => (lbl == "G" ? "Γ" : lbl))
end

k_cart   = reciprocal * reduce(hcat, coordinates)
points   = A' * k_cart / (2π)
distance = vcat(0.0, cumsum(norm.(eachcol(diff(k_cart; dims = 2)))))
path     = KPath(points, distance; labels)

dft      = MOADyna.TightBinding.read_wien2k_bands(
               joinpath(datadir, "dft.spaghetti_ene");
               energy_unit = :eV, path, atol = 2e-5)
computed = bandstructure(model, path)                 # 31 × 201 energies (eV)
```

`BandStructure` provides a `RecipesBase` plotting recipe (`examples/la3ni2o7/bands.jl`):

![DFT bands and Wannier interpolations](../assets/la3ni2o7_bands.svg)

[Download the band figure (PDF)](../assets/la3ni2o7_bands.pdf).

---

## 3. Cut out the bilayer ``\mathrm{Ni_2O_{11}}`` cluster and rotate ligands

To study the coupled bilayer unit — two corner-sharing ``\mathrm{NiO_6}``
octahedra sharing one apical oxygen — select all oxygen images within ``2.5\text{ Å}``
of `Ni A` or `Ni B` using [`cluster_sites`](@ref), then pass `sites` and
`orbital_atoms` directly to [`finite_cluster`](@ref) (which resolves the nearest
periodic Wannier-centre image for each atom automatically via
[`cluster_orbitals`](@ref)):

```julia
sites   = cluster_sites(A, atoms; centres = [4, 5], neighbors = 6:12, radius = 2.5)
cluster = finite_cluster(model, sites, orbital_atoms)
# 13 atoms (2 Ni + 11 O) → 43×43 open cluster Hamiltonian (10 Ni 3d + 33 O 2p)
```

(When periodic boundary couplings between multi-cell blocks are needed instead
of an open cutout, use `supercell(model, Diagonal([2, 1, 1]))`.)

In the ``43 \times 43`` cluster matrix, orbitals `1:10` are the two Ni ``3d``
shells and `11:43` are the 33 oxygen ``2p`` orbitals. Calling
`ligand_basis(cluster, 1:10)` unitarily rotates the 33 oxygen orbitals into 10
bonding combinations (`rotated.direct == 11:20`) that carry the entire direct
``d``–``p`` hybridization (`rotated.coupling_residual ≈ 0`) and 23 uncoupled
oxygen combinations (`rotated.tail == 21:43`). Because the ``33 \times 10``
coupling block has full column rank, `ligand_basis` uses the polar factor so the
10 bonding ligand orbitals preserve the exact WIEN2Wannier orbital order
``(xy, xz, yz, x^2{-}y^2, z^2)`` of `Ni A` followed by `Ni B`:

```julia
rotated = ligand_basis(cluster, 1:10)
keep    = 1:last(rotated.direct)          # 1:20 (5 NiA + 5 NiB + 5 LA + 5 LB)
h       = rotated.hamiltonian[keep, keep] # 20×20 spatial one-electron matrix
```

The 23 discarded `tail` oxygen combinations have zero direct coupling to the Ni
``3d`` shells, though they still couple to the 10 retained ligand states
(`rotated.tail_coupling ≈ 1.51 eV`); dropping them is the single-ligand-shell
cluster truncation (set `depth > 1` on `ligand_basis` to retain outer bath
layers).

---

## 4. Build the interacting bilayer Hamiltonian

We register a core `Ni_2p` shell on `Ni A` together with the four ``d``-symmetry
valence shells (`NiA_3d`, `NiB_3d`, `LA_3d`, `LB_3d`), shift each 5-orbital
block's trace to fix the charge-transfer energy
``\Delta = E(d^8 d^8 \underline{L}) - E(d^7 d^8) = \epsilon_d - \epsilon_L + 7 U_{dd}``
(with the ``d^7 d^8 L^{20}`` centroid at zero) while preserving every traceless
DFT crystal-field and hopping matrix element, and convert from WIEN2Wannier's
real-orbital order to MOADyna's spherical basis via [`to_real`](@ref),
[`lift_spin`](@ref), and [`onebody`](@ref):

```julia
m      = ShellModel([:Ni_2p, :NiA_3d, :NiB_3d, :LA_3d, :LB_3d])
shells = (:NiA_3d, :NiB_3d, :LA_3d, :LB_3d)
Udd, Upd, Delta, slater_scale = 6.0, 7.5, 0.5, 0.8

ed = (20Delta - 7 * 27Udd) / 35           # -32.1143 eV
eL = (-15Delta + 7 * 8Udd) / 35           #   9.3857 eV
cubic = copy(h)
for (idx, mean_e) in zip((1:5, 6:10, 11:15, 16:20), (ed, ed, eL, eL))
    shift = mean_e - real(tr(cubic[idx, idx])) / 5
    for i in idx
        cubic[i, i] += shift
    end
end

U_sph     = to_real(m, shells; order = (:xy, :xz, :yz, :x2y2, :z2))
spherical = U_sph * lift_spin(cubic) * U_sph'
Fdd       = slater_scale .* (12.233, 7.597)
H_gs      = onebody(spherical, m, shells; hermitian = true) +
            sum(coulomb(m, s; U = Udd, F = Fdd) + 0.083 * LS(m, s)
                for s in (:NiA_3d, :NiB_3d))
```

Adding the `Ni A` ``2p`` core–valence multiplet, subtracting the filled-core
monopole ``6 U_{pd} N_{d,A}`` already absorbed into the ground-state levels, and
anchoring the ``p^6 d^7 d^8 L^{20} \to p^5 d^8 d^8 L^{20}`` centroid at zero
yields the core-hole Hamiltonian and dipole operator:

```julia
core_ref = -ed - 7Udd + 8Upd
H_xas = H_gs +
        coulomb(m, :Ni_2p, :NiA_3d; U = Upd,
                F = (slater_scale * 7.720,), G = slater_scale .* (5.783, 3.290)) -
        6Upd * n(m, :NiA_3d) + 11.507 * LS(m, :Ni_2p) + core_ref
T = dipole(m, :Ni_2p => :NiA_3d)
```

---

## 5. Compute polarization-resolved ``L_{2,3}`` XAS (and RIXS)

With 6 core and 35 valence electrons (`total(m) == 41`), we solve for the lowest
4 states in the `Ni_2p == 6` ground sector (resolving the ground Kramers doublet
at ``-10.808483\text{ eV}`` and the first excited doublet at
``-10.806290\text{ eV}``) and evaluate the ``3 \times 3`` Cartesian XAS tensor in
the `Ni_2p == 5` excited sector:

```julia
ground  = [nshells(m, :Ni_2p) == 6, total(m) == 41]
excited = [nshells(m, :Ni_2p) == 5, total(m) == 41]

states = eigen(H_gs, m; restrictions = ground, n = 4, tol = 1e-8, krylovdim = 60)

omega = range(-15, 35; length = 1001)
spec  = xas(H_xas, T, states;
            restrictions = excited, temperature = 0.0, degen_tol = 1e-7,
            omega_grid = omega, Gamma = 0.6, krylovdim = 600, reorth = :none)

in_plane     = (polarise(spec, [1, 0, 0]) + polarise(spec, [0, 1, 0])) / (2π)
out_of_plane = polarise(spec, [0, 0, 1]) / π
```

![Bilayer Ni L-edge absorption](../assets/la3ni2o7_xas.svg)

[Download the absorption figure (PDF)](../assets/la3ni2o7_xas.pdf).

The same `states`, `H_gs`, `H_xas`, and `T` drive resonant inelastic X-ray
scattering via [`rixs`](@ref):

```julia
loss = rixs(H_gs, H_xas, T, T, states;
            restrictions_final        = ground,
            restrictions_intermediate = excited,
            omega_in_grid             = range(-5.6; step = 1.0, length = 1),
            omega_out_grid            = range(0.0, 8.0; length = 401),
            Gamma_intermediate = 0.6, Gamma_final = 0.1,
            krylovdim = 600, reorth = :none, temperature = 0.0, degen_tol = 1e-7)
```
