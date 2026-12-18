# MOADyna examples

Runnable, self-contained scripts using the public API. Run any numbered example
from the repository root:

```bash
julia --project=. examples/01_hubbard_chain.jl
```

| Script | Description |
|:---|:---|
| `01_hubbard_chain.jl` | 4-site spinful Hubbard chain — operator algebra, conserved sector, sparse assembly, and ED |
| `02_spin_chain.jl` | Spin-``S`` Heisenberg chain (`S = 1/2, 1, 3/2`) with `S(s1) ⋅ S(s2)` and `Sz_total == 0` ED |
| `03_bose_hubbard.jl` | Bose–Hubbard chain with per-site occupation cutoff and fixed-boson-count ED |
| `04_holstein.jl` | Hubbard–Holstein electron–phonon chain on a mixed fermion–boson basis |
| `05_nio_xas.jl` | NiO ``L_{2,3}`` XAS — charge-transfer multiplet model across three Cartesian polarizations |
| `06_nio_rixs.jl` | NiO ``L_3`` RIXS — two-step Kramers–Heisenberg ``(\omega_{\mathrm{in}}, \omega_{\mathrm{out}})`` map |
| `07_nio_xas_compact.jl` | NiO ``L_{2,3}`` XAS — separate-sector (`n_2p = 6` → `n_2p = 5`) rectangular transitions |
| `08_nio_nixs.jl` | NiO ``3d`` ``d\text{–}d`` nIXS — multipole plane-wave operator `nixs` and anisotropic ``S(\mathbf{q}, \omega)`` |
| `09_matrixfree.jl` | Matrix-free Hubbard ground state, charge response, and residual-controlled basis selection |
| `10_wannier.jl` | Tight-binding bands, geometric finite clusters, ligand-shell rotations, and supercells |
| `la3ni2o7/` | WIEN2k/Wannier90 band comparison and bilayer ``\mathrm{La_3Ni_2O_7}`` cluster XAS (external dataset) |
