# Acknowledgments

MOADyna builds on the Julia numerical ecosystem. The runtime dependencies below
are permissively licensed (MIT, or BSD-family for the HDF5 C library wrapped by
HDF5.jl), and we are grateful to their authors:

- **[KrylovKit.jl](https://github.com/Jutho/KrylovKit.jl)** (Jutho Haegeman and
  contributors) — the Lanczos eigensolvers in `MOADyna.ED` and the iterative
  linear solvers (`linsolve`) in `MOADyna.Gradients` (the block-Lanczos and
  continued-fraction kernels in `MOADyna.Responses` are implemented directly in
  MOADyna). Canonical reference:
  [doi:10.5281/zenodo.10622234](https://doi.org/10.5281/zenodo.10622234).
- **[WignerSymbols.jl](https://github.com/Jutho/WignerSymbols.jl)** (Jutho
  Haegeman and contributors) — the 3-``j``/6-``j``/9-``j`` symbols used
  throughout the multiplet and Wigner–Eckart engine (Slater–Condon integrals,
  `dipole`, `multipole`), implementing the algorithm of H. T. Johansson and
  C. Forssén, *SIAM J. Sci. Comput.* **38**, 376–384 (2016),
  [doi:10.1137/15M1021908](https://doi.org/10.1137/15M1021908).
- **[HDF5.jl](https://github.com/JuliaIO/HDF5.jl)** — `save_spectra` /
  `load_spectra` and the eigensystem, operator, and response HDF5 I/O formats.
- **[OhMyThreads.jl](https://github.com/JuliaFolds2/OhMyThreads.jl)** —
  task-parallel basis enumeration, sparse assembly, sparse/matrix-free operator
  products, and block reorthogonalization.
- **[StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl)** — small
  fixed-size vectors and ``3 \times 3`` matrices in `MOADyna.TightBinding` and
  `MOADyna.PointGroups`.
- **[DataStructures.jl](https://github.com/JuliaCollections/DataStructures.jl)** —
  ordered dictionaries (`OrderedDict`) in `MOADyna.Algebra`.

MOADyna also ships two weak-dependency package extensions that activate only
when the user loads the companion package:

- **[RecipesBase.jl](https://github.com/JuliaPlots/RecipesBase.jl) /
  [Plots.jl](https://github.com/JuliaPlots/Plots.jl)** (`MOADynaPlotsExt`) —
  plot recipes for [`SpectraTensor`](@ref) and [`BandStructure`](@ref).
- **[Optim.jl](https://github.com/JuliaNLSolvers/Optim.jl)** (`MOADynaOptimExt`) —
  gradient-driven least-squares fitting via [`MOADyna.Gradients.fit_spectrum`](@ref).

For general physical constants beyond [`MOADyna.Units`](@ref), see
[PhysicalConstants.jl](https://github.com/JuliaPhysics/PhysicalConstants.jl).

## Citing

**Citing the software.** Please cite MOADyna using
[10.5281/zenodo.21808796](https://doi.org/10.5281/zenodo.21808796), the DOI
covering all versions. Machine-readable metadata is in
[`CITATION.cff`](https://github.com/CorrelatedSpectra/MOADyna.jl/blob/main/CITATION.cff).

**Methods paper.** A separate paper describing the methods is planned and is
distinct from the software archive.

## Lineage

MOADyna grew out of many years of working with
[Quanty](https://www.quanty.org/) and owes a real intellectual debt to **Maurits
Haverkort** — his code and ideas shaped how the author thinks about multiplet and
core-level spectroscopy (the author is a Quanty coauthor).
