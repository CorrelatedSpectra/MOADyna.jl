# Importing calculation data

## Wannier90 and DFT band structures

Use [`read_wannier90`](@ref) to import a real-space Wannier90 tight-binding
Hamiltonian (`_hr.dat` or `_tb.dat`) together with its crystal geometry (`.win`,
`.wout`, `_wsvec.dat`, `_centres.xyz`). Companion band paths and interpolated
dispersions are read with [`read_wannier_path`](@ref) and
[`read_wannier_bands`](@ref). External DFT reference dispersions from VASPKIT and
WIEN2k are read with [`MOADyna.TightBinding.read_vaspkit_bands`](@ref) and
[`MOADyna.TightBinding.read_wien2k_bands`](@ref); see
[Tight-binding & Wannier90](@ref) and [Interfacing with Wannier90](@ref).

## Operator text files

An operator text dump can be read as a symbolic [`OperatorSum`](@ref). Supply
its Hilbert space and a mapping from the file's zero-based mode indices to
`(site_name, mode)` pairs in the model. The supported format has headers such as
`MaxLength` and `NFermionic modes`, followed by `Operator of Length N` blocks of
ladder chains and coefficients (parsed at low level by
[`MOADyna.QuantyIO.parse_quanty_operator`](@ref)):

```julia
hilbert  = Hilbert(:s => FermionSite{10}(:s))
mode_map = i -> (:s, i + 1)           # zero-based file indices to one-based site modes
H        = read_quanty_operator("hamiltonian_dump.txt", hilbert, mode_map)
```

The imported operator supports the same algebra, basis construction, and
Hamiltonian representations as an operator built in Julia. Use
[`read_quanty_operators`](@ref) to read a directory of operator files.

## Wavefunctions and eigenvalues

[`read_quanty_wavefunction`](@ref) and [`read_quanty_wavefunctions`](@ref) read
fermionic `WaveFunction:` blocks of occupation bit strings and coefficients into
vectors on a supplied basis, applying the fermionic permutation sign whenever
`mode_map` reorders occupied modes. [`read_quanty_eigenvalues`](@ref) reads the
corresponding energies.

## Saving calculations

For subsequent calculations in MOADyna, use the native HDF5 readers and writers:

- [`save_operator`](@ref) and [`load_operator`](@ref) for symbolic operators.
- [`save_eigensystem`](@ref) and [`load_eigensystem`](@ref) for eigenvalues and eigenvectors.
- [`save_response`](@ref) and [`load_response`](@ref) for response functions.
- [`save_spectra`](@ref) and [`load_spectra`](@ref) for spectroscopy tensors (`.h5` or `.txt`).
