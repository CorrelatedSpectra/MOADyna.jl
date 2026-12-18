# Atomic Parameters

```@meta
CurrentModule = MOADyna
DocTestSetup  = quote
    using MOADyna
end
```

`MOADyna.AtomicParameters` supplies the numerical inputs a multiplet Hamiltonian needs —
Slater–Condon ``F^k``/``G^k``, spin–orbit ``\zeta``, and the radial moments ``\langle r^k\rangle`` — for
transition-metal and lanthanide configurations, via [`atomic_parameters`](@ref). The values
come from a static Haverkort-derived dictionary (Cowan RCN36K Hartree–Fock), with an
optional Cowan runner for configurations outside the static set.

## Looking up a configuration

```@example atom
using MOADyna

p = atomic_parameters(:Ni, "3d8")
(p.Fdd, p.zeta, p.provenance)
```

The return is a `NamedTuple`. For a d-block element it carries `Fdd` (fields `F2`, `F4` — the
d–d direct integrals ``F^2``, ``F^4``), `Fpd`/`Gpd` (the 2p–d direct/exchange, `NaN` when the
configuration has no 2p hole), `zeta` (fields `d`, `p` — the spin–orbit constants
``\zeta_d``, ``\zeta_p``), `r` (fields `r2`, `r4` — ``\langle r^2\rangle``,
``\langle r^4\rangle`` in `Å^k`), plus `configuration`, `provenance`, `scaling`, and an
`unreliable` flag (set for thesis values marked uncertain). f-block elements return the
analogous `Fff`/`Fdf`/`Gdf` set.

These plug straight into the multiplet builders — e.g.
`coulomb(m, :Ni_3d; U, F = p.Fdd)` and `p.zeta.d * LS(m, :Ni_3d)` (see
[Multiplets & Standard Operators](@ref)). The `coulomb` keywords `F` and `G` take
either a plain `Tuple`, in which the ranks are positional, or a `NamedTuple` such as
`Fdd`/`Gpd`, whose fields are checked to be named `F2`, `F4`, … / `G1`, `G3`, … in
ascending rank — an out-of-order `NamedTuple` is rejected rather than silently
assigned to the wrong ranks.

## Coverage and provenance

[`covered_elements`](@ref) and [`covered_configurations`](@ref) report what the static
dictionary contains. Every result records its `provenance` (`:Haverkort_thesis_2005` for the
static set) so the source of every number is traceable — important for reproducibility.

## Configurations outside the static set and radial wavefunctions

For a configuration not in the dictionary, `atomic_parameters(element, configuration;
cowan = path)` (or `ENV["MOADYNA_COWAN"]`) invokes a local Cowan `RCN` binary to
compute the integrals. When a Cowan binary is available,
[`radial_wavefunction`](@ref)`(element, configuration)` also extracts the
Hartree–Fock reduced radial functions ``P_{n\ell}(r) = r\,R_{n\ell}(r)`` on
RCN's logarithmic Bohr mesh for evaluating nIXS Bessel moments with
[`radial_integral`](@ref).

## Units and scaling

``F^k``, ``G^k``, and ``\zeta`` are in eV; ``\langle r^k\rangle`` is in
``\text{Å}^k``. By default (`scaling = :HF`), `atomic_parameters` returns raw
atomic Hartree–Fock integrals; pass `scaling = :scaled_80` to apply the standard
``0.8`` configuration-interaction screening factor to ``F^k\ (k > 0)`` and
``G^k`` while leaving ``\zeta`` and ``\langle r^k\rangle`` unchanged:

```@example atom
p80 = atomic_parameters(:Ni, "3d8"; scaling = :scaled_80)
(round(p80.Fdd.F2 / p.Fdd.F2; digits = 2), p80.zeta.d == p.zeta.d)
```
