# Shells

```@meta
CurrentModule = MOADyna
```

```@autodocs
Modules = [MOADyna.Shells]
Private = false
```

## Shell-dispatched extensions

The methods below extend functions defined in [`MOADyna.Bases`](@ref Bases) and
[`MOADyna.Algebra`](@ref Algebra) with `ShellModel` dispatch.

```@docs
basis(::ShellModel, ::Any...)
EagerBasis(::ShellModel, ::Any...)
n(::ShellModel, ::Any...)
Sz(::ShellModel, ::Any...)
Splus(::ShellModel, ::Any...)
Sminus(::ShellModel, ::Any...)
Sx(::ShellModel, ::Any...)
Sy(::ShellModel, ::Any...)
Ssqr(::ShellModel, ::Any...)
density_density(::ShellModel, ::Symbol)
kanamori(::ShellModel, ::Symbol)
```
