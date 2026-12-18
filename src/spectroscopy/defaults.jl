"""
    Defaults

Session defaults shared by the spectroscopy routines. Per-call
keywords override the corresponding fields of [`DEFAULTS`](@ref).

**Lanczos controls**

| Field | Default | Meaning |
|:------|--------:|:--------|
| `krylovdim` | 200 | Number of block-Lanczos iterations |
| `tol` | 1e-10 | Soft-stop threshold on the relative Lanczos coupling norm |
| `reorth` | `:none` | Reorthogonalization strategy (`:none` or `:full`) |

Set `min_iter`, `max_iter` and `deflate_tol` directly through `block_lanczos`
or `correlator`.

**Broadenings (FWHM, in eV)**

| Field | ASCII alias | Default | Used by |
|:------|:------------|--------:|:--------|
| `Γ_xas` | `Gamma_xas` | 1.0 eV | XAS outer Lorentzian (core-hole lifetime) |
| `Γ_intermediate` | `Gamma_intermediate` | 1.0 eV | RIXS and fluorescence intermediate-state lifetime |
| `Γ_final` | `Gamma_final` | 0.05 eV | RIXS final-state resolution |
| `Γ_response` | `Gamma_response` | 0.1 eV | Optical conductivity, structure factor and Kubo response |

Reading always uses the Greek names (`DEFAULTS.Γ_xas`). Assignment
accepts either form (`DEFAULTS.Gamma_xas = 0.8` is equivalent to
`DEFAULTS.Γ_xas = 0.8`).

**Auto-range grid (active when `ω_grid = :auto`)**

| Field | Default | Meaning |
|:------|--------:|:--------|
| `auto_range_padding` | 5.0 | Pad each spectrum edge by `padding · Γ` on each side |
| `auto_range_density` | 3.0 | Minimum number of grid points per FWHM |
"""
@kwdef mutable struct Defaults
    # ---- Lanczos --------------------------------------------------------
    krylovdim::Int           = 200
    reorth::Symbol           = :none
    tol::Float64             = 1e-10

    # ---- Broadenings (FWHM, eV) -----------------------------------------
    Γ_xas::Float64           = 1.0
    Γ_intermediate::Float64  = 1.0
    Γ_final::Float64         = 0.05
    Γ_response::Float64      = 0.1

    # ---- Auto-range (used when ω_grid = :auto) --------------------------
    auto_range_padding::Float64   = 5.0
    auto_range_density::Float64   = 3.0
end

"""
    DEFAULTS

The module-level `Defaults` instance. Reading uses canonical Greek
field names (`DEFAULTS.Γ_intermediate`); writing accepts either Greek
or ASCII Latin (`DEFAULTS.Gamma_intermediate = 0.6` is equivalent).
"""
const DEFAULTS = Defaults()

const _DEFAULTS_ASCII_TO_GREEK = Dict{Symbol,Symbol}(
    :Gamma_xas          => :Γ_xas,
    :Gamma_intermediate => :Γ_intermediate,
    :Gamma_final        => :Γ_final,
    :Gamma_response     => :Γ_response,
)

function Base.setproperty!(d::Defaults, name::Symbol, val)
    canonical = get(_DEFAULTS_ASCII_TO_GREEK, name, name)
    hasfield(Defaults, canonical) ||
        throw(ArgumentError("Defaults has no field `$name`"))
    return setfield!(d, canonical,
                     convert(fieldtype(Defaults, canonical), val))
end

function Base.getproperty(d::Defaults, name::Symbol)
    hasfield(Defaults, name) && return getfield(d, name)
    greek = get(_DEFAULTS_ASCII_TO_GREEK, name, nothing)
    greek === nothing && throw(ErrorException("Defaults has no field `$name`"))
    throw(ErrorException("use DEFAULTS.$greek to read the value assigned via DEFAULTS.$name"))
end
