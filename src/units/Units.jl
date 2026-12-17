"""
    MOADyna.Units

Convert spectroscopic energies and temperatures with [`convert_energy`](@ref).
MOADyna uses the energy unit of the Hamiltonian and sets `k_B = 1`. For a
Hamiltonian in eV, `convert_energy(300, :K => :eV)` gives the thermal energy
at 300 K. The SI defining constants fix the conversions between joules, eV,
temperature, frequency and wavenumber. The Rydberg energy and Bohr radius
use the [CODATA 2018 values](https://physics.nist.gov/cuu/Constants/ArchiveASCII/allascii_2018.txt).
"""
module Units

export convert_energy

# --- exact post-2019-SI defined constants (SI) ---
const _kB_SI = 1.380649e-23      # J / K        (exact)
const _h_SI  = 6.62607015e-34    # J s          (exact)
const _c_SI  = 299792458.0       # m / s        (exact)
const _e_SI  = 1.602176634e-19   # C  ⇒ 1 eV in J (exact)

"""
    Units.kB_eV

Boltzmann constant in eV/K. For example, `Units.kB_eV * 300` gives the
thermal energy in eV at 300 K.
"""
const kB_eV = _kB_SI / _e_SI

"""
    Units.bohr_angstrom

Bohr radius in ångströms, `0.529177210903` (CODATA 2018).
"""
const bohr_angstrom = 0.529177210903

# Each supported energy unit expressed in JOULES (1 unit = value J).
# Conversion between any two units a, b is x_b = x_a * (J[a] / J[b]).
const _RY_EV = 13.605693122994  # Rydberg energy in eV (CODATA 2018)
const _HA_EV = 2 * _RY_EV

const _UNIT_IN_JOULE = Dict{Symbol,Float64}(
    :J     => 1.0,                       # Joule
    :eV    => _e_SI,                     # electron volt
    :meV   => _e_SI * 1e-3,              # milli-eV
    :K     => _kB_SI,                    # Kelvin (via k_B)
    :invcm => _h_SI * _c_SI * 100.0,     # cm⁻¹  (E = h c · (1/λ), 1 cm⁻¹ = 100 m⁻¹)
    :THz   => _h_SI * 1e12,              # terahertz (E = h ν)
    :Ry    => _RY_EV * _e_SI,            # Rydberg
    :Ha    => _HA_EV * _e_SI,            # Hartree (= 2 Ry)
)

# Human-readable aliases → canonical symbol.
const _ALIASES = Dict{Symbol,Symbol}(
    :Joule => :J, :joule => :J,
    :electronvolt => :eV, :ev => :eV,
    :kelvin => :K,
    :cm_inv => :invcm, Symbol("cm^-1") => :invcm, :wavenumber => :invcm,
    :Rydberg => :Ry, :rydberg => :Ry, :Hartree => :Ha, :hartree => :Ha,
    :terahertz => :THz, :thz => :THz,
)

_canon(u::Symbol) = get(_ALIASES, u, u)

const _SUPPORTED = sort!(collect(keys(_UNIT_IN_JOULE)))

function _factor(u::Symbol)
    c = _canon(u)
    haskey(_UNIT_IN_JOULE, c) || throw(ArgumentError(
        "convert_energy: unknown energy unit :$u. Supported units: " *
        join(string.(_SUPPORTED), ", ") * "."))
    return _UNIT_IN_JOULE[c]
end

"""
    convert_energy(x, from => to) -> Float64
    convert_energy(x, from, to)   -> Float64

Convert `x` from one energy unit to another. A temperature in kelvin
corresponds to the energy `k_B T`. Supported units include `:J`, `:eV`, `:meV`,
`:K`, `:invcm` (cm⁻¹), `:THz`, `:Ry` (Rydberg) and `:Ha` (Hartree).

# Examples
```julia
convert_energy(300, :K => :eV)     # ≈ 0.02585
convert_energy(2.5, :eV, :K)       # ≈ 29011.4
convert_energy(1.0, :eV => :invcm) # ≈ 8065.54
```
"""
convert_energy(x::Real, from::Symbol, to::Symbol) =
    Float64(x) * (_factor(from) / _factor(to))

convert_energy(x::Real, conv::Pair{Symbol,Symbol}) =
    convert_energy(x, conv.first, conv.second)

end # module
