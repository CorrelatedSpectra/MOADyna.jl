# Conventions

This appendix collects the cross-cutting conventions used throughout MOADyna.

## Resolvent and broadening

For a neutral response, with the scalar frequency
``z = \omega + E_g + i\Gamma/2``, the response is
``C(\omega) = \langle\psi_0|\, A^\dagger (zI - H)^{-1} B\, |\psi_0\rangle``, evaluated
relative to the ground-state energy ``E_g``, so the ``\omega`` axis is the **excitation
energy** (energy loss / photon energy relative to threshold), not the absolute eigenvalue.
The spectral function is ``-\operatorname{Im} C(\omega)/\pi``.

`Γ` is the broadening as a **Lorentzian FWHM** (not a half-width): a pole at ``\omega_0`` contributes
``\dfrac{\Gamma/2\pi}{(\omega-\omega_0)^2 + (\Gamma/2)^2}``. The same `Γ` convention is used by every entry point.

## Energy reference

Neutral responses and RIXS energy loss measure ``\omega`` from the initial-state
energy (`E_g` subtracted), so ``\omega = 0`` is the elastic point. For core-level
XAS, subtracting ``E_g`` places ``\omega`` relative to the core–valence onsite
anchor (e.g. the chosen configuration centroid), *not* on an absolute photon-energy
scale (such as the ``\approx 853\text{ eV}`` Ni ``L_3`` edge) — align to
experiment by applying a single rigid shift.

## Canonical fermionic Green's functions

Raw removal responses have Gram indices ``\langle c_i^\dagger(\cdots)c_j\rangle``.
The `GreensFunction` wrapper transposes those orbital indices at the same
frequency when combining channels so that
``G_{ij}(\omega) = G^{\mathrm{add}}_{ij}(\omega) + G^{\mathrm{rem}}_{ji}(\omega)``.
It does not conjugate the frequency, and orbital order follows the supplied
creation and annihilation operator lists.

## Greek and ASCII keyword aliases

Keyword arguments accept both a Greek-letter name and an ASCII alias, so scripts work
without Unicode entry:

| Greek | ASCII |
|---|---|
| `ω_grid` | `omega_grid` |
| `ω_in_grid`, `ω_out_grid` | `omega_in_grid`, `omega_out_grid` |
| `Γ` | `Gamma` |
| `Γ_intermediate`, `Γ_final` | `Gamma_intermediate`, `Gamma_final` |
| `σ_gauss` | `sigma_gauss` |

Either spelling is accepted; passing both spellings in the same call is rejected.

## Spherical-tensor / operator conventions

Multipole and crystal-field operators use **Racah's normalized ``C^k_q``** spherical tensors
(``C^k_0(0,0) = 1``). The orbital basis is the complex
spherical-harmonic basis ``|\ell, m\rangle``, ``m = -\ell,\ldots,\ell``; real (tesseral) combinations follow the
Condon–Shortley convention (the ``(-1)^m`` that makes the dipole Cartesian assembly
``T_x = (T_{-1} - T_{+1})/\sqrt{2}``). Cross-shell transition operators are built in the `shellA => shellB`
(absorption) direction ``c^\dagger(b)\,c(a)``; emission is the adjoint.

## Physical units

There are no hard-wired physical units — MOADyna works in whatever energy unit the inputs use
(eV throughout the examples and the atomic-parameter tables). Atomic radial moments
``\langle r^k\rangle`` are in ``\text{Å}^k``, Wannier90 lattice vectors are in Å, and temperatures in
finite-`T` paths are in energy units (`k_B = 1`). Use [`convert_energy`](@ref) (and
`MOADyna.Units.kB_eV`, `MOADyna.Units.bohr_angstrom` in [`MOADyna.Units`](@ref)) to convert between
`:eV`, `:meV`, `:Ry`, `:Ha`, `:cm_inv`, `:K`, `:THz`, and `:J`.
