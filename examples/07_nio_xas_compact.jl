# =====================================================================
# NiO L₂,₃ XAS — compact-basis (n_2p = 5 only) cross-sector workflow
# =====================================================================
#
# Computes the same NiO L₂,₃ XAS spectrum as `05_nio_xas.jl` without
# constructing the `n_2p ∈ 5:6` union basis (310 states). Instead, the
# ground state lives on `basis_gs` (`n_2p == 6`, 190 states), the
# core-hole propagation runs exclusively on `basis_xas_5` (`n_2p == 5`,
# 120 states), and the dipole transitions act as rectangular 120 × 190
# cross-sector operators via `initial_basis = basis_gs` (or explicit
# `assemble(t, basis_xas_5, basis_gs)` / `matrixfree(t, basis_xas_5, basis_gs)`).
#
#   Reference: M. Haverkort et al., Phys. Rev. B 85, 165113 (2012).
#
# Output (saved next to this script):
#   nio_xas_compact_x.txt, nio_xas_compact_y.txt, nio_xas_compact_z.txt

using MOADyna
using DelimitedFiles

m = ShellModel([:Ni_2p, :Ni_3d, :L_3d])

F2dd, F4dd        = 11.14, 6.87
F2pd, G1pd, G3pd  = 6.67, 4.92, 2.80
zeta_3d, zeta_2p  = 0.081, 11.51
tenDq, tenDqL     = 0.56, 1.44
Veg, Vt2g         = 2.06, 1.21
Udd, Upd, Delta   = 7.3, 8.5, 4.7
Bz, Hz            = 1e-6, 0.120

es_gs = onsite_energies(m;
    shells  = (:Ni_3d, :L_3d),
    U       = (Ni_3d = Udd,),
    anchors = [(Ni_3d = 8, L_3d = 10) => 0.0,
               (Ni_3d = 9, L_3d = 9)  => Delta])

es_xas = onsite_energies(m;
    U       = (Ni_3d = Udd,),
    pairs   = ((:Ni_2p, :Ni_3d) => Upd,),
    anchors = [(Ni_2p = 6, Ni_3d = 8, L_3d = 10) => 0.0,
               (Ni_2p = 6, Ni_3d = 9, L_3d = 9)  => Delta,
               (Ni_2p = 5, Ni_3d = 9, L_3d = 10) => 0.0])

H_common = coulomb(m, :Ni_3d; U = Udd, F = (F2dd, F4dd)) +
           zeta_3d * LS(m, :Ni_3d) +
           tenDq  * Akm(m, :Ni_3d, :Oh, [0.6, -0.4]) +
           tenDqL * Akm(m, :L_3d,  :Oh, [0.6, -0.4]) +
           Veg  * hop(m, :Ni_3d, :L_3d, :Oh; irrep = :Eg)  +
           Vt2g * hop(m, :Ni_3d, :L_3d, :Oh; irrep = :T2g) +
           Bz * (2 * Sz(m, :Ni_3d) + Lz(m, :Ni_3d)) +
           Hz * Sz(m, :Ni_3d)

H_GS  = H_common + es_gs.Ni_3d * n(m, :Ni_3d) + es_gs.L_3d * n(m, :L_3d)
H_XAS = H_common +
        coulomb(m, :Ni_2p, :Ni_3d; U = Upd, F = (F2pd,), G = (G1pd, G3pd)) +
        zeta_2p * LS(m, :Ni_2p) +
        es_xas.Ni_2p * n(m, :Ni_2p) +
        es_xas.Ni_3d * n(m, :Ni_3d) +
        es_xas.L_3d  * n(m, :L_3d)

T = dipole(m, :Ni_2p => :Ni_3d)

# Separate initial (n_2p = 6) and intermediate (n_2p = 5) sectors only.
basis_gs    = basis(m, nshells(m, :Ni_2p) == 6, nshells(m, :Ni_3d) + nshells(m, :L_3d) == 18)
basis_xas_5 = basis(m, nshells(m, :Ni_2p) == 5, total(m) == 24)
@info "Separate-sector basis sizes" GS = length(basis_gs) XAS_5 = length(basis_xas_5)

gs = eigen(H_GS, basis_gs; n = 1)
@info "NiO ground state" Eg = round(gs.values[1]; digits = 6)

# Rectangular 120 × 190 dipole matrices and 120 × 120 core-hole Hamiltonian.
H_xas_5_sp = assemble(H_XAS, basis_xas_5)
T_rect     = [assemble(t, basis_xas_5, basis_gs) for t in T]

omega_grid = range(-15.0, 25.0; length = 801)
spec = xas(H_xas_5_sp, basis_xas_5, T_rect, gs;
           omega_grid = omega_grid, Gamma = 0.6, krylovdim = 200)

for (idx, name) in enumerate(("x", "y", "z"))
    χ = spec.tensor[idx, idx, :]
    out = hcat(collect(omega_grid), real.(χ), imag.(χ))
    writedlm(joinpath(@__DIR__, "nio_xas_compact_$name.txt"), out)
    @info "Polarisation $name" peak = round(maximum(-imag.(χ)); digits = 6) ω_at_peak = omega_grid[argmax(-imag.(χ))]
end

I_iso = (polarise(spec, [1, 0, 0]) .+ polarise(spec, [0, 1, 0]) .+ polarise(spec, [0, 0, 1])) ./ 3
@info "Isotropic peak" peak = round(maximum(I_iso); digits = 6) ω_at_peak = omega_grid[argmax(I_iso)]
@info "Done. XAS spectra written to nio_xas_compact_{x,y,z}.txt next to this script."
