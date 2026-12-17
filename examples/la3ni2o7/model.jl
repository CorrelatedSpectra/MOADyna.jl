using MOADyna
using LinearAlgebra
using DelimitedFiles

"""Read the supplied 31-orbital La₃Ni₂O₇ Wannier model and orbital identities."""
function load_wannier(datadir)
    seed = joinpath(datadir, "model")
    geometry = read_wannier90(seed; interpolation=:plain)
    xyz = readdlm(seed * "_centres.xyz"; skipstart=2)
    cartesian = permutedims(Float64.(xyz[xyz[:, 1] .== "X", 2:4]))
    wrapped = geometry.lattice \ cartesian
    # Recover cell images from the earlier run; retain the current XYZ positions.
    centres = wrapped + round.(Int, geometry.centres - wrapped)
    model = read_wannier90(seed; centres, interpolation=:ws)
    orbital_atoms = vcat(fill(4, 5), fill(5, 5), repeat(collect(6:12); inner=3))
    return model, orbital_atoms
end

"""Select the two Ni sites and the oxygen atoms within `radius` Å of either."""
function bilayer_cluster(model, orbital_atoms; radius=2.5)
    A = model.lattice
    atoms = model.metadata[:atoms].positions
    sites = cluster_sites(A, atoms; centres=[4, 5], neighbors=6:12, radius)
    cluster = MOADyna.TightBinding.finite_cluster(model, sites, orbital_atoms)
    positions = reduce(hcat, [atoms[:, site] + A*collect(cell) for (cell, site) in sites])
    return cluster, positions
end

"""Keep both Ni d shells and the ten directly coupled ligands in WIEN2Wannier order."""
function reduced_cluster(cluster)
    rotated = ligand_basis(cluster, 1:10)
    length(rotated.direct) == 10 || error("this example requires ten independent ligand combinations")
    keep = 1:last(rotated.direct)
    return rotated.hamiltonian[keep, keep], rotated
end

"""Add atomic Ni interactions to the twenty-orbital double cluster (energies in eV)."""
function interacting_cluster(h; Udd=6.0, Upd=7.5, Delta=0.5, slater_scale=0.8)
    m = ShellModel([:Ni_2p, :NiA_3d, :NiB_3d, :LA_3d, :LB_3d])
    shells = (:NiA_3d, :NiB_3d, :LA_3d, :LB_3d)
    ed = (20Delta - 7*27Udd) / 35
    eL = (-15Delta + 7*8Udd) / 35
    cubic = copy(h)
    for (indices, mean_energy) in zip((1:5, 6:10, 11:15, 16:20), (ed, ed, eL, eL))
        shift = mean_energy - real(tr(cubic[indices, indices]))/5
        for i in indices
            cubic[i, i] += shift
        end
    end
    transform = to_real(m, shells; order=(:xy, :xz, :yz, :x2y2, :z2))
    spherical = transform * MOADyna.Shells.lift_spin(cubic) * transform'
    H_gs = onebody(spherical, m, shells; hermitian=true)
    Fdd = slater_scale .* (12.233, 7.597)
    for shell in (:NiA_3d, :NiB_3d)
        H_gs += coulomb(m, shell; U=Udd, F=Fdd) + 0.083LS(m, shell)
    end
    core_reference = -ed - 7Udd + 8Upd
    H_xas = H_gs + coulomb(m, :Ni_2p, :NiA_3d; U=Upd,
                           F=(slater_scale*7.720,), G=slater_scale .* (5.783, 3.290)) -
             6Upd*n(m, :NiA_3d) + 11.507LS(m, :Ni_2p) + core_reference
    T = dipole(m, :Ni_2p => :NiA_3d)
    ground = [nshells(m, :Ni_2p) == 6, total(m) == 41]
    excited = [nshells(m, :Ni_2p) == 5, total(m) == 41]
    return (; m, H_gs, H_xas, T, ground, excited, ed, eL, core_reference)
end
