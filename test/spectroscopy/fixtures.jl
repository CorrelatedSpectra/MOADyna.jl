using Test, LinearAlgebra, SparseArrays, MOADyna
using MOADyna.Spectroscopy: DEFAULTS, LanczosChunk

function _two_level_spectrum()
    s = FermionSite{2}(:s)
    b = basis(Hilbert(:s => s))
    H = assemble(-1.0n(s, 1) + 4.0n(s, 2), b)
    op = cdag(s, 2) * c(s, 1)
    return (; s, b, H, op, ψ=[0., 1., 0., 0.], Eg=-1., peak=5.)
end

function _three_level_spectrum(; εi=5., εf=2.)
    s = FermionSite{3}(:s)
    b = basis(Hilbert(:s => s), n_fermion([s]) == 1)
    H = assemble(εi * n(s, 2) + εf * n(s, 3), b)
    incoming = cdag(s, 2) * c(s, 1)
    outgoing = cdag(s, 2) * c(s, 3)
    return (; s, b, H, incoming, outgoing, ψ=[1., 0., 0.], Eg=0., εi, εf)
end

function _spectroscopy_dimer()
    s = FermionSite{4}(:s)
    h = Hilbert(:s => s)
    b = basis(h, n_fermion(h) == 2, WeightedParticleCount([s], [1, -1, 1, -1]) == 0)
    up = cdag(s, 1) * c(s, 3)
    hop = up + cdag(s, 2) * c(s, 4)
    repulsion = n(s, 1) * n(s, 2) + n(s, 3) * n(s, 4)
    H = assemble(4.0repulsion - hop - hop', b)
    current = im * (up - up')
    density = n(s, 1) - n(s, 3)
    E = eigen(Hermitian(Matrix(H)))
    return (; s, b, H, current, density, E, ψ=E.vectors[:, 1], Eg=E.values[1])
end
