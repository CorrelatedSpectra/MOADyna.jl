using Test
using LinearAlgebra
using MOADyna

function _complex_fermion_fixture()
    s = FermionSite{2}(:s)
    hilbert = Hilbert(:s => s)
    b = basis(hilbert, n_fermion(hilbert) ∈ 0:2)
    h = ComplexF64[0 im; -im 0]
    hopping = im * cdag(s, 1) * c(s, 2) - im * cdag(s, 2) * c(s, 1)
    H = assemble(hopping, b)
    F = eigen(Hermitian(Matrix(H)))
    ops = [c(s, 1), c(s, 2), cdag(s, 1), cdag(s, 2)]
    # The two nonzero eigenvalues belong to the one-particle sector.
    return (; s, h, b, H, ops, energies=F.values[[1, end]],
            states=[F.vectors[:, 1], F.vectors[:, end]])
end

function _complex_fermion_gf(f; Γ=0.0, kwargs...)
    return correlator(f.H, f.b, f.ops;
        channel=:both, addition_indices=[3, 4], removal_indices=[1, 2], Γ,
        krylovdim=length(f.b), reorth=:full, tol=1e-13, deflate_tol=1e-13,
        kwargs...)
end

@testset "Canonical complex-orbital Green function" begin
    f = _complex_fermion_fixture()
    gf = _complex_fermion_gf(f; state=f.states[1], Eg=f.energies[1])
    zs = (0.3 + 0.2im, -1.4 + 0.1im, 2.0 + 0.5im)
    P = to_pole(gf)
    @test maximum(norm(gf(z) - (z * I - f.h) \ I) for z in zs) < 1e-12
    @test maximum(norm(P(z) - gf(z)) for z in zs) < 1e-12
    ωs, Γ = [-1.4, 0.3, 2.0], 0.2
    grid = to_grid(gf, ωs; Γ)
    @test all(grid(ω) ≈ ((ω + im*Γ/2)*I - f.h) \ I for ω in ωs)
    rem = GreensFunction(nothing, gf.removal)
    @test rem(0.3im) ≈ transpose(gf.removal(0.3im))
    @test to_grid(rem, ωs; Γ).data ≈ permutedims(to_grid(gf.removal, ωs; Γ).data, (2, 1, 3))

    thermal = _complex_fermion_gf(f; T=0.7, ensemble_states=f.states,
        ensemble_energies=f.energies, form=:pole, Γ)
    thermal_grid = to_grid(thermal, ωs)
    @test all(thermal(ω) ≈ ((ω + im*Γ/2)*I - f.h) \ I for ω in ωs)
    @test all(thermal_grid(ω) ≈ ((ω + im*Γ/2)*I - f.h) \ I for ω in ωs)
end

@testset "GF pole conversion preserves nearby frequencies" begin
    p, q = 1.0, 1.0 + 5e-13
    add = PoleResponse(zeros(1, 1), [p], [fill(3.0, 1, 1)], 0.0, 0.0)
    rem = PoleResponse(zeros(1, 1), [q], [fill(4.0, 1, 1)], 0.0, 0.0)
    poles = to_pole(GreensFunction(add, rem))
    @test poles.poles == [p, q]
    @test sum(e*r[1] for (e, r) in zip(poles.poles, poles.residues)) == 3p + 4q
end
