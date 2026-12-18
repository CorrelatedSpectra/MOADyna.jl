using Test
using LinearAlgebra
using MOADyna

@testset "Thermal charged Green function of a half-filled Hubbard dimer" begin
    f = FermionSite{4}(:s)
    h = Hilbert(:s => f)
    hop = cdag(f, 1)*c(f, 3) + cdag(f, 2)*c(f, 4)
    H = -(hop + hop') + 4.0*(n(f,1)*n(f,2) + n(f,3)*n(f,4))
    ops = [c(f,1), c(f,3), cdag(f,1), cdag(f,3)]
    spin = WeightedParticleCount([f], [1,-1,1,-1])
    full = basis(h, n_fermion(h) ∈ 1:3, spin ∈ -1:1)
    initial = basis(h, n_fermion(h) == 2, spin == 0)
    F = eigen(Hermitian(Matrix(assemble(H, initial))))
    ψ = collect(eachcol(MOADyna.embed(F.vectors, initial => full)))
    Hfull = assemble(H, full)
    Γ, T = 0.05, 1.5
    ω = range(-6., 6.; length=160)
    ensemble = (; ensemble_states=ψ, ensemble_energies=F.values)
    both = (; channel=:both, addition_indices=3:4, removal_indices=1:2)
    run(; kwargs...) = correlator(Hfull, full, ops; Γ, ω, form=:grid, kwargs...)

    gf = run(; T, ensemble..., both...)
    @test gf isa GreensFunction{ComplexF64,GridResponse{ComplexF64,3}}
    states = [run(; state=v, Eg=e, both...) for (v, e) in zip(ψ, F.values)]
    raw = exp.(-(F.values .- first(F.values)) ./ T)
    weights = raw / sum(raw)
    reference = sum(w * to_grid(g, ω).data for (w, g) in zip(weights, states))
    @test maximum(abs, to_grid(gf, ω).data - reference) < 1e-9
    g0 = run(; T=0., ensemble..., both...)
    @test maximum(abs, to_grid(g0, ω).data - to_grid(first(states), ω).data) < 1e-9
    add = run(; T, ensemble..., channel=:addition, addition_indices=3:4)
    expected = sum(w * g.addition.data for (w, g) in zip(weights, states))
    @test maximum(abs, add.data - expected) < 1e-9
    @test_throws "neutral" run(; T, both...)
    @test_throws ArgumentError run(; ensemble..., both...)
    @test_throws ArgumentError run(; T, ensemble_states=ψ, both...)
    @test_throws DimensionMismatch run(; T, ensemble_states=ψ, ensemble_energies=F.values[1:2], both...)
end
