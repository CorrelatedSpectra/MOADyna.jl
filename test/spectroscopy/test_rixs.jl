@testset "RIXS resolvents" begin
    (; b, H, incoming, outgoing, ψ, Eg, εi, εf) = _three_level_spectrum()
    ωi, ωf = 3.:0.1:7., -1.:0.05:5.
    args = (; ω_in_grid=ωi, ω_out_grid=ωf, Γ_intermediate=0.5, Γ_final=0.05)
    result = rixs(H, H, b, incoming, outgoing, ψ; args..., Eg)
    reference = inv.(abs2.(ωi .- εi .+ 0.25im)) * transpose(inv.(ωf .- εf .+ 0.025im))
    @test result.tensor ≈ reference rtol=1e-12
    @test length(result.chunks) == length(ωi)
    @test all(c.ω_in_index == k && c.ψ_index == 1 for (k,c) in enumerate(result.chunks))
    @test result.metadata[:converged] == all(c -> c.converged, result.chunks)
    full = rixs(H, H, b, incoming, outgoing, ψ; args..., Eg, reorth=:full)
    @test full.metadata[:converged] && isapprox(full.tensor, reference; rtol=1e-12)
    E = eigen(Hermitian(Matrix(H)))
    @test rixs(H, H, b, incoming, outgoing, E; omega_in_grid=ωi, omega_out_grid=ωf,
               Gamma_intermediate=0.5, Gamma_final=0.05).tensor ≈ reference
    auto = rixs(H, H, b, incoming, outgoing, ψ; Eg, Γ_intermediate=0.5)
    ai, af = auto.ω_grid
    i, j = Tuple(argmax(polarise(auto)))
    @test abs(ai[i]-εi) <= step(ai) && abs(af[j]-εf) <= step(af)
    @test_throws ArgumentError rixs(H, H, b, incoming, outgoing, ψ; Eg, ω_in_grid=ωi, Γ_final=-1.)
end

@testset "RIXS intermediate convergence" begin
    (; s, b, H, incoming, ψ, Eg) = _three_level_spectrum(; εf=6.)
    Hi = H + assemble(cdag(s, 2)*c(s, 3) + cdag(s, 3)*c(s, 2), b)
    ωi, ωf = 4.5:0.5:5.5, 0.:0.1:0.2
    args = (; Γ_intermediate=0.5, Γ_final=0.05, Eg, reorth=:full, ω_out_grid=ωf)
    run(input, k; grid=ωi) = rixs(H, Hi, b, incoming, incoming, input;
                                   args..., ω_in_grid=grid, krylovdim=k)
    short = run(ψ, 1)
    limited = (short, run(ψ, 1; grid=:auto), run([ψ, ψ/2], 1))
    @test all(r -> all(c -> c.converged, r.chunks) && !r.metadata[:converged], limited)

    op = assemble(incoming, b)
    reference = similar(short.tensor)
    for (i, wi) in enumerate(ωi)
        X = op' * (((wi + 0.25im)*I - Matrix(Hi)) \ (op*ψ))
        for (j, wf) in enumerate(ωf)
            reference[i,j] = dot(X, ((wf + 0.025im)*I - Matrix(H)) \ X)
        end
    end
    @test norm(short.tensor - reference) / norm(reference) > 0.1
    complete = run(ψ, 3)
    @test complete.metadata[:converged] && isapprox(complete.tensor, reference; rtol=1e-12)
end

@testset "RIXS common incident window and dark nodes" begin
    s = FermionSite{4}(:s)
    b = basis(Hilbert(:s => s), n_fermion([s]) == 1)
    H = assemble(5.0n(s, 3) + 12.0n(s, 4), b)
    op = cdag(s, 3)*c(s, 1) + cdag(s, 4)*c(s, 2)
    states = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]
    r = rixs(H, H, b, op, op, states; Eg=0., ω_out_grid=[0.], Γ_intermediate=0.3)
    grid = first(r.ω_grid)
    @test first(grid) < 5 < 12 < last(grid)
    @test [grid[argmax(-imag.(r.tensor[i,:,1]))] for i in 1:2] ≈ [5., 12.]
    @test iszero(r.tensor[3,:,:])

    # At zero detuning the two intermediate poles cancel exactly.
    pair = FermionSite{2}(:pair)
    b2 = basis(Hilbert(:pair => pair), n_fermion([pair]) == 1)
    h = sparse([0. 1.; 1. 0.])
    P = Diagonal([1., 0.])
    node = rixs(h, h, b2, P, P, [1., 0.]; Eg=0., ω_in_grid=[-0.5, 0., 0.5],
                Γ_intermediate=0., ω_out_grid=[1.])
    @test iszero(node.tensor[2,1]) && !iszero(node.tensor[1,1]) && !iszero(node.tensor[3,1])
end
