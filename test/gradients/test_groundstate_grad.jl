@testset "Ground-state derivatives and projected residual" begin
    model, θ = _gradient_fixture()
    gm = model.g_model
    E0, ψ, gap = G.groundstate(gm, θ)
    H = G.hamiltonian(gm, θ)
    @test gap > 1e-3 && norm(H * ψ - E0 * ψ) < 1e-10
    @test maximum(abs, imag.(ψ)) > 1e-6
    F = eigen(Hermitian(H))
    excited = F.vectors[:,2:end]
    dirs = _directions(θ)
    fd = [_central(t -> first(G.groundstate(gm, t)), θ, v) for v in dirs]
    @test maximum(abs, G.grad_E0(gm, θ, ψ) - fd) < 1e-6

    O = Diagonal([0., 1., 2., 3.])
    expectation(t) = (x = G.groundstate(gm, t)[2]; real(dot(x, O*x)))
    derivatives = stack(G.sternheimer_dψ0(gm, θ, E0, ψ, v) for v in dirs)
    sources = stack(G.dhamiltonian(gm, θ, v)*ψ for v in dirs)
    exact = excited * ((excited' * sources) ./ (E0 .- F.values[2:end]))
    @test all(x -> norm(x) > 1e-3, eachcol(derivatives))
    @test norm(derivatives - exact) < 1e-8
    @test norm(ψ' * derivatives) < 1e-9
    @test norm((H - E0*I)*derivatives + sources - ψ*(ψ'*sources)) < 1e-8
    @test 2real.(derivatives' * (O*ψ)) ≈ [_central(expectation, θ, v) for v in dirs] atol=1e-5
    @test_throws ArgumentError G.groundstate(gm, θ; gap_tol=-1.)
    @test_throws ArgumentError G.groundstate(gm, θ; dense_max=1)
    @test_throws ArgumentError G.sternheimer_dψ0(gm, θ, E0, ψ, [1.,0.]; rtol=0.)
end

@testset "Energy gradient of a cubic d⁸ ion" begin
    m = ShellModel([:d])
    s = site_of(m, :d)
    b = basis(m, total(m) == 8, WeightedParticleCount([s], repeat([1, -1], 5)) == 2)
    terms = [coulomb(m, :d; U=1., F=(0.,0.)), coulomb(m, :d; U=0., F=(1.,0.)),
             coulomb(m, :d; U=0., F=(0.,1.)), Akm(m, :d, :Oh, [0.6, -0.4])]
    cmap = G.AffineMap([5., 0., 0., 0.], [0. 0.; 10. 0.; 6.2 0.; 0. 1.])
    ion(space) = G.AffineModel([assemble(op, space) for op in terms], cmap, [:r, :TenDq])
    θ = [0.8, 1.]
    model = ion(b)
    _, ψ, gap = G.groundstate(model, θ)
    @test gap > 1e-3
    fd = [_central(t -> first(G.groundstate(model, t)), θ, v) for v in _directions(θ)]
    @test maximum(abs, G.grad_E0(model, θ, ψ) - fd) < 1e-6
    @test_throws ArgumentError G.groundstate(ion(basis(m, total(m) == 8)), θ)
end
