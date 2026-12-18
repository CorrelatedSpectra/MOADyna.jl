@testset "Fixed-source resolvent of the half-filled Hubbard dimer" begin
    sites = [FermionSite{2}(Symbol("s$i")) for i in 1:2]
    h = Hilbert(s.name => s for s in sites)
    b = basis(h, n_fermion(h) == 2, WeightedParticleCount(sites, [1,-1,1,-1]) == 0)
    hopping = sum(cdag(sites[1], σ) * c(sites[2], σ) for σ in (1,2))
    interaction = sum(n(s, 1) * n(s, 2) for s in sites)
    model = G.AffineModel([assemble(hopping + hopping', b), assemble(interaction, b)],
                          G.AffineMap(zeros(2), Matrix(I, 2, 2)), [:t, :U])
    θ = [1., 4.]
    X = normalize(ComplexF64[1., 0.5im, -0.3, 0.2])
    ω = [-2., 0.5, 3.]
    E0, Γ = 0., 0.1
    H = Matrix(G.hamiltonian(model, θ))
    resolvents = [inv((w + E0 + im*Γ/2)*I - H) for w in ω]
    response(t) = G.response_C(model, t, X, ω; E0, Γ)
    @test maximum(abs, response(θ) - [dot(X, R*X) for R in resolvents]) < 1e-9
    dirs = _directions(θ)
    dC = stack(G.response_jvp(model, θ, v, X, ω; E0, Γ) for v in dirs)
    ref = [dot(X, R * (G.dhamiltonian(model, θ, v) * (R*X))) for R in resolvents, v in dirs]
    @test maximum(abs, dC - ref) < 1e-9
    @test all(d -> norm(d) > 1e-3, eachcol(dC))
    @test maximum(abs, dC - stack(_central(response, θ, v) for v in dirs)) < 1e-6
    @test_throws ArgumentError G.response_C(model, θ, X, ω; E0, Γ=0.)
    @test_throws ArgumentError G.response_C(model, θ, X, [Inf]; E0, Γ)
    @test_throws DimensionMismatch G.response_C(model, θ, X[1:3], ω; E0, Γ)
    @test_throws ArgumentError G.response_jvp(model, θ, [1.,0.], X, ω; E0, Γ, rtol=0.)
end
