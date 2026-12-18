@testset "XAS complex response and directional derivatives" begin
    model, θ = _gradient_fixture()
    (; g_model, f_model, A, B, embedding, ω_grid, Γ) = model
    Hg, Hf = G.hamiltonian(g_model, θ), G.hamiltonian(f_model, θ)
    F = eigen(Hermitian(Hg))
    E0, ψ = F.values[1], F.vectors[:,1]
    levels = F.vectors[:,2:end]
    sources(ops, v) = stack(op * (embedding*v) for op in ops)
    XA, XB = sources(A, ψ), sources(B, ψ)
    resolvents = [inv((ω + E0 + im*Γ/2)*I - Hf) for ω in ω_grid]
    C = G.xas_response_C(g_model, f_model, A, B, embedding, θ, ω_grid; Γ)
    @test size(C) == (2, 1, 4)
    @test maximum(abs, C - stack(XA' * R * XB for R in resolvents)) < 1e-9

    # Independent sum over excited initial states in the parallel-transport gauge.
    function dense_derivative(v)
        dHψ = G.dhamiltonian(g_model, θ, v) * ψ
        dE = real(dot(ψ, dHψ))
        dψ = levels * ((levels' * dHψ) ./ (E0 .- F.values[2:end]))
        dXA, dXB = sources(A, dψ), sources(B, dψ)
        dH = G.dhamiltonian(f_model, θ, v)
        return stack(dXA' * R * XB + XA' * R * dXB + XA' * R * (dH - dE*I) * R * XB
                     for R in resolvents)
    end
    dirs = _directions(θ)
    dC = stack(G.xas_response_jvp(model, θ, v) for v in dirs)
    @test all(x -> norm(x) > 1e-3, eachslice(dC; dims=4))
    @test maximum(abs, dC - stack(dense_derivative, dirs)) < 1e-8
    fd = stack(_central(t -> G.xas_response_C(model, t), θ, v) for v in dirs)
    @test maximum(abs, dC - fd) < 1e-6

    sparse_model = G.XASGradientModel(g_model, f_model, A, B, sparse(embedding), ω_grid; Γ)
    @test issparse(sparse_model.embedding) && G.xas_response_C(sparse_model, θ) ≈ C
    @test G.jacobian(sparse_model, θ) ≈ -imag.(dC) ./ π
    direct = G.XASGradientModel(g_model, f_model, map(a -> a*embedding, A),
                                map(b -> b*embedding, B), ω_grid; Γ)
    @test G.xas_response_C(direct, θ) ≈ C
    @test G.jacobian(direct, θ) ≈ G.jacobian(model, θ)
    deg = G.AffineModel([Diagonal([0., 1., 1., 2., 3., 4.])],
                        G.AffineMap([1.], zeros(1, 2)), [:a,:b])
    @test all(isfinite, G.xas_response_C(g_model, deg, A, B, embedding, θ, ω_grid; Γ))
    swapped = G.AffineModel(f_model.terms, f_model.cmap, [:b,:a])
    @test_throws ArgumentError G.XASGradientModel(g_model, swapped, A, B, embedding, ω_grid; Γ)
    @test_throws ArgumentError G.XASGradientModel(g_model, f_model, A, B, 2sparse(embedding), ω_grid; Γ)
    @test_throws DimensionMismatch G.XASGradientModel(g_model, f_model, A, B, ω_grid; Γ)
    @test_throws ArgumentError G.XASGradientModel(g_model, f_model, A, B, embedding, reverse(ω_grid); Γ)
end

@testset "Isolated doublet, rectangular transitions and circular polarisation" begin
    # Two identical orbital blocks have a persistent ground doublet.
    D = kron([0. 0.; 0. 2.], I(2))
    V = kron(ComplexF64[0.3 0.6im; -0.6im -0.4], I(2))
    cmap = G.AffineMap([1.,0.], [0.; 1.;;])
    gm = G.AffineModel([complex.(D), V], cmap, [:x])
    fm = G.AffineModel([[1. 0.; 0. 3.], [0.1 0.4; 0.4 -0.2]], cmap, [:x])
    ops = (ComplexF64[1 0 0 0.2im; 0 0.5 0.1 0], ComplexF64[0.2im 1 0.3 0; 0.8 0.2 0 0.4im])
    ω, Γ, θ = [-0.8, 0.2, 1., 2.9], 0.5, [0.35]
    model = G.XASGradientModel(gm, fm, ops, ops, nothing, ω; Γ, allow_degenerate=true)
    single = G.XASGradientModel(gm, fm, ops[1], ops[1], ω; Γ, allow_degenerate=true)
    @test vec(G.spectrum(single, θ)) ≈ G.spectrum(model, θ)[1,1,:]
    ε = [1., im]/sqrt(2)
    gs = G.groundstate_manifold(gm, θ)
    Hf = G.hamiltonian(fm, θ)
    T = ε[1]*ops[1] + ε[2]*ops[2]
    X = T * gs.U
    exact = [-imag(tr(X' * (((w + gs.E0 + im*Γ/2)*I - Hf) \ X))) / (2π) for w in ω]
    S, dS = G.spectrum_and_jvp(model, θ, [1.]; polarisation=ε)
    @test gs.g == 2 && vec(S) ≈ exact
    @test norm(S - G.spectrum(model, θ; polarisation=conj(ε))) > 1e-3
    fd = _central(t -> G.spectrum(model, t; polarisation=ε), θ, [1.])
    @test norm(dS) > 1e-3 && maximum(abs, fd - dS) < 1e-6
    @test vec(G.jacobian(model, θ; polarisation=ε)) ≈ vec(dS)
    _, pull = G.spectrum_with_pullback(model, θ; polarisation=ε)
    @test only(pull(S)) ≈ dot(S, fd) atol=1e-6

    # Even a tangent along the preserving axis cannot mask another splitting parameter.
    split = Diagonal([1., -1., 1., -1.])
    gm_cross = G.AffineModel([complex.(D), V, Matrix{ComplexF64}(split)],
                             G.AffineMap([1.,0.,0.], [0. 0.; 1. 0.; 0. 1.]), [:x,:b])
    fm_cross = G.AffineModel(fm.terms, G.AffineMap([1.,0.], [0. 0.; 1. 0.]), [:x,:b])
    crossing = G.XASGradientModel(gm_cross, fm_cross, ops, ops, ω; Γ, allow_degenerate=true)
    @test_throws ArgumentError G.spectrum_and_jvp(crossing, [θ[1], 0.], [1., 0.])
    @test_throws ArgumentError G.jacobian(crossing, [θ[1], 0.])
end

@testset "Only the physical Hamiltonian must be Hermitian" begin
    upper = [0. 1.; 0. 0.]
    good = G.AffineModel([upper, copy(upper')], G.AffineMap([1.,1.], zeros(2,1)), [:x])
    bad = G.AffineModel([upper], G.AffineMap([1.], zeros(1,1)), [:x])
    @test ishermitian(G.hamiltonian(good, [0.]))
    @test_throws ArgumentError G.groundstate(bad, [0.])
    @test_throws ArgumentError G.groundstate_manifold(bad, [0.])
    for (g, f) in ((bad, good), (good, bad))
        model = G.XASGradientModel(g, f, (upper,), (upper,), [0.1]; Γ=0.4)
        @test_throws ArgumentError G.spectrum(model, [0.])
        @test_throws ArgumentError G.jacobian(model, [0.])
    end
end
