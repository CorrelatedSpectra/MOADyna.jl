@testset "XAS response against Lanczos and an analytic pole" begin
    s = FermionSite{2}(:s)
    b = basis(Hilbert(:s => s))
    H = assemble(-1.0n(s, 1) + 4.0n(s, 2), b)
    T = cdag(s, 2)*c(s, 1)
    A = (assemble(T, b),)
    θ, ω, Γ = [0.], collect(-1.:0.25:8.), 0.2
    gm = G.AffineModel([H], G.AffineMap([1.], zeros(1,1)), [:x])
    model = G.XASGradientModel(gm, gm, A, A, sparse(I, 4, 4), ω; Γ)
    C = vec(G.xas_response_C(model, θ))
    res = xas(H, b, T, [0., 1., 0., 0.]; ω_grid=ω, Γ, Eg=-1.)
    ref = inv.(ω .- 5 .+ im*Γ/2)
    @test maximum(abs, C - res.tensor) < 1e-8
    @test maximum(abs, C - ref) < 1e-8
    @test maximum(abs, vec(G.spectrum(model, θ)) + imag(ref) ./ π) < 1e-8
end

@testset "Ni d⁸ to 2p⁵d⁹ absorption" begin
    m = ShellModel([:Ni_2p, :Ni_3d])
    bg = basis(m, nshells(m, :Ni_2p) == 6, nshells(m, :Ni_3d) == 8)
    bf = basis(m, nshells(m, :Ni_2p) in 5:6, total(m) == 14)
    @test (length(bg), length(bf)) == (45, 105)
    H = coulomb(m, :Ni_3d; U=0., F=(5.,3.)) +
        0.8Akm(m, :Ni_3d, :Oh, [0.6,-0.4]) + LS(m, :Ni_2p) +
        5.0n(m, :Ni_2p) + 0.05Sz(m, :Ni_3d)
    T = dipole(m, :Ni_2p => :Ni_3d)
    E = sparse([get_index(bf, get_state(bg, i)) for i in 1:length(bg)],
               1:length(bg), ones(length(bg)), length(bf), length(bg))
    cmap = G.AffineMap([1.], zeros(1,1))
    gm = G.AffineModel([assemble(H, bg)], cmap, [:x])
    fm = G.AffineModel([assemble(H, bf)], cmap, [:x])
    θ, Γ, ω = [0.], 0.6, collect(range(-8., 14.; length=45))
    E0, ψ, gap = G.groundstate(gm, θ)
    @test gap > 1e-6 && E*ψ ≈ embed(ψ, bg => bf)
    @test norm(E'*E - I) < 1e-12
    ops = map(t -> assemble(t, bf), T)
    model = G.XASGradientModel(gm, fm, ops, ops, E, ω; Γ)
    C = G.xas_response_C(model, θ)
    scalar = [xas(only(fm.terms), bf, t, E*ψ; ω_grid=ω, Γ, Eg=E0,
                  krylovdim=length(bf), reorth=:full, tol=0.) for t in T]
    @test maximum(norm(C[k,k,:] - r.tensor, Inf) for (k,r) in enumerate(scalar)) < 1e-6
    S = G.spectrum(model, θ)
    @test maximum(norm(S[k,k,:] - polarise(r)/π, Inf) for (k,r) in enumerate(scalar)) < 1e-6
    ε = [1., -im, 0.]/sqrt(2)
    circular = xas(only(fm.terms), bf, T, ψ; initial_basis=bg, Eg=E0, ω_grid=ω, Γ,
                   krylovdim=length(bf), reorth=:full, tol=0.)
    @test vec(G.spectrum(model, θ; polarisation=ε)) ≈ polarise(circular, ε)/π atol=1e-6
end
