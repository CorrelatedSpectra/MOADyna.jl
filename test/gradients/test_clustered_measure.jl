function _cluster_fixture(; ω_grid = collect(range(0.0, 7.0; length = 141)))
    names = [:t]
    Dg = Matrix{ComplexF64}(Diagonal([0.0, 3.0]))
    g_model = G.AffineModel([Dg], G.AffineMap([1.0], zeros(1, 1)), names)

    M0f = Matrix{ComplexF64}(Diagonal([1.0, 1.0, 5.0, 6.0]))
    M1f = Matrix{ComplexF64}(Diagonal([1.0, 0.0, 0.0, 0.0]))
    f_model = G.AffineModel([M0f, M1f], G.AffineMap([1.0, 0.0], reshape([0.0, 1.0], 2, 1)),
                            names)

    Emb = ComplexF64[1 0; 0 1; 0 0; 0 0]                 # 4×2 isometry
    Xw  = ComplexF64[0.5, 1.0, 1.0, 0.8]
    T = zeros(ComplexF64, 4, 4); T[:, 1] = Xw; T[1, :] = conj(Xw)
    model = G.XASGradientModel(g_model, f_model, (T,), (T,), Emb, ω_grid; Γ = 0.3)
    return model, Xw
end

function _analytic_S(ω_grid, Xw, εf, Γ)
    w = abs2.(Xw)
    return [(-1 / π) * imag(sum(w ./ (ω + im * Γ / 2 .- εf))) for ω in ω_grid]
end

@testset "Spectral moments in fixed windows" begin
    model, Xw = _cluster_fixture()
    Γ = model.Γ

    win = G.freeze_windows(model, [0.0]; cluster_tol = 0.2, pad = 0.22)
    @test length(win) == 3                                   # {1,1}, {5}, {6}
    @test all(w -> collect(w.members) == findall(x -> w.lo <= x <= w.hi, model.ω_grid), win)
    @test isapprox(win[1].center, 1.0; atol = 0.1)
    model_short, _ = _cluster_fixture(ω_grid = collect(range(0.0, 3.0; length = 61)))
    @test_throws ArgumentError G.freeze_windows(model_short, [0.0]; cluster_tol = 0.2, pad = 0.22)
    model_coarse, _ = _cluster_fixture(ω_grid = collect(0.0:1.0:7.0))
    @test_throws ArgumentError G.freeze_windows(model_coarse, [0.0]; cluster_tol = 0.2, pad = 0.3)

    clusters = G.spectral_clusters(model, [0.0], win)
    @test length(clusters) == 3
    εf0 = [1.0, 1.0, 5.0, 6.0]
    Sana = _analytic_S(model.ω_grid, Xw, εf0, Γ)
    ω = model.ω_grid
    mem = win[2].members; a, b = first(mem), last(mem)
    wloc = [i == a ? (ω[a+1] - ω[a]) / 2 :
            i == b ? (ω[b] - ω[b-1]) / 2 :
            (ω[i+1] - ω[i-1]) / 2 for i in mem]
    m0_ana = sum(wloc[k] * Sana[mem[k]] for k in eachindex(mem))
    @test isapprox(clusters[2].moment0[1, 1], m0_ana; atol = 1e-9)
    m1_ana = sum(wloc[k] * (ω[mem[k]] - win[2].center) * Sana[mem[k]] for k in eachindex(mem))
    @test isapprox(clusters[2].moment1[1, 1], m1_ana; atol = 1e-9)
    @test isapprox(sum(wloc), ω[b] - ω[a]; atol = 1e-12)
    @test clusters[2].width == win[2].hi - win[2].lo
    @test clusters[2].members == win[2].members

    M = ComplexF64[1 0.3im 0 0.2; -0.1 1 0.4im 0; 0 0.2 1 0.5im; 0.3 0 0.1 1]
    W = Matrix(qr(M).Q)
    @test norm(W' * W - I) < 1e-10
    fm = model.f_model
    transformed = G.AffineModel([W*H*W' for H in fm.terms], fm.cmap, fm.names)
    T = W * only(model.A) * W'
    rotated = G.XASGradientModel(model.g_model, transformed, (T,), (T,), W*model.embedding, ω; Γ)
    cl2 = G.spectral_clusters(rotated, [0.], win)
    @test maximum(norm(x.moment0-y.moment0) for (x,y) in zip(cl2, clusters)) < 1e-9
    @test maximum(norm(x.moment1-y.moment1) for (x,y) in zip(cl2, clusters)) < 1e-9

    # The first pole exits its reference window by t=0.6. Membership stays fixed.
    function errors(t)
        δ = 1e-5
        d = G.spectral_clusters_jvp(model, [t], [1.], win)
        p = G.spectral_clusters(model, [t+δ], win)
        m = G.spectral_clusters(model, [t-δ], win)
        return maximum(max(norm(x.dmoment0 - (y.moment0-z.moment0)/(2δ)),
                           norm(x.dmoment1 - (y.moment1-z.moment1)/(2δ)))
                       for (x,y,z) in zip(d, p, m))
    end
    @test maximum(errors, (0., 0.6)) < 1e-6
    @test length(G.freeze_windows(model, [0.6]; cluster_tol=0.2, pad=0.22)) != length(win)
end
