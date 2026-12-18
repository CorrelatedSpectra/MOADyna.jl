using Test
using LinearAlgebra
using SparseArrays
import Logging
using MOADyna

@testset "Heisenberg dimer sources" begin
    s1, s2 = SpinSite{1//2}(:s1), SpinSite{1//2}(:s2)
    b = basis(Hilbert(:s1 => s1, :s2 => s2))
    H = assemble(S(s1) ⋅ S(s2), b)
    ops = [Sz(s1, -1//2) + Sz(s1, 1//2)]
    Γ = 0.05
    ω = range(-0.5, 2.; length=100)
    E = eigen(Hermitian(Matrix(H)))
    state, Eg = E.vectors[:, 1], E.values[1]
    source = assemble(only(ops), b) * state
    expected = [dot(source, ((w + Eg + im*Γ/2)*I - Matrix(H)) \ source) for w in ω]
    @test Eg ≈ -0.75
    L = correlator(H, b, ops; Γ)
    @test maximum(abs, vec(stack(L, ω)) - expected) < 1e-10
    @test maximum(abs, vec(correlator(H, b, ops, ops; Γ, ω, form=:grid).data) - expected) < 1e-10
    supplied = correlator(H, b, ops; Γ, state, Eg)
    X = reshape(source, :, 1)
    from_source = correlator(H, b, OperatorSum[]; Γ, state=nothing, Eg, source_block=X)
    @test all(maximum(abs, vec(to_grid(r, ω).data) - expected) < 1e-10
              for r in (supplied, from_source))

    @testset "Input contracts" begin
        run(; kwargs...) = correlator(H, b, ops; Γ, kwargs...)
        @test_throws ArgumentError correlator(H, b, ops, copy(ops); Γ)
        @test_throws ArgumentError run(channel=:unknown)
        @test_throws ArgumentError run(form=:unknown)
        @test_throws ArgumentError run(form=:grid)
        @test_throws ArgumentError run(; Eg)
        @test_throws ArgumentError run(; state)
        @test_throws ArgumentError run(; state, Eg, source_block=X)
        @test_throws ArgumentError run(state=nothing, source_block=X)
        @test_throws ArgumentError run(state=nothing)
        @test_throws DimensionMismatch run(state=state[1:2], Eg=Eg)
        @test_throws DimensionMismatch run(state=nothing, source_block=X[1:2,:], Eg=Eg)
        @test_throws ArgumentError correlator(H, b, OperatorSum[]; Γ)
        @test_throws ArgumentError correlator(H, b, OperatorSum[]; Γ, state, Eg)
        @test_throws "rank zero" run(state=nothing, source_block=zero(X), Eg=Eg)
    end

    @testset "Thermal population and truncation" begin
        thermal(; kwargs...) = correlator(H, b, ops; Γ, form=:pole, kwargs...)
        @test_throws ArgumentError thermal(T=-1.0)
        @test_throws "neutral" thermal(T=1.0, channel=:addition)
        @test_throws "neutral" thermal(T=1.0, channel=:both, addition_indices=[1])
        @test_throws ArgumentError thermal(T=1.0, form=:lanczos)
        @test_throws ArgumentError thermal(; T=1.0, state)
        @test_throws ArgumentError thermal(T=1.0, Eg=0.)
        @test_throws ArgumentError thermal(T=1.0, source_block=X)
        @test_throws ArgumentError thermal(T=1.0, form=:grid)
        @test_throws ArgumentError thermal(N_states=1)
        @test_throws ArgumentError thermal(degen_tol=1e-8)
        @test_throws ArgumentError thermal(T=1.0, degen_tol=0.0)
        @test_throws ArgumentError thermal(T=1.0, N_states=true)
        @test_throws ArgumentError thermal(T=1.0, N_states=0)

        cold = thermal(T=0.)
        @test maximum(abs, vec(stack(cold, ω)) - expected) < 1e-10
        @test_logs (:warn, r"Boltzmann") thermal(T=0.5, N_states=1)
        P = @test_logs min_level=Logging.Warn thermal(T=0.5)
        G = thermal(; T=0.5, form=:grid, ω)
        @test P isa PoleResponse && G isa GridResponse && G.data ≈ to_grid(P, ω).data
        @test_nowarn thermal(T=0.01, N_states=1, degen_tol=0.5)
        @test_throws "degenerate" thermal(T=0.5, N_states=1, degen_tol=1.5)
        @test_throws "degenerate" thermal(T=0.5, N_states=2)
        _, _, weights, E0 = MOADyna.Responses._thermal_states(H, b, 0.5, nothing, 1e-8)
        raw = exp.(-[0., 1., 1., 1.] ./ 0.5)
        @test E0 ≈ Eg && weights ≈ raw/sum(raw)
    end
end

@testset "Hubbard dimer density response" begin
    f = FermionSite{4}(:s)
    h = Hilbert(:s => f)
    b = basis(h, n_fermion(h) == 2, WeightedParticleCount([f], [1,-1,1,-1]) == 0)
    hop = cdag(f, 1)*c(f, 3) + cdag(f, 2)*c(f, 4)
    H = assemble(-(hop + hop') + 4.0*(n(f,1)*n(f,2) + n(f,3)*n(f,4)), b)
    op = n(f,1) + n(f,2)
    Γ = 0.05
    ω = range(-2., 6.; length=100)
    G = correlator(H, b, [op]; Γ, ω, form=:grid)
    E = eigen(Hermitian(Matrix(H)))
    X = assemble(op, b) * E.vectors[:, 1]
    expected = [dot(X, ((w + first(E.values) + im*Γ/2)*I - Matrix(H)) \ X) for w in ω]
    @test maximum(abs, vec(G.data) - expected) < 1e-10
end

@testset "Fermion channels, source precision and dark states" begin
    f = FermionSite{2}(:f)
    h = Hilbert(:f => f)
    b = basis(h)
    H = assemble(onebody([0. -1; -1 0], h), b)
    ops = [c(f,1), c(f,2), cdag(f,1), cdag(f,2)]
    Γ = 0.05
    run(; kwargs...) = correlator(H, b, ops; Γ, kwargs...)
    both(; kwargs...) = run(; channel=:both, kwargs...)
    indices = (; addition_indices=3:4, removal_indices=1:2)
    gf = both(; indices...)
    @test gf isa GreensFunction{Float64,LanczosResponse{Float64}}
    @test gf.addition.sign == 1 && gf.removal.sign == -1
    @test gf.addition.Eg == gf.removal.Eg ≈ -1.0
    @test size(gf) == (2, 2)
    @test both(addition_indices=3:4).removal === nothing
    @test both(removal_indices=[1]).addition === nothing
    @test run(channel=:addition, addition_indices=3:4)(0.) ≈ gf.addition(0.)
    @test run(channel=:removal, removal_indices=1:2)(0.) ≈ gf.removal(0.)
    @test_throws "explicit" both()
    @test_throws "explicit" both(addition_indices=Int[], removal_indices=Int[])
    @test_throws "duplicate" both(addition_indices=[1, 1])
    @test_throws "out-of-bounds" both(addition_indices=[5])
    @test_throws "overlap" both(addition_indices=[1], removal_indices=[1])
    @test_throws "unequal length" both(addition_indices=[1, 2], removal_indices=[3])
    @test_throws "single-channel only" both(state=nothing, source_block=ones(4, 1), Eg=0.)
    @test_throws ArgumentError run(channel=:addition, addition_indices=Int[])
    @test_throws ArgumentError run(channel=:removal, removal_indices=Int[])

    vacuum, full = [1.,0.,0.,0.], [0.,0.,0.,1.]
    @test_throws r"addition.*rank zero" run(channel=:addition, addition_indices=3:4, state=full, Eg=0.)
    @test_throws r"removal.*rank zero" run(channel=:removal, removal_indices=1:2, state=vacuum, Eg=0.)
    @test_throws "rank zero" both(addition_indices=[2], removal_indices=[1], state=vacuum, Eg=0.)
    @test all(((vacuum, 0.), (full, 1.))) do (ψ, _)
        R = both(; indices..., state=ψ, Eg=0.)
        P = both(; indices..., state=ψ, Eg=0., form=:pole)
        G = both(; indices..., state=ψ, Eg=0., form=:grid, ω=[0.])
        P.addition isa PoleResponse && G.removal isa GridResponse && R(0.) ≈ P(0.) ≈ G(0.)
    end

    complex_H = assemble(onebody(ComplexF64[0 im; -im 0], h), b)
    X = reshape([0., 1., 0., 0.], :, 1)
    L = correlator(complex_H, b, OperatorSum[]; Γ, state=nothing, source_block=X, Eg=0.)
    @test L isa LanczosResponse{ComplexF64} && L(0.) ≈ X' * ((im*Γ/2*I - Matrix(complex_H)) \ X)
    single = onebody(Float32[1 0; 0 0], h)
    active = OperatorSum[single, im*n(f,1), n(f,2)]
    channel(i) = correlator(Float32.(H), b, active; Γ, channel=:addition, addition_indices=[i])
    @test map(i -> eltype(channel(i)), 1:3) == [Float32, ComplexF64, Float64]
end

@testset "Dark thermal transitions retain their partition weight" begin
    f = FermionSite{1}(:f)
    b = basis(Hilbert(:f => f))
    H = assemble(n(f), b)
    # The vacuum is dark for n, yet contributes one to Z.
    P = correlator(H, b, [n(f)]; Γ=0.2, T=0.5, form=:pole)
    @test only(P(0.3)) ≈ inv((1 + exp(2)) * (0.3 + 0.1im))
    @test_throws "rank zero" correlator(H, b, [n(f)]; Γ=0.2, T=0., form=:pole)
    @test_throws "rank zero" correlator(H, b, [0.0*n(f)]; Γ=0.2, T=0.5, form=:pole)
end
