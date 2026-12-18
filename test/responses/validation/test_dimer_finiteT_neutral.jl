using LinearAlgebra
using Random: MersenneTwister

@testset "Thermal spin correlations on the Hubbard dimer" begin
    f = FermionSite{4}(:s)
    h = Hilbert(:s => f)
    U = 4.0
    hop = -(cdag(f,1)*c(f,3) + cdag(f,2)*c(f,4))
    interaction = U * (n(f,1)*n(f,2) + n(f,3)*n(f,4))
    b = basis(h, n_fermion(h) == 2)
    H = assemble(hop + hop' + interaction, b)
    ops = [0.5 * (n(f,1) - n(f,2)), 0.5 * (n(f,3) - n(f,4))]
    Γ = 0.1
    ω = [-3., -1., -0.2, 0., 0.5, 2.5]
    F = eigen(Hermitian(Matrix(H)))
    E, V = F.values, F.vectors
    @test length(b) == 6
    run(; kwargs...) = correlator(H, b, ops; Γ, form=:pole, kwargs...)
    weights(T) = normalize(exp.(-(E .- first(E)) ./ T), 1)

    # Direct thermal Lehmann sum over the six initial and six final states.
    A = [V' * assemble(op, b) * V for op in ops]
    function reference(T)
        ρ = weights(T)
        return [sum(ρ[m] * conj(A[i][n,m]) * A[j][n,m] / (w + E[m] - E[n] + im*Γ/2)
                    for m in eachindex(E), n in eachindex(E))
                for i in 1:2, j in 1:2, w in ω]
    end
    @test maximum(T -> maximum(abs, stack(run(; T), ω) - reference(T)), (0.5, 2., 5.)) < 1e-10
    @test maximum(abs, stack(run(T=1e-6), ω) - stack(run(), ω)) < 1e-8

    # Solve once per state, then sample those same responses at every frequency.
    states = [run(state=V[:,m], Eg=E[m]) for m in eachindex(E)]
    expected = sum(w * stack(P, ω) for (w, P) in zip(weights(1.), states))
    @test maximum(abs, stack(run(T=1.), ω) - expected) < 1e-10

    @testset "Triplet completeness and basis invariance" begin
        triplet = findall(e -> abs(e) < 1e-8, E)
        @test triplet == [2, 3, 4]
        @test_throws "degenerate" run(T=5., N_states=2)
        Q = Matrix(qr(randn(MersenneTwister(42), ComplexF64, 3, 3)).Q)
        rotated = complex.(V)
        rotated[:, triplet] = V[:, triplet] * Q
        P = run(T=5., ensemble_states=collect(eachcol(rotated)), ensemble_energies=E)
        @test maximum(abs, stack(P, ω) - reference(5.)) < 1e-10
    end

    @testset "Equal weights in a degenerate ground manifold" begin
        # For one electron without hopping all four states are degenerate.
        one_particle = basis(h, n_fermion(h) == 1)
        H1 = assemble(interaction, one_particle)
        probe = [ops[1] + 2ops[2]]
        P = correlator(H1, one_particle, probe; T=0., Γ, form=:pole)
        first_state = correlator(H1, one_particle, probe; Γ, form=:pole)
        # Eigenvalues ±1/2 and ±1 give mean square 5/8.
        expected = (5/8) ./ (ω .+ im*Γ/2)
        @test maximum(abs, vec(stack(P, ω)) - expected) < 1e-10
        @test maximum(abs, vec(stack(first_state, ω)) - expected) > 1e-3
    end
end
