using LinearAlgebra

@testset "Hubbard dimer addition and removal against a sector-resolved Lehmann sum" begin
    # Half filling, with modes (1↑, 1↓, 2↑, 2↓) and spin-up probes at both sites.
    f = FermionSite{4}(:s)
    h = Hilbert(:s => f)
    t, U = 1.0, 4.0
    hop = -t * (cdag(f,1)*c(f,3) + cdag(f,2)*c(f,4))
    H = hop + hop' + U * (n(f,1)*n(f,2) + n(f,3)*n(f,4))
    ops = [c(f,1), c(f,3), cdag(f,1), cdag(f,3)]
    spin = WeightedParticleCount([f], [1,-1,1,-1])
    initial = basis(h, n_fermion(h) == 2, spin == 0)
    full = basis(h, n_fermion(h) ∈ 1:3, spin ∈ -1:1)
    H2 = assemble(H, initial)
    F = eigen(Hermitian(Matrix(H2)))
    Eg, ψ = first(F.values), F.vectors[:, 1]
    @test Eg ≈ U/2 - sqrt((U/2)^2 + 4t^2) atol=1e-12
    state = embed(ψ, initial => full)
    @test norm(state) ≈ 1.0 atol=1e-12

    Γ = 0.05
    gf = correlator(assemble(H, full), full, ops; Γ, state, Eg,
                    channel=:both, addition_indices=3:4, removal_indices=1:2,
                    krylovdim=length(full), reorth=:full, tol=1e-13, deflate_tol=1e-13)
    @test gf isa GreensFunction && gf.addition.sign == 1 && gf.removal.sign == -1
    # Projecting to the initial sector alone must suppress every charged source.
    @test_throws r"addition.*rank zero" correlator(H2, initial, ops[3:4]; Γ, state=ψ, Eg, channel=:addition)
    @test_throws r"removal.*rank zero" correlator(H2, initial, ops[1:2]; Γ, state=ψ, Eg, channel=:removal)

    # Diagonalize N±1 separately, so that accidental degeneracy across sectors
    # cannot mix the addition and removal eigenvectors.
    function lehmann(sign, operators)
        target = basis(h, n_fermion(h) == 2 + sign)
        E = eigen(Hermitian(Matrix(assemble(H, target))))
        right = stack(op -> E.vectors' * (assemble(op, target, initial) * ψ), operators)
        left = stack(op -> vec(ψ' * assemble(op', initial, target) * E.vectors), operators)
        residues = [left[k, :] * transpose(right[k, :]) for k in eachindex(E.values)]
        return (; poles=sign .* (E.values .- Eg), residues)
    end
    add = lehmann(1, ops[3:4])
    rem = lehmann(-1, ops[1:2])
    @test length(add.poles) == length(rem.poles) == 4
    response(ref, w) = sum(r / (w - e + im*Γ/2) for (e, r) in zip(ref.poles, ref.residues))
    @test abs(response(add, 0.)[1, 2]) > 1e-3

    ω = range(-4., 4.; length=200)
    Gadd = stack(w -> response(add, w), ω)
    Grem = stack(w -> transpose(response(rem, w)), ω)
    @test maximum(abs, to_grid(gf, ω).data - (Gadd + Grem)) < 1e-10
    @test maximum(abs, stack(gf.addition, ω) - Gadd) < 1e-10
    @test maximum(abs, stack(w -> transpose(gf.removal(w)), ω) - Grem) < 1e-10

    # Compare both resolved energies and the full 2×2 orbital residues.
    function significant(P, tol)
        indices = findall(r -> norm(r) > tol, P.residues)
        return sort(indices; by=i -> P.poles[i])
    end
    @test all(((gf.addition, add), (gf.removal, rem))) do (channel, ref)
        P = to_pole(channel)
        i, j = significant(P, 1e-9), significant(ref, 1e-12)
        length(i) == length(j) == 2 && maximum(abs, P.poles[i] - ref.poles[j]) < 1e-10 &&
            maximum(norm(P.residues[a] - ref.residues[b]) for (a,b) in zip(i,j)) < 1e-10
    end
end
