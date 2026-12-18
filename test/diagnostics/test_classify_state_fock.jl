using Test
using MOADyna
using LinearAlgebra: norm

@testset "Spatial symmetry of many-body states" begin
    G = pointgroup(:Oh)
    m = ShellModel(:Ni_3d)
    H = coulomb(m, :Ni_3d; U=0.0, F=(11.14, 6.87)) + Akm(m, :Ni_3d, :Oh, [0.6, -0.4])
    gs = eigen(H, m; restrictions=nshells(m, :Ni_3d) == 8, n=3)
    @test maximum(abs, diff(gs.values)) < 1e-6
    @test all(1:3) do i
        res = classify_state(gs, m, G; state=i)
        res.dominant_IR == :A2g && isapprox(res.dominant_weight, 1; atol=1e-6)
    end

    # One d electron gives Eg ⊕ T2g for each spin.
    b = basis(m, nshells(m, :Ni_3d) == 1)
    @test length(b) == 10
    χ = zeros(ComplexF64, length(G.elements))
    for i in 1:length(b)
        ei = zeros(ComplexF64, length(b))
        ei[i] = 1
        χ .+= MOADyna.Diagnostics._lift_matrix_elements(ei, b, m, G)
    end
    @test Dict(classify_subspace(χ, G)) == Dict(:Eg => 2, :T2g => 2)

    for (tag, count) in ((:Ni_3d, 10), (:H_1s, 2))
        model = ShellModel(tag)
        filled = basis(model, nshells(model, tag) == count)
        res = classify_state(ComplexF64[1], filled, model, G; tol=0)
        @test res.dominant_IR == :A1g && isapprox(res.dominant_weight, 1; atol=1e-8)
    end
    @test_throws DimensionMismatch classify_state([1.0], b, m, G)
    @test_throws ArgumentError classify_state(zeros(length(b)), b, m, G)
    @test_throws ArgumentError classify_state(ones(length(b)), b, ShellModel(:H_1s), G)
end

@testset "Spectator bath across packed words" begin
    m = ShellModel(:H_1s)
    bath = FermionSite{65}(:bath)
    h = Hilbert(:bath => bath) ⊗ m.hilbert
    b = basis(h, n_fermion([bath]) == 1, nshells(m, :H_1s) == 2)
    @test b.nwords == 2 && length(b) == 65
    ψ = ones(length(b)) / sqrt(length(b))
    @test classify_state(ψ, b, m, pointgroup(:Oh)).dominant_weight ≈ 1
    @test only(configuration_weights(ψ, b, m; group_by=(:H_1s,))).second ≈ 1
end

@testset "Selected determinants and projected symmetry weight" begin
    m = ShellModel(:H_1s, :Ni_3d)
    s, d = site_of(m, :H_1s), site_of(m, :Ni_3d)
    r = n_fermion(m.hilbert) == 1
    full = basis(m, r)
    seed = MOADyna.Bases._selected_basis(full, UInt64[1,4]; restrictions=r)
    H = -n(s, 1) + 1e-5add_hc(cdag(s, 1) * c(d, 1))
    sel = selected_eigen(H, seed; restrictions=r, max_states=2, n=2)
    G = pointgroup(:Oh)
    @test classify_state(sel, m, G).dominant_IR == :A1g
    @test_throws ErrorException classify_state(sel, m, G; tol=1e-12)
    @test_throws ErrorException classify_state(sel, m, G; state=2)
    @test first(configuration_weights(sel, m; group_by=(:H_1s,))).first == (H_1s=1,)
    ops = ["n" => n(s, 1)]
    @test expectation_table(sel, ops) == expectation_table(sel.eigen, sel.basis, ops)
    @test_throws ArgumentError configuration_weights(sel, full, m; group_by=(:H_1s,))
    @test_throws ArgumentError classify_state(sel, full, m, G)

    # A rotation about y mixes each m=±1 orbital with m=0, but leaves p_y invariant.
    p = ShellModel(:O_2p)
    r = n_fermion(p.hilbert) == 1
    b = MOADyna.Bases._selected_basis(basis(p, r), UInt64[1, 16]; restrictions=r)
    Y = rotate(pointgroup(:C3), [1 0 0; 0 0 1; 0 -1 0])
    @test classify_state([1.0, 1.0], b, p, Y).dominant_weight ≈ 1
    @test_throws ErrorException classify_state([1.0, -1.0], b, p, Y)
end
