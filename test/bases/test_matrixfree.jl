using Test, MOADyna, LinearAlgebra, SparseArrays, Random

@testset "Matrix-free operator actions" begin
    rng = MersenneTwister(14)
    f = FermionSite{3}(:f)
    p = BosonSite{2}(:p)
    s = SpinSite{1}(:s)
    padding = FermionSite{64}(:padding)
    h = Hilbert(:f => f, :p => p, :padding => padding, :s => s)
    bb = basis(h, n_fermion([padding]) == 0)
    # The final spin chain can fail after changing the temporary state.
    H = (0.3 + 0.4im) * cdag(f, 3) * c(f, 1) * bdag(p) +
        (0.7 - 0.2im) * c(f, 2) * Splus(s, 0) + 0.9 * Sz(s, -1) + 0.2 +
        Splus(s, -1) + Sminus(s, 0) * Splus(s, 0) * Splus(s, -1)
    M = assemble(compile(H, bb), bb)
    X = randn(rng, ComplexF64, length(bb), 3)
    original_states = copy(bb.states)
    serial = matrixfree(H, bb; threaded=false)
    @test size(serial) == size(M)
    @test eltype(serial) === eltype(M)
    @test sparse(serial) ≈ M
    @test serial[3, 2] ≈ M[3, 2]
    @test !ishermitian(serial)
    @test matrixfree(compile(H, bb), bb; threaded=false) * X ≈ M * X
    threaded = matrixfree(H, bb; threaded=true)
    @test threaded * X ≈ serial * X ≈ M * X
    @test serial * X[:, 1] ≈ M * X[:, 1]
    @test serial' * X ≈ M' * X
    @test serial'' * X ≈ M * X
    combined = 0.4im * serial + (1.2 - 0.3im) * serial'
    reference = 0.4im * M + (1.2 - 0.3im) * M'
    @test combined * X ≈ reference * X
    @test combined' * X ≈ reference' * X
    Y = ones(ComplexF64, size(X))
    @test mul!(Y, threaded, X, 0.4im, -0.7) ≈ 0.4im * M * X .- 0.7
    fill!(Y, complex(NaN, NaN))
    @test mul!(Y, serial, X) ≈ M * X
    @test all(iszero, mul!(Y, serial, fill(complex(NaN, NaN), size(X)), 0, 0))
    task = Threads.@spawn threaded * X
    concurrent = threaded * X
    @test fetch(task) ≈ concurrent
    storage = zeros(ComplexF64, 2length(bb), 3)
    output = view(storage, 2:2:2length(bb), :)
    @test mul!(output, serial, X) ≈ M * X
    @test all(iszero, storage[1:2:end, :])
    @test bb.states == original_states

    # An independent two-mode matrix fixes signs, ordering and small coefficients.
    g = FermionSite{2}(:g)
    hg = Hilbert(:g => g)
    bg = basis(hg, n_fermion(hg) == 1)
    H2 = (0.2 + 0.3im) * cdag(g, 1) * c(g, 2) +
         (0.2 - 0.3im) * cdag(g, 2) * c(g, 1) + 1e-15 * n(g, 2)
    A2 = matrixfree(H2, bg)
    @test Matrix(A2) ≈ [0 0.2+0.3im; 0.2-0.3im 1e-15]
    @test ishermitian(A2)
    # Projection can make a globally non-Hermitian operator identically zero.
    @test ishermitian(matrixfree(c(g, 1), bg))
    occupied = basis(hg, n_fermion(hg) == 2)
    cancelled = matrixfree(1e308 * n(g, 1) - 1e308, occupied)
    @test cancelled * [2.0] == [0.0]
    @test nnz(sparse(cancelled)) == 0
    x = ones(ComplexF64, 2)
    @test (0.4im * A2 + (1.2 - 0.3im) * A2') * x ≈
        (0.4im * Matrix(A2) + (1.2 - 0.3im) * Matrix(A2)') * x
    @test_throws ArgumentError mul!(x, A2, x)
    @test_throws DimensionMismatch mul!(zeros(ComplexF64, 3), A2, x)
    @test_throws ArgumentError matrixfree(H2, bg; threaded=:invalid)
    @test_throws ArgumentError matrixfree(compile(H2, bg), basis(hg))

    # Creation maps the vacuum sector to the one-particle sector.
    vacuum = basis(hg, n_fermion(hg) == 0)
    # Projected-out coefficients need not have a representable sum.
    large = (typemax(Int) ÷ 2 + 1) // 1
    rational_terms = OperatorSum{Rational{Int}}()
    for mode in 1:2
        MOADyna.Algebra._push!(rational_terms, large, first(n(g, mode)).chain)
    end
    @test matrixfree(rational_terms, occupied, vacuum) * [2.0] == [0.0]
    @test nnz(sparse(matrixfree(rational_terms, occupied, vacuum))) == 0
    transition = cdag(g, 1) + 2im * cdag(g, 2)
    T = matrixfree(transition, bg, vacuum)
    @test assemble(transition, bg, vacuum) == assemble(compile(transition, vacuum), bg, vacuum) == sparse(T)
    @test_throws ArgumentError assemble(compile(transition, bg), bg, vacuum)
    @test size(T) == (2, 1)
    @test T * [3.0] ≈ [3.0, 6im]
    @test T' * [1.0, 2im] ≈ [5.0]
    @test Matrix(T') ≈ Matrix(T)'
    @test !ishermitian(T)
    other = FermionSite{2}(:other)
    different = basis(Hilbert(:other => other))
    @test_throws ArgumentError matrixfree(transition, bg, different)
    @test_throws ArgumentError assemble(transition, bg, different)
    empty_basis = basis(hg, n_fermion(hg) == 0, n_fermion(hg) == 1)
    @test size(matrixfree(H2, empty_basis) * zeros(0, 2)) == (0, 2)
    empty_actions = (matrixfree(H2, empty_basis), matrixfree(H2, empty_basis, bg),
                     matrixfree(H2, bg, empty_basis))
    @test size.(sparse.(empty_actions)) == ((0, 0), (0, 2), (2, 0))

    # Real operators keep their storage type and promote complex right-hand sides.
    @test all((Float32, Float64)) do R
        A = matrixfree(one(OperatorSum{R}), bg)
        v = Complex{R}[1, 2im]
        y = A * v
        eltype(A) === R && eltype(y) === Complex{R} && y == v
    end
end
