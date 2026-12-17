using Test
using MOADyna
using MOADyna.Algebra: FermionSite, Hilbert, c, cdag, n, rotate, OperatorSum
using MOADyna.Shells: ShellModel, to_real, to_jlmj, ell_of, site_of
using LinearAlgebra: I as LinAlgI, Diagonal, diag

@testset "to_real — s shell is identity (spin block only)" begin
    m = ShellModel([:H_1s])
    U = to_real(m, :H_1s)
    @test size(U) == (2, 2)
    @test U == ComplexF64[1 0; 0 1]
end

@testset "to_real — p shell shape, unitarity, hand-checked entries" begin
    m = ShellModel([:Ni_2p])
    U = to_real(m, :Ni_2p)
    @test size(U) == (6, 6)
    @test maximum(abs, U' * U - LinAlgI) < 1e-13
    @test maximum(abs, U * U' - LinAlgI) < 1e-13

    inv_sqrt2 = 1 / sqrt(2)
    # Spin block kron(U_orb, I_2): U[2(i-1)+s, 2(j-1)+t] = U_orb[i,j] * δ_{s,t}.
    # p_y (m_K=-1, col 1): U_orb[1,1] = i/√2, U_orb[3,1] = i/√2.
    @test U[1, 1] ≈ im * inv_sqrt2 atol = 1e-13   # (m_old=-1,↓) → (p_y,↓)
    @test U[5, 1] ≈ im * inv_sqrt2 atol = 1e-13   # (m_old=+1,↓) → (p_y,↓)
    # p_z (m_K=0, col 3): U_orb[2,2] = 1.
    @test U[3, 3] ≈ 1 atol = 1e-13                 # (m_old=0,↓) → (p_z,↓)
    @test U[4, 4] ≈ 1 atol = 1e-13                 # (m_old=0,↑) → (p_z,↑)
    # p_x (m_K=+1, col 5): U_orb[1,3] = 1/√2, U_orb[3,3] = -1/√2.
    @test U[1, 5] ≈ inv_sqrt2 atol = 1e-13
    @test U[5, 5] ≈ -inv_sqrt2 atol = 1e-13
end

@testset "to_real — d shell shape, unitarity, hand-checked entries" begin
    m = ShellModel([:Ni_3d])
    U = to_real(m, :Ni_3d)
    @test size(U) == (10, 10)
    @test maximum(abs, U' * U - LinAlgI) < 1e-13
    @test maximum(abs, U * U' - LinAlgI) < 1e-13

    inv_sqrt2 = 1 / sqrt(2)
    # d_xy (m_K=-2, col 1): U_orb[1,1] = i/√2, U_orb[5,1] = -i/√2.
    @test U[1, 1] ≈ im * inv_sqrt2 atol = 1e-13
    @test U[9, 1] ≈ -im * inv_sqrt2 atol = 1e-13
    # d_{3z²-r²} (m_K=0, col 5): U_orb[3,3] = 1.
    @test U[5, 5] ≈ 1 atol = 1e-13
    @test U[6, 6] ≈ 1 atol = 1e-13   # spin-up partner
    # d_{x²-y²} (m_K=+2, col 9): U_orb[1,5] = 1/√2, U_orb[5,5] = 1/√2.
    @test U[1, 9] ≈ inv_sqrt2 atol = 1e-13
    @test U[9, 9] ≈ inv_sqrt2 atol = 1e-13
end

@testset "to_real — kron block diagonal in spin (no spin-flip)" begin
    # kron(U_orb, I_2) means rows/cols of opposite spin are decoupled:
    # U[odd, even] and U[even, odd] entries are exactly zero.
    m = ShellModel([:Ni_3d])
    U = to_real(m, :Ni_3d)
    @test all(U[i, j] == 0 for i in 1:2:10 for j in 2:2:10)
    @test all(U[i, j] == 0 for i in 2:2:10 for j in 1:2:10)
end

@testset "to_real — round-trip through rotate (square unitary)" begin
    # rotate(rotate(op, h, U), h, U') should recover op to FP tolerance.
    # This locks the spin layout: if `kron(U_orb, I_2)` mismatches the
    # actual mode order (m-major, dn-then-up), this test fails first.
    m = ShellModel([:Ni_3d])
    s = site_of(m, :Ni_3d)
    h = m.hilbert
    U = to_real(m, :Ni_3d)
    op = n(s, 1) + n(s, 5)            # arbitrary diagonal in (ℓm) basis
    op_real = rotate(op, h, U)
    op_back = rotate(op_real, h, U')
    @test op_back ≈ op atol = 1e-12
end

@testset "to_real — total number invariant under basis change" begin
    # Tr(c†c) = total number is independent of orbital basis.
    m = ShellModel([:Ni_2p])
    s = site_of(m, :Ni_2p)
    h = m.hilbert
    U = to_real(m, :Ni_2p)
    N_total = n(s)
    @test rotate(N_total, h, U) ≈ N_total atol = 1e-12
end

@testset "Unsupported real harmonics" begin
    @test_throws "f-shell" to_real(ShellModel(:Ce_4f), :Ce_4f)
end

@testset "to_jlmj — s shell trivial (j = 1/2 only)" begin
    m = ShellModel([:H_1s])
    U = to_jlmj(m, :H_1s)
    @test size(U) == (2, 2)
    @test U == ComplexF64[1 0; 0 1]
end

@testset "to_jlmj — unitarity for p and d shells" begin
    @test all((:Ni_2p, :Ni_3d)) do tag
        m = ShellModel([tag])
        U = to_jlmj(m, tag)
        ell = ell_of(m, tag)
        n_dim = 2 * (2 * ell + 1)
        size(U) == (n_dim, n_dim) && maximum(abs, U' * U - LinAlgI) < 1e-13 &&
            maximum(abs, U * U' - LinAlgI) < 1e-13
    end
end

@testset "to_jlmj — column conservation (m_ℓ + σ = m_j)" begin
    # Each column of U lives in a single m_j eigenspace, so it should
    # have at most two nonzero rows: (m_ℓ=m_j-1/2, σ=+1/2) and
    # (m_ℓ=m_j+1/2, σ=-1/2). Stretched-j states have only one.
    m = ShellModel([:Ni_3d])
    U = to_jlmj(m, :Ni_3d)
    nzc = count(!iszero, U; dims = 1)
    @test all(1 .<= nzc .<= 2)
    # Only j_max stretched states |j_max, ±j_max⟩ are pure (single
    # product state). For d (ℓ=2), j_max = 5/2 → cols 5, 10. The lower
    # j=3/2 block columns mix two (m_ℓ, σ) basis vectors.
    @test count(!iszero, U[:, 5]) == 1     # |5/2, -5/2⟩ = (m_ℓ=-2, ↓)
    @test count(!iszero, U[:, 10]) == 1    # |5/2, +5/2⟩ = (m_ℓ=+2, ↑)
end

@testset "to_jlmj — p shell stretched-j entries (CG by hand)" begin
    # |j=3/2, m_j=+3/2⟩ = |m_ℓ=+1, σ=+1/2⟩  (CG = 1).
    # |j=3/2, m_j=-3/2⟩ = |m_ℓ=-1, σ=-1/2⟩  (CG = 1).
    # In p-shell column ordering: j=1/2 first (cols 1-2), then
    # j=3/2 (cols 3-6 with m_j = -3/2, -1/2, +1/2, +3/2).
    # Row layout (m-major + dn-then-up): row 1 = (m_ℓ=-1, ↓), row 5 = (m_ℓ=+1, ↓),
    # row 6 = (m_ℓ=+1, ↑).
    m = ShellModel([:Ni_2p])
    U = to_jlmj(m, :Ni_2p)
    @test U[1, 3] ≈ 1.0 atol = 1e-13   # |3/2,-3/2⟩ = (m_ℓ=-1, ↓)
    @test U[6, 6] ≈ 1.0 atol = 1e-13   # |3/2,+3/2⟩ = (m_ℓ=+1, ↑)

    # Standard p_{1/2}, p_{3/2} mixing (Condon-Shortley CG):
    #   |j=1/2, m_j=+1/2⟩ = +√(2/3) |m_ℓ=+1, ↓⟩ - √(1/3) |m_ℓ=0, ↑⟩
    #   |j=3/2, m_j=+1/2⟩ = +√(1/3) |m_ℓ=+1, ↓⟩ + √(2/3) |m_ℓ=0, ↑⟩
    # Row 4 = (m_ℓ=0, ↑); row 5 = (m_ℓ=+1, ↓).
    @test U[5, 2] ≈ sqrt(2 / 3) atol = 1e-13
    @test U[4, 2] ≈ -sqrt(1 / 3) atol = 1e-13
    @test U[5, 5] ≈ sqrt(1 / 3) atol = 1e-13
    @test U[4, 5] ≈ sqrt(2 / 3) atol = 1e-13
end

@testset "Spin-orbit eigenvalues in the coupled basis" begin
    @test all((:Ni_2p, :Ni_3d)) do shell
        m = ShellModel(shell)
        ℓ = ell_of(m, shell)
        U = to_jlmj(m, shell)
        H = assemble(LS(m, shell), basis(m, total(m) == 1))
        E = vcat(fill(-(ℓ+1)/2, 2ℓ), fill(ℓ/2, 2ℓ+2))
        maximum(abs, U' * H * U - Diagonal(E)) < 1e-12
    end
end

@testset "Real harmonics and shell one-body matrices" begin
    m = ShellModel(:O_2p, :Ni_3d)
    p, d = m.shells
    Up, Ud = to_real(m, p), to_real(m, d)
    U = to_real(m, (p, d); order=:wannier90)
    @test U' * U ≈ LinAlgI
    @test U[1:6, 1:6] == Up[:, [3,4,5,6,1,2]] == to_real(m, p; order=(:pz, :x, :py))
    @test U[7:end, 7:end] == Ud[:, [5,6,7,8,3,4,9,10,1,2]]
    @test to_real(m, [d]; order=(:xy, :dxz, :yz, :dx2y2, :dz2)) == Ud[:, [1,2,7,8,3,4,9,10,5,6]]
    @test_throws ArgumentError to_real(m, p; order=(:px, :x, :y))
    @test_throws ArgumentError to_real(m, d; order=(:xy, :yz, :z2, :xz, :x))

    h = Matrix(Diagonal(collect(1.0:8.0)))
    h[1,4] = h[4,1] = -0.4
    lifted = MOADyna.Shells.lift_spin(h)
    @test lifted == kron(h, [1 0; 0 1])
    spherical = U * lifted * U'
    spherical[1,2] += eps()
    H = onebody(spherical, m; hermitian=true)
    @test H == H'
    @test onebody(spherical, m) != H
    b = basis(m, total(m) == 1)
    @test U' * assemble(H, b) * U ≈ lifted
    @test onebody(lifted[1:6,1:6], m, (p,)) == onebody(lifted[1:6,1:6], Hilbert(p => site_of(m, p)))
    spherical[1,2] += 0.1
    @test_throws ArgumentError onebody(spherical, m; hermitian=true)
    big = Int8[100 0; 0 100]
    s = ShellModel(:H_1s)
    @test onebody(big, s; hermitian=true) == onebody(big, s.hilbert)
end
