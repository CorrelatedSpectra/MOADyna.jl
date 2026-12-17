using Test
using MOADyna
using MOADyna.Algebra: OperatorSum
using MOADyna.Shells: ShellModel, dipole, _ckq_coeff, _ckm_contract, site_of, _orbital_mode_pair
using MOADyna.PointGroups: Bkm_matrix
using LinearAlgebra: tr

@testset "Spherical multipoles and selection rules" begin
    # The independent same-shell tensor matrix must agree for every allowed m and q.
    @test maximum(1:3) do ℓ
        maximum(0:2:2ℓ) do k
            maximum(-k:k) do q
                B = Bkm_matrix(ℓ, k, q)
                maximum(abs(_ckq_coeff(ℓ, ℓ, k, q, a) - B[a+q+ℓ+1, a+ℓ+1])
                        for a in -ℓ:ℓ if abs(a+q) <= ℓ)
            end
        end
    end < 1e-12

    forbidden = ((2,2,1,0,0), (2,1,2,0,0), (2,1,4,0,0), (1,1,2,2,1), (2,1,1,2,0))
    @test all(iszero(_ckq_coeff(args...)) for args in forbidden)
    @test all(!iszero(_ckq_coeff(2, 1, k, 0, 0)) for k in (1,3))

    m = ShellModel(:Ni_1s, :Ni_2p, :Ni_3d)
    sd, pd, dd = :Ni_1s => :Ni_3d, :Ni_2p => :Ni_3d, :Ni_3d => :Ni_3d
    T2 = multipole(m, sd, 2)
    @test length(T2) == 5 && all(t -> t isa OperatorSum && !isempty(t), T2)
    @test length(multipole(m, dd, 2)) == 5
    @test [length(multipole(m, pd, k)) for k in (1,3)] == [3,7]
    @test_throws ArgumentError multipole(m, dd, 1)
    @test_throws ArgumentError multipole(m, dd, 5)
    @test_throws ArgumentError multipole(m, dd, -1)
    @test_throws ArgumentError multipole(m, pd, 2)
    @test_throws ArgumentError multipole(m, pd, 5)
    T0 = _ckm_contract(m, :Ni_2p, :Ni_3d, [(1, 0, 1.0 + 0im)])
    @test !isempty(T0) && !isempty(chop(T0 - T0'; tol=1e-12))

    @test all((pd, :Ni_3d => :Ni_2p)) do shells
        a, b, c = multipole(m, shells, 1)
        cartesian = ((a - c) / sqrt(2), im * (a + c) / sqrt(2), b)
        all(isempty(chop(X - Y; tol=1e-12)) for (X,Y) in zip(cartesian, dipole(m, shells)))
    end
    tess, tags = MOADyna.Shells._real_tesseral_components(multipole(m, pd, 1), 1)
    @test tags == [(0, '0'), (1, 'c'), (1, 's')]
    Td = dipole(m, pd)
    @test all(isempty(chop(tess[i] - Td[j]; tol=1e-12)) for (i,j) in enumerate((3,1,2)))

    Q = quadrupole_transition(m, sd)
    @test length(Q) == 5 && all(t -> t isa OperatorSum && !isempty(t), Q)
    Q2 = quadrupole_transition(m, sd; radial=2.0)
    @test all(isempty(chop(Q2[i] - 2Q[i]; tol=1e-12)) for i in eachindex(Q))
    @test_throws ArgumentError quadrupole_transition(m, pd)
end

@testset "nIXS angular and radial factors" begin
    SH = MOADyna.Shells._spherical_harmonic_C
    PL = MOADyna.Shells._assoc_legendre
    JB = MOADyna.Shells._spherical_bessel_j
    cosγ(θ1, φ1, θ2, φ2) = sin(θ1)*sin(θ2)*cos(φ1-φ2) + cos(θ1)*cos(θ2)

    # Addition theorem, including the conjugate on the momentum direction.
    dirs = [(0.7, 1.1, 2.0, 0.3), (1.3, -0.4, 0.9, 2.7), (0.0, 0.0, 1.2, 0.8)]
    @test maximum(Iterators.product((1, 2, 3, 4, 12), dirs)) do (k, angles)
        θq, φq, θr, φr = angles
        value = sum(conj(SH(k, j, θq, φq)) * SH(k, j, θr, φr) for j in -k:k)
        abs(value - PL(k, 0, cosγ(angles...)))
    end < 1e-12
    θq, φq, θr, φr = first(dirs)
    noconj = sum(SH(2, j, θq, φq) * SH(2, j, θr, φr) for j in -2:2)
    @test abs(real(noconj) - PL(2, 0, cosγ(first(dirs)...))) > 1e-6
    @test maximum(abs(SH(k, 0, 0.0, 0.0) - 1) for k in 0:4) < 1e-12
    @test maximum(abs(SH(k, -j, 0.9, 0.4) - (-1)^j * conj(SH(k, j, 0.9, 0.4)))
                  for k in 1:4 for j in 1:k) < 1e-12

    xs = (0.3, 1.7, 5.0, 9.2)
    @test maximum(abs(JB(0,x) - sin(x)/x) for x in xs) < 1e-12
    @test maximum(abs(JB(1,x) - (sin(x)/x^2 - cos(x)/x)) for x in xs) < 1e-12
    @test maximum(abs(JB(2,x) - ((3/x^2-1)*sin(x)/x - 3*cos(x)/x^2)) for x in xs) < 1e-10
    @test (JB(0,0.0), JB(3,0.0)) == (1.0, 0.0)
    @test JB(1, 1e-9) ≈ 1e-9/3 rtol=1e-14
    df = (3 => 105.0, 4 => 945.0, 6 => 135135.0)  # (2k+1)!!
    @test all(isapprox(JB(k,x), x^k / d; rtol=x^2) for (k,d) in df, x in (1e-3, 1e-2, 0.1))
    @test JB(6, 1e-3) < 1e-20
    @test all(isapprox(MOADyna.Shells._bessel_small_x_series(k,x), JB(k,x); rtol=1e-10)
              for (k,x) in ((4,6.0), (3,5.0)))

    @testset "radial_integral analytic checks" begin
        r = collect(range(0.0, 1.0; length = 4001))
        ones_ = ones(length(r))
        # ∫₀¹ r² dr = 1/3 (physical weight, R=1); ∫₀¹ 1 dr = 1 (reduced).
        @test radial_integral(ones_, ones_, r, 0; kind = :power, weight = :physical) ≈ 1 / 3 atol = 1e-6
        @test radial_integral(ones_, ones_, r, 0; kind = :power, weight = :reduced) ≈ 1.0 atol = 1e-9
        # ∫₀¹ r² · r² dr = 1/5 (k=2 power, physical).
        @test radial_integral(ones_, ones_, r, 2; kind = :power, weight = :physical) ≈ 1 / 5 atol = 1e-6
        # q→0: j_0(0)=1 ⇒ bessel reduces to ∫ R_a R_b dr (reduced).
        @test radial_integral(ones_, ones_, r, 0; kind = :bessel, q = 0.0, weight = :reduced) ≈ 1.0 atol = 1e-9
        # grid validation
        @test_throws ArgumentError radial_integral([1.0], [1.0], [0.0], 0; kind = :power)
        @test_throws ArgumentError radial_integral([1.0, 1.0], [1.0, 1.0], [1.0, 0.0], 0; kind = :power)
        @test_throws ArgumentError radial_integral([1.0, 1.0], [1.0, 1.0], [0.0, Inf], 0; kind = :power)
    end

    @testset "_nixs_allowed_ranks (triangle + parity)" begin
        @test MOADyna.Shells._nixs_allowed_ranks(2, 2) == [0, 2, 4]   # d→d
        @test MOADyna.Shells._nixs_allowed_ranks(1, 2) == [1, 3]      # p→d
        @test MOADyna.Shells._nixs_allowed_ranks(0, 2) == [2]         # s→d (pure E2)
    end

    @testset "nixs operator — shape, selection, q̂ ∥ ẑ" begin
        m = ShellModel([:Ni_3d])
        Rj = Dict(0 => 1.0, 2 => 0.5, 4 => 0.2)
        T = nixs(m, :Ni_3d => :Ni_3d; theta = 0.0, phi = 0.0, radial_integrals = Rj)
        @test T isa OperatorSum
        @test !isempty(T)
        # disallowed rank rejected
        @test_throws ArgumentError nixs(m, :Ni_3d => :Ni_3d;
            theta = 0.0, phi = 0.0, radial_integrals = Dict(1 => 1.0))
        @test_throws ArgumentError nixs(m, :Ni_3d => :Ni_3d;
            theta = 0.0, phi = 0.0, radial_integrals = Dict{Int,Float64}())
        # q̂ ∥ ẑ: only m=0 survives (C^k_m(0,0)=0 for m≠0), so the operator
        # equals the m=0-only build.
        only0 = OperatorSum{ComplexF64}()
        for (k, Rjk) in sort(collect(Rj))
            pref = (im^k) * (2k + 1) * Rjk * conj(SH(k, 0, 0.0, 0.0))
            only0 += MOADyna.Shells._ckm_contract(m, :Ni_3d, :Ni_3d, [(k, 0, pref)])
        end
        @test isempty(chop(T - only0; tol = 1e-12))
    end

    @testset "Quanty NiO 3d nIXS radial moments (skip if reference missing)" begin
        # Quanty Tutorials/20_NiO_Crystal_Field/28_NIXS_dd.lua reads the
        # reduced radial function u_3d(r) from NiO_Radial/RnlNi_Atomic_Hartree_Fock
        # (cols: r 1S 2S 2P 3S 3P 3D) and prints the k=0,2,4 strength ratio at
        # q = 4.5 / a₀. We reproduce Rj_k with `radial_integral(weight=:reduced)`.
        quanty_root = get(ENV, "MOADYNA_QUANTY_ROOT", "")
        path = joinpath(quanty_root,
                        "Tutorials/20_NiO_Crystal_Field/NiO_Radial",
                        "RnlNi_Atomic_Hartree_Fock")
        if isempty(quanty_root) || !isfile(path)
            @info "Skipping Quanty nIXS radial check — set MOADYNA_QUANTY_ROOT to a Quanty checkout to enable."
        else
            rs = Float64[]; u3d = Float64[]
            for ln in readlines(path)[2:end]
                isempty(strip(ln)) && continue
                cols = split(ln)
                push!(rs, parse(Float64, cols[1]))
                push!(u3d, parse(Float64, cols[7]))
            end
            moments = [radial_integral(u3d, u3d, rs, k; kind=:bessel, q=4.5, weight=:reduced)
                       for k in (0, 2, 4)]
            @test all(x -> 0 < x < 1, moments)
            @test moments[2] > max(moments[1], moments[3])
        end
    end
end

@testset "Charge quadrupole" begin
    m = ShellModel(:Ni_3d)
    Q = quadrupole(m, :Ni_3d)
    @test length(Q) == 6 && all(t -> t isa OperatorSum, Q)
    @test_throws ArgumentError quadrupole(ShellModel(:Ni_1s), :Ni_1s)
    Q3 = quadrupole(m, :Ni_3d; radial=3.0)
    @test all(isempty(chop(Q3[i] - 3Q[i]; tol=1e-12)) for i in eachindex(Q))
    @test all(isempty(chop(t - t'; tol=1e-12)) for t in Q)
    @test isempty(chop(Q[1] + Q[2] + Q[3]; tol=1e-12))

    # Cartesian quadrupole coefficients in the spherical tensor basis.
    comps = multipole(m, :Ni_3d => :Ni_3d, 2)
    C(q) = comps[q+3]
    r = sqrt(1.5)
    expected = (-C(0) + r*(C(-2)+C(2)), -C(0) - r*(C(-2)+C(2)), 2C(0),
                im*r*(C(-2)-C(2)), r*(C(-1)-C(1)), im*r*(C(-1)+C(1)))
    @test all(isempty(chop(Q[i] - expected[i]; tol=1e-12)) for i in eachindex(Q))
end

@testset "Spin dipole" begin
    m = ShellModel(:Ni_3d)
    T = spin_dipole_T(m, :Ni_3d)
    @test length(T) == 3 && all(t -> t isa OperatorSum && !isempty(t), T)
    @test_throws ArgumentError spin_dipole_T(ShellModel(:Ni_1s), :Ni_1s)
    @test all(isempty(chop(t - t'; tol=1e-12)) for t in T)
    b = basis(m, total(m) == 1)
    @test length(b) == 10
    mats = [assemble(t, b) for t in T]
    @test all(isapprox(M, M'; atol=1e-12) for M in mats)
    @test maximum(abs ∘ tr, mats) < 1e-12

    @testset "direct coefficient lock vs Quanty T table" begin
        # Quanty StandardOperators.cpp, CreateOperatorT{x,y,z}. Each row gives
        # (q, creation spin, annihilation spin, coefficient acting on C²_q).
        ell = 2
        site = site_of(m, :Ni_3d)
        up(ml) = _orbital_mode_pair(ell, ml)[2]
        dn(ml) = _orbital_mode_pair(ell, ml)[1]
        cval(q, ml) = _ckq_coeff(ell, ell, 2, q, ml)
        s6 = sqrt(6.0); s32 = sqrt(1.5)
        inr(ml) = -ell <= ml <= ell

        Tz_tab = [(0, :u, :u, v -> -v), (0, :d, :d, v -> v),
                  (-1, :u, :d, v -> -0.5 * s6 * v), (1, :d, :u, v -> 0.5 * s6 * v)]
        Tx_tab = [(1, :u, :u, v -> 0.5 * s32 * v), (1, :d, :d, v -> -0.5 * s32 * v),
                  (0, :u, :d, v -> 0.5 * v), (0, :d, :u, v -> 0.5 * v),
                  (2, :d, :u, v -> -s32 * v),
                  (-1, :u, :u, v -> -0.5 * s32 * v), (-1, :d, :d, v -> 0.5 * s32 * v),
                  (-2, :u, :d, v -> -s32 * v)]
        Ty_tab = [(1, :u, :u, v -> -0.5 * s32 * v * im), (1, :d, :d, v -> 0.5 * s32 * v * im),
                  (0, :u, :d, v -> -0.5 * v * im), (0, :d, :u, v -> 0.5 * v * im),
                  (2, :d, :u, v -> s32 * v * im),
                  (-1, :u, :u, v -> -0.5 * s32 * v * im), (-1, :d, :d, v -> 0.5 * s32 * v * im),
                  (-2, :u, :d, v -> -s32 * v * im)]

        build(tab) = begin
            out = OperatorSum{ComplexF64}()
            for ml in -ell:ell, (q, sc, sa, f) in tab
                inr(ml + q) || continue
                v = cval(q, ml)
                iszero(v) && continue
                cr = sc === :u ? up(ml + q) : dn(ml + q)
                an = sa === :u ? up(ml) : dn(ml)
                out += ComplexF64(f(v)) * (cdag(site, cr) * c(site, an))
            end
            out
        end

        reference = build.((Tx_tab, Ty_tab, Tz_tab))
        @test all(isempty(chop(T[i] - reference[i]; tol=1e-12)) for i in eachindex(T))
    end
end
