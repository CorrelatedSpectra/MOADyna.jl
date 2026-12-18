@testset "Quanty wavefunctions" begin
    function wave(nf, rows...; qc=0)
        """
        WaveFunction: Wave Function
        QComplex = $qc (Real==0 or Complex==1)
           N     = $(length(rows))
        NFermionic modes = $nf
        NBosonic modes = 0

        #   pre-factor    Determinant
        $(join(("$i   $row" for (i,row) in enumerate(rows)), "\n"))
        """
    end
    mktempdir() do dir
        path = joinpath(dir, "wave.dat")
        dump(text) = (write(path, text); path)
        mode_map = i -> (:s, i+1)
        h = Hilbert(:s => FermionSite{4}(:s))
        b = EagerBasis(h)
        index(bits) = get_index(b, UInt64[bits])
        ψ = read_quanty_wavefunction(dump(wave(4, "1.0 1100")), b, mode_map; eltype=Float64)
        @test ψ isa Vector{Float64} && length(ψ) == length(b)
        @test findall(!iszero, ψ) == [index(3)] && ψ[index(3)] == 1

        a = 1/sqrt(2)
        ψ = read_quanty_wavefunction(dump(wave(4, "$a 1100", "$a 0011")), b, mode_map)
        @test ψ[[index(3), index(12)]] ≈ [a,a] && ψ'ψ ≈ 1
        @test count(!iszero, ψ) == 2
        complex_dump = wave(4, "8.164965809277E-01 0 1100", "0 4.082482904639E-01 0011",
                            "2.449489742783E-01 -3.265986323711E-01 1010"; qc=1)
        ψ = read_quanty_wavefunction(dump(complex_dump), b, mode_map)
        @test eltype(ψ) <: Complex
        @test ψ[[index(3),index(12),index(5)]] ≈
            [0.8164965809277, 0.4082482904639im, 0.2449489742783-0.3265986323711im] atol=1e-12

        h = Hilbert(:s => FermionSite{2}(:s))
        b = EagerBasis(h, n_fermion(h) == 1)
        states = "=== Eigenstate 1 ===\n" * wave(2, "$a 10", "$a 01") *
                 "=== Eigenstate 2 ===\n" * wave(2, "$(-a) 10", "$a 01")
        vecs = read_quanty_wavefunctions(dump(states), b, mode_map; eltype=Float64)
        @test hcat(vecs...) ≈ [a -a; a a] atol=1e-12
        @test read_quanty_eigenvalues(dump("# energy\n-1.234567\n\n0.0\n2.345678\n")) ≈
            [-1.234567, 0.0, 2.345678]
        @test_throws ArgumentError read_quanty_wavefunction(dump(wave(2,"1 11")), b, mode_map)

        # Swapping the first two modes reverses the sign of |110⟩ alone.
        h = Hilbert(:s => FermionSite{3}(:s))
        b = EagerBasis(h, n_fermion(h) == 2)
        swap = Dict(0 => (:s, 2), 1 => (:s, 1), 2 => (:s, 3))
        dump(wave(3, "$a 110", "$a 101"))
        ψ = read_quanty_wavefunction(path, b, swap)
        parsed = MOADyna.QuantyIO.parse_quanty_operator("C 1 A 2 | 1\nC 2 A 1 | 1")
        H = MOADyna.QuantyIO.build_operator(parsed, h, swap)
        @test ψ ≈ [-a, 0, a]
        @test assemble(H, b) * ψ ≈ ψ
        @test_throws ArgumentError read_quanty_wavefunction(path, b, i -> (:s, 1))
    end
end
