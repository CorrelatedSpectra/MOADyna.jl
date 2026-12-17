using LinearAlgebra

@testset "Geometric cluster selection" begin
    A = [4.0 3.9; 0.0 0.1]
    positions = [0.0 1.0 0.5; 0.0 0.0 0.0]
    selected = cluster_sites(A, positions; centres=[1, 2], neighbors=[3], radius=0.55)
    reference = [((0, 0), 1), ((0, 0), 2)]
    candidates = [(R, 3) for R in Iterators.product(-12:12, -12:12)
                  if any(norm(positions[:, 3] + A*collect(R) - positions[:, c]) <= 0.55
                         for c in 1:2)]
    append!(reference, sort(candidates))
    @test selected == reference
    @test any(maximum(abs, R) > 1 for (R, _) in selected)
    shift = (3, -2)
    translated = cluster_sites(A, positions; centres=[(shift, 1), (shift, 2)],
                               neighbors=[3], radius=0.55)
    @test translated == [(R .+ shift, i) for (R, i) in selected]
    @test cluster_sites(A, positions; centres=[2, 1, 2], neighbors=Int[], radius=0) ==
          [((0, 0), 2), ((0, 0), 1)]
    @test cluster_sites(reshape([3.0], 1, 1), reshape([0.0, 1.0], 1, 2);
                        centres=[1], neighbors=[2], radius=1.0, atol=0) ==
          [((0,), 1), ((0,), 2)]
    @test cluster_sites(reshape([0.1], 1, 1), reshape([3*0.1, 0.0], 1, 2);
                        centres=[1], neighbors=[2], radius=0, atol=0) ==
          [((0,), 1), ((3,), 2)]
    @test_throws ArgumentError cluster_sites(A, positions; centres=[1], radius=-1)
    @test_throws ArgumentError cluster_sites(A, positions; centres=[1], radius=Inf)
    @test_throws ArgumentError cluster_sites(A, positions; centres=Int[], radius=1)
    @test_throws ArgumentError cluster_sites(A, positions; centres=[4], radius=1)
    @test_throws ArgumentError cluster_sites(zeros(2, 2), positions; centres=[1], radius=1)
    @test_throws DimensionMismatch cluster_sites(A, zeros(3, 2); centres=[1], radius=1)
end

@testset "Periodic images of orbitals on a skew lattice" begin
    orbitals = MOADyna.TightBinding.cluster_orbitals
    A = [1.0 10.0; 0.0 0.4]
    positions = [0.0 0.25; 0.0 0.0]
    # The second centre lies at (4.9, 0.196) Å. Rounding its fractional
    # coordinates (0, 0.49) misses the nearest image five cells away.
    centres = [0.25 0.0 1.0; 0.0 0.49 0.0]
    h = Dict((0, 0) => zeros(3, 3))
    model = TightBindingModel(h; lattice=A, centres, metadata=Dict(:atoms => (; positions)))
    sites = [((2, 1), 1), ((0, 0), 2)]
    atoms = [2, 1, 1]
    selection = [((-3, 1), 2), ((1, 1), 3), ((0, 0), 1)]
    @test orbitals(model, sites, atoms; positions) == selection
    @test finite_cluster(model, sites, atoms).orbitals == selection
    bare = TightBindingModel(h; lattice=A, centres)
    @test_throws ArgumentError orbitals(bare, sites, atoms)
    @test_throws ArgumentError orbitals(TightBindingModel(h; lattice=A), sites, atoms; positions)
    @test_throws ArgumentError orbitals(model, sites, [2, 1, 3])
    tied = TightBindingModel(Dict((0,) => ones(1, 1)); lattice=ones(1, 1), centres=fill(0.5, 1, 1))
    @test_throws ArgumentError orbitals(tied, [((0,), 1)], [1]; positions=zeros(1, 1), atol=0)
end

@testset "Clusters and supercells" begin
    hoppings = Dict((0, 0) => fill(0.2, 1, 1), (1, 0) => fill(0.3im, 1, 1),
                    (-1, 0) => fill(-0.3im, 1, 1), (0, 1) => fill(-0.4, 1, 1),
                    (0, -1) => fill(-0.4, 1, 1))
    model = TightBindingModel(hoppings; lattice=[2.0 0.7; 0.0 3.0], centres=zeros(2, 1))
    selection = [((0, 0), 1), ((-1, 0), 1), ((0, 1), 1)]
    cluster = finite_cluster(model, selection)
    @test cluster.orbitals == selection
    @test cluster.hamiltonian ≈ [0.2 -0.3im -0.4; 0.3im 0.2 0; -0.4 0 0.2]
    @test cluster.positions ≈ [0.0 -2.0 0.7; 0.0 0.0 3.0]
    site = FermionSite{3}(:cluster)
    hilbert = Hilbert(:cluster => site)
    b1 = basis(hilbert, n_fermion(hilbert) == 1)
    op = onebody(cluster, hilbert)
    @test Matrix(assemble(compile(op, b1), b1)) ≈ cluster.hamiltonian
    @test finite_cluster(model; cells=[(0, 0), (-1, 0)]).hamiltonian ≈ cluster.hamiltonian[1:2, 1:2]
    @test_throws ArgumentError finite_cluster(model, [selection[1], selection[1]])

    S = [2 1; 0 1]
    sc = supercell(model, S)
    @test size(sc) == (2, 2)
    @test sc.lattice ≈ model.lattice * S
    @test finite_cluster(sc).hamiltonian == hopping(sc, (0, 0))
    @test !(hopping(sc, (0, 0)) ≈ bloch_hamiltonian(sc, [0.0, 0.0]))
    @test_throws ArgumentError supercell(model, [1 2; 2 4])
    @test_throws ArgumentError supercell(model, S; representatives=[(0, 0), (2, 0)])
    rounded = TightBindingModel(Dict((0,) => fill(1+1e-7im, 1, 1)); atol=1e-6)
    same = supercell(rounded, reshape([1], 1, 1); atol=1e-6)
    @test hopping(same, (0,)) == hopping(rounded, (0,))

    h0 = ComplexF64[0.2 0.4im; -0.4im -0.3]
    t = ComplexF64[0.1im 0.3+0.2im; -0.5+0.1im 0.2]
    two = TightBindingModel(Dict((0, 0) => h0, (1, 0) => t, (-1, 0) => t');
                            lattice=model.lattice, centres=[0.1 0.65; 0.2 -0.1])
    doubled = supercell(two, S)
    @test hopping(doubled, (0, 0)) ≈ [h0 t; t' h0]
    @test all(([0.0, 0.0], [0.23, -0.17])) do q
        k = S' \ q
        folded = sort(vcat(eigvals(Hermitian(bloch_hamiltonian(two, k))),
                          eigvals(Hermitian(bloch_hamiltonian(two, k+[0.5, -0.5])))))
        eigvals(Hermitian(bloch_hamiltonian(doubled, q))) ≈ folded
    end
    @test doubled.metadata[:orbital_map] == [((0, 0), 1), ((0, 0), 2),
                                            ((1, 0), 1), ((1, 0), 2)]
    @test doubled.centres ≈ [-0.05 0.375 0.45 0.875; 0.2 -0.1 0.2 -0.1]
end

@testset "Complete ligand rotation" begin
    h = ComplexF64[1 1 im 0; 1 2 0.2 0.4; -im 0.2 3 0.1im; 0 0.4 -0.1im 4]
    result = ligand_basis(h, [1])
    @test result.U' * result.U ≈ I
    @test result.hamiltonian ≈ result.U' * h * result.U
    @test eigvals(Hermitian(result.hamiltonian)) ≈ eigvals(Hermitian(h))
    @test result.direct == 2:2
    @test result.tail == 3:4
    @test result.coupling_residual < 1e-12
    @test result.tail_coupling > 0.1
    chain = ligand_basis(h, [1]; depth=2)
    @test chain.blocks == [2:2, 3:3] && chain.tail == 4:4
    @test chain.U[:, 1:2] == result.U[:, 1:2]
    @test chain.U' * chain.U ≈ I
    @test chain.hamiltonian ≈ chain.U' * h * chain.U
    @test norm(chain.hamiltonian[chain.tail, 1:2]) < 1e-12
    @test_throws ArgumentError ligand_basis(h, [1]; depth=0)
    @test ligand_basis(h + 1000I, [1]; depth=2, rtol=0.01).blocks == chain.blocks
    zero_coupling = ligand_basis(Matrix(Diagonal([1.0, 2.0, 3.0])), [1])
    @test isempty(zero_coupling.direct)
    @test eigvals(Hermitian(zero_coupling.hamiltonian)) ≈ [1.0, 2.0, 3.0]

    C = ComplexF64[1 im; 0.3 0.7; 0.2im 0.4]
    h2 = [Matrix{ComplexF64}(I, 2, 2) C'; C Matrix{ComplexF64}(I, 3, 3)]
    aligned = ligand_basis(h2, 1:2)
    q = aligned.U[3:5, aligned.direct]
    @test q' * C ≈ C' * q
    @test minimum(eigvals(Hermitian(q' * C))) > 0
    @test ligand_basis(h2, 1:2; depth=3).blocks == [aligned.direct]
    W = ComplexF64[1 im; im 1] / sqrt(2)
    changed = [Matrix{ComplexF64}(I, 2, 2) W'*C'; C*W Matrix{ComplexF64}(I, 3, 3)]
    transformed = ligand_basis(changed, 1:2)
    @test transformed.U[3:5, transformed.direct] ≈ q * W
    wide = ligand_basis(h2, 3:5)
    @test length(wide.direct) == 2 && isempty(wide.tail)
    @test wide.U' * wide.U ≈ I
end
