struct KuboThreadControlProbe{T,Ti<:Integer} <: AbstractMatrix{T}
    parent::SparseMatrixCSC{T,Ti}
    eigen_modes::Vector{Any}
end
Base.size(H::KuboThreadControlProbe) = size(H.parent)
Base.getindex(H::KuboThreadControlProbe,i::Int,j::Int) = H.parent[i,j]
function LinearAlgebra.eigen(H::KuboThreadControlProbe,b::EagerBasis;kwargs...)
    push!(H.eigen_modes,get(kwargs,:threaded,:missing))
    eigen(H.parent,b;kwargs...)
end

@testset "Kubo susceptibility and cross channels" begin
    s = FermionSite{2}(:s)
    h = Hilbert(:s => s)
    b = basis(h, n_fermion(h) == 1)
    op = -1.0n(s, 1) + 2.0n(s, 2)
    H = assemble(op, b)
    hop = cdag(s, 1)*c(s, 2)
    A, B = hop + hop', im * (hop - hop')
    ω = collect(range(-6., 6.; length=200))
    args = (; ω_grid=ω, Γ=0.2)
    τ, Δ = 0.9, 3.
    positive, negative = inv.(ω .+ 0.1im .- Δ), inv.(ω .+ 0.1im .+ Δ)
    dw = tanh(Δ/(2τ))
    χ = kubo_response(H, b, A, A; temperature=τ, args...)
    @test χ.tensor ≈ dw .* (positive - negative) atol=1e-10
    @test χ.Eg == -1. && χ.metadata[:drude_excluded] && χ.metadata[:observable] == :kubo_chi
    @test kubo_response(H, b, A, A; T=0., args...).tensor ≈ positive - negative
    mf = matrixfree(op, b)
    cross = kubo_response(mf, b, [A], [A, B]; T=τ, args...)
    @test size(cross.tensor) == (1, 2, length(ω))
    @test cross.tensor[1,1,:] ≈ χ.tensor
    @test cross.tensor[1,2,:] ≈ -im * dw .* (positive + negative) atol=1e-10
    other = basis(h, n_fermion(h) == 1)
    @test_throws ArgumentError kubo_response(mf, other, A, B; T=τ, args...)
    @test_throws DimensionMismatch kubo_response(H, basis(h), A, B; T=τ, args...)
    @test_throws ArgumentError kubo_response(assemble(hop, b), b, A, B; T=τ, args...)
    @test_throws UndefKeywordError kubo_response(H, b, A, A; args...)
    @test_throws ArgumentError kubo_response(H, b, A, A; temperature=τ)
    @test_throws ArgumentError kubo_response(H, b, A, A; T=τ, args..., threaded=:invalid)
    @test_throws ArgumentError kubo_response(H, b, A, A; T=τ, ω_grid=ω, Γ=-0.5)
    one = @test_logs (:warn,) kubo_response(H, b, A, A; T=τ, N_eigs=1, args...)
    @test iszero(one.tensor) && one.metadata[:N_eigs] == 1
end

@testset "Projected Kubo sum, threading and multiplet boundaries" begin
    (; s, b, H, incoming, εi) = _three_level_spectrum(; εi=3., εf=11.)
    A = incoming + incoming'
    τ, ω = 0.7, -2.:0.25:4.
    args = (; ω_grid=ω, Γ=0.3, T=τ, N_eigs=2, threaded=false)
    reference = tanh(εi/(2τ)) .* (inv.(ω .+ 0.15im .- εi) - inv.(ω .+ 0.15im .+ εi))
    probe = KuboThreadControlProbe(H, Any[])
    for action in (H, probe, matrixfree(3.0n(s, 2) + 11.0n(s, 3), b))
        projected = @test_logs (:warn,) kubo_response(action, b, A, A; args...)
        @test projected.tensor ≈ reference atol=1e-11
    end
    @test probe.eigen_modes == [false]
    degenerate = assemble(3.0n(s, 3), b)
    @test_throws ArgumentError kubo_response(degenerate, b, A, A; args..., N_eigs=1)
    pair = @test_logs (:warn,) kubo_response(degenerate, b, A, A; args...)
    @test pair.metadata[:n_states_used] == 2 && iszero(pair.tensor)
end
