"""
    kubo_response(H, basis, A, B; temperature, ω_grid, Γ, N_eigs=nothing,
                  degen_tol=1e-8, threaded=:auto)

Compute the regular retarded susceptibility for operators `A` and `B`.
Each pair of eigenstates contributes
`(wₘ - wₙ) Aₘₙ Bₙₘ / (ω + iΓ/2 - (Eₙ - Eₘ))`, where `w` are normalized
Boltzmann weights at `temperature` (alias `T`, in energy units). At zero
temperature, average the ground manifold. Pairs separated by less than
`degen_tol` and the static Drude weight are excluded.

A vector on either side gives a tensor with axes `(A, B, ω)`.
By default, diagonalize the full sector (up to 4096 states). Setting
`N_eigs` truncates both initial and final states to the lowest complete
multiplets. The full pair sum scales quadratically in the number retained.
"""
function kubo_response(H, basis::AbstractBasis,
                       A::Union{OperatorSum,Vector{<:OperatorSum}},
                       B::Union{OperatorSum,Vector{<:OperatorSum}};
                       temperature=nothing, T=nothing, ω_grid=nothing, omega_grid=nothing,
                       Γ=nothing, Gamma=nothing, N_eigs=nothing, degen_tol=1e-8, threaded=:auto)
    _validate_threading(threaded)
    _validate_action_basis(H, basis)
    ishermitian(H) || throw(ArgumentError("kubo_response requires a Hermitian Hamiltonian"))
    temperature = _resolve_pair(temperature, T; default=nothing, name="temperature")
    temperature === nothing && throw(UndefKeywordError(:temperature))
    Responses._check_ensemble(temperature, nothing, degen_tol)
    A_list, B_list = _to_op_list(A), _to_op_list(B)
    (isempty(A_list) || isempty(B_list)) && throw(ArgumentError("A and B must both be nonempty"))
    ω_use = _frequency_grid(ω_grid, omega_grid, "ω_grid"; auto=false)
    Γ_use = _linewidth(Γ, Gamma, DEFAULTS.Γ_response, "Γ")
    evals, V = _kubo_spectrum(H, basis, N_eigs, degen_tol; threaded)
    nstate = length(evals)
    E0 = minimum(evals)
    w  = _kubo_weights(evals, Float64(temperature), E0, degen_tol)

    project(a) = V' * (_transition_action(a, basis, H; threaded) * V)
    Amats = map(project, A_list)
    Bmats = A === B ? Amats : map(project, B_list)
    ω_vec = collect(Float64, ω_use)
    nω = length(ω_vec)
    nA, nB = length(A_list), length(B_list)
    out  = zeros(ComplexF64, nA, nB, nω)
    half = im * Γ_use / 2

    for n in 1:nstate, m in 1:nstate
        dw = w[m] - w[n]
        dw == 0 && continue
        ΔE = evals[n] - evals[m]
        abs(ΔE) < degen_tol && continue
        for j in 1:nB, i in 1:nA
            coeff = dw * Amats[i][m, n] * Bmats[j][n, m]
            coeff == 0 && continue
            @inbounds for k in 1:nω
                out[i, j, k] += coeff / (ω_vec[k] + half - ΔE)
            end
        end
    end

    tensor = A isa OperatorSum && B isa OperatorSum ? vec(out) : out
    metadata = Dict{Symbol, Any}(
        :function       => :kubo_response,
        :observable     => :kubo_chi,
        :temperature    => temperature,
        :Γ              => Float64(Γ_use),
        :N_eigs         => N_eigs === nothing ? nstate : N_eigs,
        :n_states_used  => nstate,
        :drude_excluded => true,
        :degen_tol      => degen_tol,
        :n_A            => nA,
        :n_B            => nB,
    )
    F = typeof(ω_vec)
    N = ndims(tensor)
    return SpectraTensor{ComplexF64, Float64, N, F}(
        tensor, nothing, ω_vec, Float64(E0), max(nA, nB), metadata)
end

function _kubo_spectrum(H, basis::AbstractBasis, N_eigs, degen_tol; threaded = :auto)
    if N_eigs === nothing
        length(basis) <= 4096 || throw(ArgumentError(
            "supply N_eigs for a sector larger than 4096 states"))
        E = eigen(Hermitian(Matrix(H)))
        return E.values, E.vectors
    end
    N_eigs isa Integer && !(N_eigs isa Bool) && N_eigs >= 1 ||
        throw(ArgumentError("N_eigs must be a positive integer"))
    # One extra eigenvalue checks whether the cutoff splits a multiplet.
    n_req = min(N_eigs + 1, length(basis))
    E = Responses._response_eigen(H, basis, n_req, threaded)
    evals, V = E.values, E.vectors
    if length(evals) > N_eigs && abs(evals[N_eigs + 1] - evals[N_eigs]) < degen_tol
        throw(ArgumentError("N_eigs=$N_eigs splits a degenerate manifold, include the full multiplet"))
    end
    n_keep = min(N_eigs, length(evals))
    if n_keep < length(basis)
        @warn "kubo_response truncates both initial and final states to the lowest $n_keep of $(length(basis))"
    end
    return view(evals, 1:n_keep), view(V, :, 1:n_keep)
end

function _kubo_weights(evals::AbstractVector{<:Real}, temperature::Real,
                       E0::Real, degen_tol::Real)
    if temperature == 0
        g = count(e -> abs(e - E0) < degen_tol, evals)
        return [abs(e - E0) < degen_tol ? 1.0 / g : 0.0 for e in evals]
    else
        raw = exp.((E0 .- evals) ./ temperature)
        return raw ./ sum(raw)
    end
end
