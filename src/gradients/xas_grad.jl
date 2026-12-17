function _check_grid(ω, Γ, rtol)
    Γ > 0 && isfinite(Γ) || throw(ArgumentError("Γ must be positive and finite"))
    rtol > 0 && isfinite(rtol) || throw(ArgumentError("rtol must be positive and finite"))
    all(isfinite, ω) || throw(ArgumentError("frequencies must be finite"))
end

function _check_resolvent_inputs(model, X, ω_grid, Γ, rtol)
    _check_grid(ω_grid, Γ, rtol)
    N = size(first(model.terms), 1)
    length(X) == N || throw(DimensionMismatch(
        "response: length(X)=$(length(X)) ≠ Hilbert dimension $(N)."))
    return nothing
end

function _resolvent_solve(H::AbstractMatrix, z::Number, v::AbstractVector;
                          rtol::Real = 1e-12)
    Aop(x) = z .* x .- H * x
    iszero(v) && return zeros(ComplexF64, length(v))
    x, info = linsolve(Aop, v; rtol = rtol)
    info.converged == 1 || throw(ErrorException(
        "_resolvent_solve: GMRES did not converge at z=$(z) " *
        "(normres = $(info.normres))."))
    return x
end

"""
    response_C(model::AffineModel, θ, X, ω_grid; E0, Γ, rtol=1e-12) -> Vector{ComplexF64}

Scalar response `C(ω) = X† G(ω) X` at fixed source `X` and fixed reference `E0`,
with `G(ω) = [(ω + E0 + iΓ/2)·I − H(θ)]⁻¹`.
Use `xas_response_C` when the source and ground energy depend on `θ`.
"""
function response_C(model::AffineModel, θ::AbstractVector, X::AbstractVector,
                    ω_grid::AbstractVector; E0::Real, Γ::Real, rtol::Real = 1e-12)
    _check_resolvent_inputs(model, X, ω_grid, Γ, rtol)
    isfinite(E0) || throw(ArgumentError("response_C: E0 must be finite; got $(E0)."))
    H = hamiltonian(model, θ)
    C = Vector{ComplexF64}(undef, length(ω_grid))
    for (i, ω) in enumerate(ω_grid)
        z = ω + E0 + im * Γ / 2
        R = _resolvent_solve(H, z, X; rtol = rtol)
        C[i] = dot(X, R)                 # X† R
    end
    return C
end

"""
    response_jvp(model::AffineModel, θ, θ̇, X, ω_grid; E0, Γ, rtol=1e-12) -> Vector{ComplexF64}

Directional derivative `dC(ω) = X† G(ω) dH G(ω) X` along `θ̇`, at fixed `X` and
`E0`. Two shifted solves per `ω`: `R = G X`, `dR = G (dH R)`, `dC = X† dR`.
"""
function response_jvp(model::AffineModel, θ::AbstractVector, θ̇::AbstractVector,
                      X::AbstractVector, ω_grid::AbstractVector;
                      E0::Real, Γ::Real, rtol::Real = 1e-12)
    _check_resolvent_inputs(model, X, ω_grid, Γ, rtol)
    isfinite(E0) || throw(ArgumentError("response_jvp: E0 must be finite; got $(E0)."))
    H  = hamiltonian(model, θ)
    dH = dhamiltonian(model, θ, θ̇)
    dC = Vector{ComplexF64}(undef, length(ω_grid))
    for (i, ω) in enumerate(ω_grid)
        z  = ω + E0 + im * Γ / 2
        R  = _resolvent_solve(H, z, X; rtol = rtol)
        dR = _resolvent_solve(H, z, dH * R; rtol = rtol)
        dC[i] = dot(X, dR)               # X† G dH G X
    end
    return dC
end


"""
    XASGradientModel(g_model, f_model, A, B, [embedding,] ω_grid;
                     Γ, gap_tol=1e-6, rtol=1e-12, embedding_tol=1e-8,
                     allow_degenerate=false, degen_tol=1e-8)

Couple two Hamiltonians with the same ordered parameters. Supply each
of `A` and `B` as a matrix or a collection of matrices. Direct transitions
map initial to final states with size `(Nf, Ng)`.
Alternatively, supply a fixed `Nf × Ng` isometry followed by square
final-sector operators. The isometry is checked once at construction.
Keep the operators and embedding fixed during a fit.

The frequencies must be strictly increasing. `Γ` is the Lorentzian full
width. The default requires a unique ground state with a gap above
`gap_tol`. For explicit ground Hamiltonians, `allow_degenerate=true`
averages equally over the isolated cluster within `degen_tol` of the
minimum. Every parameter must preserve the multiplet to first order.
"""
struct XASGradientModel{G,F,A,B,E}
    g_model::G
    f_model::F
    A::A
    B::B
    embedding::E
    ω_grid::Vector{Float64}
    Γ::Float64
    gap_tol::Float64
    rtol::Float64
    embedding_tol::Float64
    allow_degenerate::Bool
    degen_tol::Float64
    function XASGradientModel(gm::AffineModel, fm::AffineModel, A, B,
                              embedding::Union{Nothing,AbstractMatrix}, ω_grid::AbstractVector;
                              Γ::Real, gap_tol::Real=1e-6, rtol::Real=1e-12,
                              embedding_tol::Real=1e-8, allow_degenerate::Bool=false,
                              degen_tol::Real=1e-8)
        gm.names == fm.names || throw(ArgumentError("initial and final parameter names and order must match"))
        ω = collect(Float64, ω_grid)
        _check_grid(ω, Γ, rtol)
        all(i -> ω[i] < ω[i+1], 1:length(ω)-1) ||
            throw(ArgumentError("ω_grid must be strictly increasing"))
        isfinite(gap_tol) && gap_tol > 0 || throw(ArgumentError("gap_tol must be finite and positive"))
        allow_degenerate && !(0 < degen_tol < gap_tol) &&
            throw(ArgumentError("require 0 < degen_tol < gap_tol for a ground manifold"))
        isfinite(embedding_tol) && embedding_tol > 0 ||
            throw(ArgumentError("embedding_tol must be finite and positive"))

        Hg, Hf = first(gm.terms), first(fm.terms)
        ng, nf = size(Hg, 1), size(Hf, 1)
        if embedding !== nothing
            size(embedding) == (nf, ng) || throw(DimensionMismatch("expected a $nf × $ng embedding"))
            norm(embedding' * embedding - I) <= embedding_tol ||
                throw(ArgumentError("the embedding must have orthonormal columns"))
        end
        left = A isa AbstractMatrix ? (A,) : Tuple(A)
        right = B isa AbstractMatrix ? (B,) : Tuple(B)
        source = embedding === nothing ? Hg : Hf
        expected = (nf, size(source, 1))
        for ops in (left, right)
            isempty(ops) && throw(ArgumentError("each side requires at least one transition operator"))
            for op in ops
                _reject_matrixfree_wrapper(op)
                size(op) == expected || throw(DimensionMismatch("expected transitions of size $expected"))
                if op isa MatrixFreeOperator
                    Hf isa MatrixFreeOperator && basis_id(Hf.bra) != basis_id(op.bra) &&
                        throw(ArgumentError("transition and final basis disagree"))
                    source isa MatrixFreeOperator && basis_id(source.ket) != basis_id(op.ket) &&
                        throw(ArgumentError("transition and source basis disagree"))
                end
            end
        end
        return new{typeof(gm),typeof(fm),typeof(left),typeof(right),typeof(embedding)}(
            gm, fm, left, right, embedding, ω, Γ, gap_tol, rtol, embedding_tol, allow_degenerate, degen_tol)
    end
end

XASGradientModel(gm, fm, A, B, ω::AbstractVector; embedding=nothing, kwargs...) =
    XASGradientModel(gm, fm, A, B, embedding, ω; kwargs...)

n_params(model::XASGradientModel) = n_params(model.g_model)

function _xas_ground(model, H)
    if model.allow_degenerate
        gs = first(_ground_cluster(H; gap_tol=model.gap_tol, degen_tol=model.degen_tol, dense_max=4096))
        return gs.E0, gs.U
    end
    E0, ψ, _ = _groundstate(H; gap_tol=model.gap_tol)
    return E0, reshape(ψ, :, 1)
end

function _source_block(ops, v)
    X = Matrix{ComplexF64}(undef, size(first(ops), 1), length(ops))
    for (j, op) in enumerate(ops)
        mul!(view(X, :, j), op, v)
    end
    return X
end

function _sources(model, v, ε)
    ψ = model.embedding === nothing ? v : model.embedding * v
    XA = _source_block(model.A, ψ)
    XB = model.A === model.B ? XA : _source_block(model.B, ψ)
    ε === nothing && return XA, XB
    return reshape(XA * ε, :, 1), reshape(XB * ε, :, 1)
end

function _resolvent_solve_block(H::AbstractMatrix, z::Number, V::AbstractMatrix;
                                rtol::Real = 1e-12)
    X = Matrix{ComplexF64}(undef, size(V))
    for j in axes(V, 2)
        X[:, j] = _resolvent_solve(H, z, view(V, :, j); rtol)
    end
    return X
end

# Form dH * U once per direction, sharing term products across columns.
function _ground_derivatives(model, θ, H, E0, U, directions)
    gm = model.g_model
    dc = coeff_jacobian(gm.cmap, θ)
    if directions isa AbstractVector && size(U, 2) == 1
        dc = reshape(dc * directions, :, 1)
    end
    dHU = [zeros(ComplexF64, size(U)) for _ in axes(dc, 2)]
    for (j, term) in enumerate(gm.terms)
        all(iszero, view(dc, j, :)) && continue
        action = term * U
        for k in axes(dc, 2)
            dHU[k] .+= dc[j,k] .* action
        end
    end
    if size(U, 2) > 1
        for (k, action) in enumerate(dHU)
            gate = _manifold_gate(U' * action)
            gate.ok || throw(ArgumentError("parameter $(gm.names[k]) splits the ground manifold"))
        end
        directions === nothing && return nothing, nothing
        if directions isa AbstractVector
            dHU = [_linear_combination(directions, dHU)]
        end
    end
    shifts = [real(dot(U, action)) / size(U, 2) for action in dHU]
    dU = [_sternheimer_dψ0(H, E0, U, action; rtol=model.rtol) for action in dHU]
    return shifts, dU
end

# directions = nothing for values, a vector for one JVP, or I for the full Jacobian.
function _xas_response(model, θ, directions, polarisation=nothing)
    if directions isa AbstractVector && length(directions) != n_params(model)
        throw(DimensionMismatch("expected a parameter direction of length $(n_params(model))"))
    end
    if polarisation !== nothing
        polarisation isa AbstractVector && length(polarisation) == length(model.A) == length(model.B) ||
            throw(DimensionMismatch("supply one polarisation component per operator on both sides"))
    end
    gm, fm = model.g_model, model.f_model
    Hg = hamiltonian(gm, θ)
    Hf = hamiltonian(fm, θ)
    E0, U = _xas_ground(model, Hg)
    g = size(U, 2)
    nd = directions === nothing ? 0 : directions === I ? n_params(model) : 1
    nA, nB = polarisation === nothing ? (length(model.A), length(model.B)) : (1, 1)
    nω = length(model.ω_grid)
    C = zeros(ComplexF64, nA, nB, nω)
    J = zeros(ComplexF64, nA, nB, nω, nd)
    if nd > 0 || g > 1
        dE, dU = _ground_derivatives(model, θ, Hg, E0, U, directions)
    end
    if nd > 0
        dc = coeff_jacobian(fm.cmap, θ)
        directions === I || (dc = reshape(dc * directions, :, 1))
        active = [j for j in axes(dc, 1) if any(!iszero, view(dc, j, :))]
    end
    for m in 1:g
        XA, XB = _sources(model, view(U, :, m), polarisation)
        dX = [_sources(model, view(dU[k], :, m), polarisation) for k in 1:nd]
        for (i, ω) in enumerate(model.ω_grid)
            z = ω + E0 + im * model.Γ / 2
            R = _resolvent_solve_block(Hf, z, XB; rtol=model.rtol)
            mul!(view(C, :, :, i), XA', R, 1/g, true)
            nd == 0 && continue
            # L = G† XA. The energy shift enters dG with the opposite sign to dHf.
            L = _resolvent_solve_block(Hf, conj(z), XA; rtol=model.rtol)
            LR = L' * R
            for k in 1:nd
                dA, dB = dX[k]
                J[:, :, i, k] .+= (dA' * R + L' * dB - dE[k] * LR) ./ g
            end
            for j in active
                term = L' * (fm.terms[j] * R)
                for k in 1:nd
                    J[:, :, i, k] .+= (dc[j,k] / g) .* term
                end
            end
        end
    end
    return C, J
end

"""
    xas_response_C(model::XASGradientModel, θ)
    xas_response_C(g_model, f_model, A, B, [embedding,] θ, ω_grid; Γ, kwargs...)

Complex XAS tensor `C(ω) = X_A' * G(ω) * X_B` with axes `(A, B, ω)`.
The columns of `X_A` and `X_B` are transitions from the initial state.
For a multiplet this is the normalized trace over the ground manifold.
"""
xas_response_C(model::XASGradientModel, θ::AbstractVector) = first(_xas_response(model, θ, nothing))

function xas_response_C(gm, fm, A, B, E, θ, ω; kwargs...)
    return xas_response_C(XASGradientModel(gm, fm, A, B, E, ω; kwargs...), θ)
end

xas_response_C(gm, fm, A, B, θ, ω; embedding=nothing, kwargs...) =
    xas_response_C(gm, fm, A, B, embedding, θ, ω; kwargs...)

"""
    xas_response_jvp(model::XASGradientModel, θ, θ̇)
    xas_response_jvp(g_model, f_model, A, B, [embedding,] θ, θ̇, ω_grid; Γ, kwargs...)

Differentiate the complex response along `θ̇`, including the initial energy,
the transition sources and the final Hamiltonian. Contract complex
polarisation vectors before taking an imaginary part.
"""
function xas_response_jvp(model::XASGradientModel, θ::AbstractVector, θ̇::AbstractVector)
    _, J = _xas_response(model, θ, θ̇)
    return dropdims(J; dims=4)
end

function xas_response_jvp(gm, fm, A, B, E, θ, θ̇, ω; kwargs...)
    return xas_response_jvp(XASGradientModel(gm, fm, A, B, E, ω; kwargs...), θ, θ̇)
end

xas_response_jvp(gm, fm, A, B, θ, θ̇, ω; embedding=nothing, kwargs...) =
    xas_response_jvp(gm, fm, A, B, embedding, θ, θ̇, ω; kwargs...)

_intensity(C) = (-1 / π) .* imag.(C)

"""
    spectrum(model, θ; polarisation=nothing)

Return `-imag(C)/π` with axes `(A, B, ω)`. With `polarisation=ε`, return
`-imag(ε' * C * ε)/π` with singleton operator axes, retaining the phase
needed for circular dichroism. For matching XAS transitions this equals
`Spectroscopy.polarise(result, ε) / π`. Use [`xas_response_C`](@ref)
to access the full complex tensor.
"""
function spectrum(model::XASGradientModel, θ::AbstractVector; polarisation=nothing)
    return _intensity(first(_xas_response(model, θ, nothing, polarisation)))
end

"""
    spectrum_and_jvp(model, θ, θ̇; polarisation=nothing)

Return the intensity and its derivative along `θ̇` with the same
polarisation convention as [`spectrum`](@ref).
"""
function spectrum_and_jvp(model::XASGradientModel, θ::AbstractVector, θ̇::AbstractVector;
                          polarisation=nothing)
    C, J = _xas_response(model, θ, θ̇, polarisation)
    return _intensity(C), _intensity(dropdims(J; dims=4))
end

"""
    jacobian(model, θ; polarisation=nothing)

Return intensity derivatives with a final parameter axis. All columns
share the ground-state calculation and the frequency-dependent solves.
"""
function jacobian(model::XASGradientModel, θ::AbstractVector; polarisation=nothing)
    return _intensity(last(_xas_response(model, θ, I, polarisation)))
end

"""
    spectrum_with_pullback(model, θ; polarisation=nothing)

Return the spectrum and a reusable pullback. Given a real cotangent with
the shape of the spectrum, the pullback contracts the stored Jacobian
to obtain a gradient with one entry per parameter.
"""
function spectrum_with_pullback(model::XASGradientModel, θ::AbstractVector; polarisation=nothing)
    C, J = _xas_response(model, θ, I, polarisation)
    S = _intensity(C)
    derivatives = reshape(_intensity(J), length(S), n_params(model))
    function pullback(λ::AbstractArray)
        size(λ) == size(S) || throw(DimensionMismatch("cotangent must have shape $(size(S))"))
        eltype(λ) <: Real && all(isfinite, λ) || throw(ArgumentError("cotangent must be real and finite"))
        return derivatives' * vec(λ)
    end
    return S, pullback
end

"""
    fit_spectrum(model, target, θ0; optimizer, options, loss_weights)

Fit parameters by minimizing `½ ‖loss_weights .* (spectrum(model, θ) - target)‖²`.
Load Optim with `using Optim`. Returns `(θ, loss, result)`.
"""
function fit_spectrum end

fit_spectrum(::XASGradientModel, args...; kwargs...) =
    error("fit_spectrum requires Optim.jl. Load it with `using Optim`.")
