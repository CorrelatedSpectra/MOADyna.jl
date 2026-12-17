# =====================================================================
# rotate — single-particle basis change on many-body operators
# =====================================================================

"""
    rotate(op::OperatorSum, h_in::Hilbert, U::AbstractMatrix;
           h_out::Hilbert = h_in, project::Bool = false) -> OperatorSum

Apply a single-particle basis change to a fermionic operator. In the
Sakurai convention,

    U[j, i] = ⟨e_old_j | e_new_i⟩

Rows index the old basis and columns index the new basis. The corresponding
ladder substitutions give the one-body transformation `h_new = U' * h_old * U`.

    c_old_j   →  Σ_i      U[j, i]  · c_new_i
    c†_old_j  →  Σ_i conj(U[j, i]) · c†_new_i

`h_in` and `h_out` fix the input and output mode ordering.

By default `U` must be square and unitary. For projection onto an
orthonormal subspace, pass `project=true` and a matching `h_out`. The
columns must satisfy `‖U†U − I‖₂ < max(1e-10, 100eps(T))`, where `T` is
the real floating-point precision of `U`. Projection can discard modes
and need not be reversible.
"""
function rotate(op::OperatorSum, h_in::Hilbert, U::AbstractMatrix;
                h_out::Hilbert = h_in, project::Bool = false)
    modes_in = _fermion_modes(h_in)
    modes_out = h_out === h_in ? modes_in : _fermion_modes(h_out)
    n_in, n_out = length(modes_in), length(modes_out)
    !project && size(U, 1) != size(U, 2) &&
        throw(ArgumentError("rotate requires square U. Use project=true for projection."))
    size(U) == (n_in, n_out) || throw(DimensionMismatch(
        "rotate expected a $n_in × $n_out matrix, got $(size(U))"))
    n_in >= n_out || throw(ArgumentError("projection requires at least as many input as output modes"))
    tol = max(1e-10, 100 * eps(real(float(eltype(U)))))
    # Compute the spectral norm in a dense floating type, including for sparse
    # rotations and integer permutations.
    V = convert(Matrix{eltype(U) <: Real ? Float64 : ComplexF64}, U)
    all(isfinite, V) || throw(ArgumentError("rotate requires finite matrix entries"))
    residual = opnorm(V' * V - I, 2)
    residual < tol || throw(ArgumentError(
        "rotate requires orthonormal columns (‖U†U − I‖₂ = $residual, tolerance $tol)"))

    T = promote_type(eltype(op), eltype(U))
    idx = Dict((site, label) => i for (i, (site, label)) in enumerate(modes_in))
    H1 = nothing
    other = OperatorSum{T}()
    for term in op
        chain = term.chain
        if length(chain) == 2 && chain[1].kind === :cdag && chain[2].kind === :c
            # Gather all one-body terms for a single change of basis.
            H1 === nothing && (H1 = zeros(T, n_in, n_in))
            a, b = chain
            H1[idx[(a.site, a.label)], idx[(b.site, b.label)]] += term.coefficient
        else
            _push!(other, term.coefficient, chain)
        end
    end
    out = if H1 === nothing
        OperatorSum{T}()
    else
        rotated = convert(Matrix{T}, U' * H1 * U)
        onebody(ishermitian(H1) ? Hermitian(rotated) : rotated, modes_out)
    end
    isempty(other) && return out
    expanded = OperatorSum{T}()
    for term in other
        _rotate_term!(expanded, term, U, idx, modes_out)
    end
    other == other' || return _add_inplace!(out, expanded)

    # Pair conjugate chains so forward and reverse matrix elements accumulate
    # contributions in the same order, including after projection.
    for (chain, term) in expanded.terms
        haskey(out.terms, chain) && continue
        sign, reverse = only(canonicalize(_adjoint_chain(chain)))
        if reverse == chain
            _push!(out, real(term.coefficient), chain)
        else
            _push!(out, term.coefficient, chain)
            _push!(out, sign * conj(term.coefficient), reverse)
        end
    end
    return out
end

function _rotate_term!(out::OperatorSum{T}, term, U, idx, modes) where {T}
    isempty(term.chain) && return _push!(out, term.coefficient, ())
    choices = map(term.chain) do entry
        _is_fermionic(entry) || throw(ArgumentError("rotate requires fermionic ladder operators"))
        row = idx[(entry.site, entry.label)]
        replacements = Tuple{T,LadderEntry}[]
        for i in eachindex(modes)
            u = U[row, i]
            iszero(u) && continue
            weight = entry.kind === :cdag ? conj(u) : u
            push!(replacements, (weight, LadderEntry(entry.kind, modes[i]...)))
        end
        replacements
    end
    for factors in Iterators.product(choices...)
        coef = prod(first, factors; init=T(term.coefficient))
        for (sign, chain) in canonicalize(map(last, factors))
            _push!(out, sign == 1 ? coef : -coef, chain)
        end
    end
    return out
end
