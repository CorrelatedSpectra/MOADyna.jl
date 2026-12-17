function _validate_threading(threaded)
    (threaded === :auto || threaded === true || threaded === false) ||
        throw(ArgumentError("threaded must be :auto, true, or false; got $(repr(threaded))"))
    return threaded
end

function _prepare_action(H; threaded=:auto)
    _validate_threading(threaded)
    return H
end

function _build_action(A::OperatorSum, basis::EagerBasis;
                       backend::Symbol=:sparse, threaded=:auto)
    _validate_threading(threaded)
    backend === :sparse && return assemble(A, basis)
    backend === :matrixfree && return matrixfree(A, basis; threaded)
    throw(ArgumentError("backend must be :sparse or :matrixfree; got $(repr(backend))"))
end

_action_backend(::Any) = :sparse

_transition_action(A::OperatorSum, basis, H; threaded=:auto) =
    _build_action(A, basis; backend=_action_backend(H), threaded)
_transition_action(A::AbstractMatrix, basis, H; threaded=:auto) =
    A

function _validate_action_basis(H, basis)
    size(H, 1) == size(H, 2) == length(basis) || throw(DimensionMismatch(
        "Hamiltonian dimensions $(size(H)) do not match basis size $(length(basis))"))
    _validate_action_coordinates(H, basis)
    return nothing
end

_validate_action_coordinates(H, basis) = nothing

@inline function _foreach_transition(f, plan, basis, i, scratch)
    offset = state_offset(basis, i)
    for term in plan.terms
        _term_precheck_fails(plan, term, basis.states, offset) && continue
        copy_state!(scratch, basis.states, offset, basis.nwords)
        phase = _apply_chain_rtl!(scratch, plan, term)
        iszero(phase) && continue
        f(scratch, term.coef * phase)
    end
    return nothing
end

@inline function _foreach_projected_element(f, plan::CompiledHamiltonian{T}, basis, i,
                                            index, scratch) where {T}
    offset = state_offset(basis, i)
    for group in plan.term_groups
        coefficient::T = zero(T)
        j = 0
        for k in group
            term = plan.terms[k]
            _term_precheck_fails(plan, term, basis.states, offset) && continue
            copy_state!(scratch, basis.states, offset, basis.nwords)
            phase = _apply_chain_rtl!(scratch, plan, term)
            iszero(phase) && continue
            if j == 0
                j = _state_index(index, scratch)
                j == 0 && break
            end
            coefficient += term.coef * phase
        end
        iszero(coefficient) || f(j, coefficient)
    end
    return nothing
end

function _projected_column!(column, plan, basis, i, index, scratch)
    empty!(column)
    _foreach_projected_element(plan, basis, i, index, scratch) do j, value
        column[j] = value
    end
    return column
end

const _OperatorAction = Union{_SparseRowAction,MatrixFreeOperator}

function _action_mul!(Y, A, X, alpha, beta)
    Base.require_one_based_indexing(Y, X)
    size(X, 1) == size(A, 2) && size(Y, 1) == size(A, 1) && size(Y, 2) == size(X, 2) ||
        throw(DimensionMismatch("operator action has incompatible input/output dimensions"))
    Base.mightalias(Y, X) && throw(ArgumentError("output must not alias the input"))
    _aliases_storage(Y, A) && throw(ArgumentError("output must not alias operator or basis storage"))
    if iszero(alpha)
        iszero(beta) ? fill!(Y, zero(eltype(Y))) : (Y .*= beta)
        return Y
    end
    return _mul_rows!(Y, A, X, alpha, beta)
end

# Leave structured right-hand sides to LinearAlgebra.
LinearAlgebra.mul!(Y::StridedVector, A::_OperatorAction, X::StridedVector,
                   alpha::Number, beta::Number) = _action_mul!(Y, A, X, alpha, beta)
LinearAlgebra.mul!(Y::StridedMatrix, A::_OperatorAction, X::StridedMatrix,
                   alpha::Number, beta::Number) = _action_mul!(Y, A, X, alpha, beta)
LinearAlgebra.mul!(Y::StridedVector, A::_OperatorAction, X::StridedVector) =
    _action_mul!(Y, A, X, true, false)
LinearAlgebra.mul!(Y::StridedMatrix, A::_OperatorAction, X::StridedMatrix) =
    _action_mul!(Y, A, X, true, false)

function Base.:*(A::_OperatorAction, x::StridedVector)
    y = Vector{promote_type(eltype(A), eltype(x))}(undef, size(A, 1))
    return mul!(y, A, x)
end

function Base.:*(A::_OperatorAction, X::StridedMatrix)
    Y = Matrix{promote_type(eltype(A), eltype(X))}(undef, size(A, 1), size(X, 2))
    return mul!(Y, A, X)
end
