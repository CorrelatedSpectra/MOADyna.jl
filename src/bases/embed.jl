"""
    embed(X, from => to)

Embed a vector or the columns of a matrix into a larger basis. The bases
must share a mode encoding and every state in `from` must occur in `to`.
Amplitudes on additional states are zero.
"""
function embed(X::AbstractVecOrMat, bases::Pair{<:EagerBasis,<:EagerBasis})
    from, to = bases
    Base.require_one_based_indexing(X)
    size(X, 1) == length(from) || throw(DimensionMismatch(
        "expected $(length(from)) source amplitudes, got $(size(X, 1))"))
    _same_encoding(from.encoding, to.encoding) ||
        throw(ArgumentError("embedding requires identical site and mode encodings"))
    Y = X isa AbstractVector ? zeros(eltype(X), length(to)) :
                              zeros(eltype(X), length(to), size(X, 2))
    # Both lists are sorted in the same word order. Scan the destination once.
    j = 1
    for i in 1:length(from)
        state = get_state(from, i)
        while j <= length(to) && _state_less_query(to, j, state)
            j += 1
        end
        j <= length(to) && !_query_less_state(state, to, j) ||
            throw(ArgumentError("destination basis omits source state $i"))
        @inbounds for col in axes(X, 2)
            Y[j, col] = X[i, col]
        end
        j += 1
    end
    return Y
end
