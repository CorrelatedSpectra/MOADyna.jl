_has_polarisation(md) = get(md, :T_is_vector_input, false) ||
    get(md, :T_in_is_vector_input, false) || get(md, :T_out_is_vector_input, false)

"""
    polarise(result)
    polarise(result, ε)
    polarise(result, ε_in, ε_out)

Return real intensity for scalar transitions or fluorescence yield. For
tensor XAS, supply a polarisation vector to obtain `-imag(ε' * χ * ε)`.
For RIXS use incident and outgoing vectors in the respective transition
orders. Their contraction is

    -Im Σᵢⱼₖₗ conj(ε_in[i]) ε_out[j] χ[i,j,k,l] conj(ε_out[k]) ε_in[l].

Initial-state and frequency axes are preserved.
"""
function polarise(result::SpectraTensor)
    _has_polarisation(result.metadata) &&
        throw(ArgumentError("supply polarisation vectors for a tensor spectrum"))
    return eltype(result.tensor) <: Complex ? -imag.(result.tensor) : copy(result.tensor)
end

function polarise(result::SpectraTensor, ε::AbstractVector)
    md = result.metadata
    md[:function] === :xas && get(md, :T_is_vector_input, false) ||
        throw(ArgumentError("one polarisation vector requires tensor XAS"))
    n = md[:n_T]
    length(ε) == n || throw(DimensionMismatch("expected $n polarisation components"))
    x = result.tensor
    v = Vector{eltype(x)}(ε)
    out = Array{Float64}(undef, size(x)[3:end])
    for (i, block) in enumerate(eachslice(reshape(x, n, n, :); dims=3))
        out[i] = -imag(dot(v, block, v))
    end
    return out
end

function polarise(result::SpectraTensor, ε_in::AbstractVector, ε_out::AbstractVector)
    md = result.metadata
    md[:function] === :rixs && _has_polarisation(md) ||
        throw(ArgumentError("two polarisation vectors require tensor RIXS"))
    ni, no = md[:n_T_in], md[:n_T_out]
    length(ε_in) == ni && length(ε_out) == no ||
        throw(DimensionMismatch("expected $ni incident and $no outgoing components"))
    x = result.tensor
    incoming = Vector{eltype(x)}(ε_in)
    outgoing = Vector{eltype(x)}(ε_out)
    left = kron(conj.(outgoing), incoming)
    right = kron(incoming, conj.(outgoing))
    out = Array{Float64}(undef, size(x)[5:end])
    for (i, block) in enumerate(eachslice(reshape(x, ni*no, no*ni, :); dims=3))
        out[i] = -imag(dot(left, block, right))
    end
    return out
end
