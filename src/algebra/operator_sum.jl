# =====================================================================
# OperatorSum — typed symbolic sum of operator terms
# =====================================================================
#
# Terms are keyed in an OrderedDict by their chain id (the tuple of
# LadderEntry's in the order they appear). The empty chain `()` is the
# constant / identity term — a bare scalar `α` lifts to `OperatorTerm(α, ())`.

"""
    Chain

A tuple of `LadderEntry`s in the order written (no normal-ordering).
The empty tuple `()` is the constant / identity term.
"""
const Chain = Tuple{Vararg{LadderEntry}}

"""
    OperatorTerm{T<:Number}

Each term in an `OperatorSum` stores a coefficient and an ordered chain.

```julia
for term in op
    println(term.coefficient, " × ", term.chain)
end
```
"""
struct OperatorTerm{T<:Number}
    coefficient::T
    chain::Chain
end

Base.show(io::IO, t::OperatorTerm) = begin
    print(io, t.coefficient)
    if isempty(t.chain)
        print(io, " * I")
    else
        for e in t.chain
            print(io, " * ", e)
        end
    end
end

"""
    OperatorSum{T<:Number}

A sum with coefficient type `eltype(op) == T`. Iteration yields `OperatorTerm`s
in insertion order, with identical chains combined.
"""
struct OperatorSum{T<:Number}
    terms::OrderedDict{Chain, OperatorTerm{T}}
end

OperatorSum{T}() where {T<:Number} = OperatorSum(OrderedDict{Chain, OperatorTerm{T}}())

# --- Construct a one-term sum (called from operators.jl) ---

function _make_oneterm(e::LadderEntry)
    chain::Chain = (e,)
    term = OperatorTerm(1.0, chain)
    d = OrderedDict{Chain, OperatorTerm{Float64}}()
    d[chain] = term
    return OperatorSum{Float64}(d)
end

# --- Identity / zero ---

"""
    one(::OperatorSum{T}) -> OperatorSum{T}
    one(::Type{OperatorSum{T}}) -> OperatorSum{T}

The identity operator: a one-term sum with empty chain `()` and coefficient `one(T)`.
"""
function Base.one(::Type{OperatorSum{T}}) where {T<:Number}
    d = OrderedDict{Chain, OperatorTerm{T}}()
    d[()] = OperatorTerm(one(T), ())
    return OperatorSum{T}(d)
end
Base.one(::OperatorSum{T}) where {T<:Number} = one(OperatorSum{T})

"""
    zero(::OperatorSum{T}) -> OperatorSum{T}

The zero operator: an empty sum.
"""
Base.zero(::OperatorSum{T}) where {T} = OperatorSum{T}()
Base.zero(::Type{OperatorSum{T}}) where {T<:Number} = OperatorSum{T}()

# --- Iteration / length ---

Base.eltype(::Type{OperatorSum{T}}) where {T} = T
Base.IteratorEltype(::Type{<:OperatorSum}) = Base.EltypeUnknown()
Base.length(op::OperatorSum) = length(op.terms)
Base.isempty(op::OperatorSum) = isempty(op.terms)
Base.iterate(op::OperatorSum, args...) = iterate(values(op.terms), args...)

LinearAlgebra.dot(a::OperatorSum, b::OperatorSum) = adjoint(a) * b

# --- Display ---

function Base.show(io::IO, op::OperatorSum{T}) where {T}
    print(io, "OperatorSum{", T, "} with ", length(op), " term(s)")
    if length(op) <= 6
        for term in op
            print(io, "\n  ", term)
        end
    else
        for (i, term) in enumerate(op)
            i > 4 && (print(io, "\n  ⋮"); break)
            print(io, "\n  ", term)
        end
    end
end
