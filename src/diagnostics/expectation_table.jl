"""
    expectation_table(sys, basis, ops_list; digits=3, header=true) -> String
    expectation_table(states, ops_list; digits=3, header=true) -> String

Report the energy and the real part of each expectation value for all
eigenstates. Supply Hermitian operators as `"name" => operator` pairs.
An `Eigenstates` or `SelectedEigen` result carries its own basis.

`digits` controls rounding. Set `header=false` to omit the column names.
"""
expectation_table(sys::Union{Eigenstates,SelectedEigen}, ops_list; kwargs...) =
    expectation_table(sys, sys.basis, ops_list; kwargs...)

function expectation_table(sys, basis::AbstractBasis,
                           ops_list::AbstractVector{<:Pair{<:AbstractString, <:OperatorSum}};
                           digits::Int = 3,
                           header::Bool = true)
    sys = _eigenpairs(sys, basis)
    n_states = length(sys.values)
    names    = String[String(name) for (name, _) in ops_list]

    # Compute everything first so column widths can size to content.
    fmt(x::Real) = string(round(float(x); digits = digits))
    i_strs = [string(i) for i in 1:n_states]
    E_strs = [fmt(sys.values[i]) for i in 1:n_states]
    val_strs = Matrix{String}(undef, n_states, length(ops_list))
    for (j, (_, op)) in enumerate(ops_list)
        M = matrixfree(op, basis)
        MV = n_states == 0 ? sys.vectors : M * sys.vectors
        for i in 1:n_states
            val_strs[i, j] = fmt(real(dot(@view(sys.vectors[:, i]), @view(MV[:, i]))))
        end
    end

    # Column widths — at least as wide as the header label, with one
    # space of padding so adjacent columns don't visually collide.
    pad = 2
    w_i = max(length("i"), maximum(length, i_strs; init = 1)) + pad
    w_E = max(length("E"), maximum(length, E_strs; init = 1)) + pad
    w_ops = [max(length(names[j]),
                 maximum(length, @view val_strs[:, j]; init = 1)) + pad
             for j in eachindex(names)]

    io = IOBuffer()
    if header
        print(io, rpad("i", w_i), rpad("E", w_E))
        for j in eachindex(names)
            print(io, rpad(names[j], w_ops[j]))
        end
        println(io)
    end
    for i in 1:n_states
        print(io, rpad(i_strs[i], w_i), rpad(E_strs[i], w_E))
        for j in eachindex(names)
            print(io, rpad(val_strs[i, j], w_ops[j]))
        end
        println(io)
    end
    return String(take!(io))
end
