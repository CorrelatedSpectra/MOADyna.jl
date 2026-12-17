using WignerSymbols: clebschgordan

"""
    lift_spin(h::AbstractMatrix)

Copy a spin-independent orbital matrix into both spin channels as
`kron(h, I(2))`. The two modes of each orbital are ordered down, up.
"""
lift_spin(h::AbstractMatrix) = kron(h, I(2))

"""
    to_real(m::ShellModel, shell::Symbol; order=nothing)
    to_real(m::ShellModel, shells; order=nothing)

Return the unitary whose columns are real cubic harmonics expressed in
the spherical basis, with Condon–Shortley phases and spin varying fastest.
A tuple or vector of shell names gives a block-diagonal matrix in that order.
Only s, p and d shells are supported.

The default Questaal order is `(:y, :z, :x)` for p and
`(:xy, :yz, :z2, :xz, :x2y2)` for d. Use `order=:wannier90` for
`(:z, :x, :y)` and `(:z2, :xz, :yz, :x2y2, :xy)`, respectively.
An explicit tuple or vector of orbital names applies to every selected
shell. Names may include the shell letter, e.g. `:px` or `:dz2`.

For a spin-independent matrix `h` in the specified real order, the
spherical matrix is `U * lift_spin(h) * U'`, where `U = to_real(m, shells; order)`.
"""
function to_real(m::ShellModel, shell::Symbol; order=nothing)
    ell = ell_of(m, shell)
    if ell == 0
        U = ones(ComplexF64, 1, 1)
        names = (:s,)
    elseif ell == 1
        U = _to_real_p()
        names = (:y, :z, :x)
    elseif ell == 2
        U = _to_real_d()
        names = (:xy, :yz, :z2, :xz, :x2y2)
    else
        throw(ArgumentError("to_real: unsupported $(_ORBITAL_CHARS[ell+1])-shell (ℓ=$ell)"))
    end
    order === nothing && return lift_spin(U)
    if order === :wannier90
        order = ((:s,), (:z, :x, :y), (:z2, :xz, :yz, :x2y2, :xy))[ell+1]
    end
    order isa Union{Tuple,AbstractVector} && length(order) == length(names) ||
        throw(ArgumentError("supply a permutation of $names or :wannier90"))
    prefix = _ORBITAL_CHARS[ell+1]
    cols = Int[]
    for label in order
        i = findfirst(name -> label === name || (ell > 0 && label === Symbol(prefix, name)), names)
        isnothing(i) && throw(ArgumentError("invalid orbital $label for shell $shell"))
        push!(cols, i)
    end
    allunique(cols) || throw(ArgumentError("orbital names must be distinct"))
    return lift_spin(U[:, cols])
end

function to_real(m::ShellModel, shells::Union{Tuple,AbstractVector}; order=nothing)
    allunique(shells) || throw(ArgumentError("shells must be distinct"))
    dim = sum(s -> length(range_of(m, s)), shells; init=0)
    U = zeros(ComplexF64, dim, dim)
    offset = 0
    for shell in shells
        block = to_real(m, shell; order)
        rows = offset+1:offset+size(block, 1)
        U[rows, rows] = block
        offset = last(rows)
    end
    return U
end

# --- helpers: hand-written orbital blocks, Condon-Shortley standard tesseral ---

function _to_real_p()
    # Rows: m_old = -1, 0, +1. Cols: m_K = -1, 0, +1 → (p_y, p_z, p_x).
    inv_sqrt2 = 1 / sqrt(2)
    U = zeros(ComplexF64, 3, 3)
    # col 1 (p_y, m_K = -1): (i/√2)(|m=-1⟩ + |m=+1⟩)
    U[1, 1] = im * inv_sqrt2
    U[3, 1] = im * inv_sqrt2
    # col 2 (p_z, m_K = 0): |m=0⟩
    U[2, 2] = 1
    # col 3 (p_x, m_K = +1): (1/√2)(|m=-1⟩ - |m=+1⟩)
    U[1, 3] = inv_sqrt2
    U[3, 3] = -inv_sqrt2
    return U
end

"""
    to_jlmj(m::ShellModel, shell::Symbol) -> Matrix{ComplexF64}

Build the (ℓ m_ℓ, σ) → (ℓ j m_j) basis-change matrix for one shell of
the model. Shape is `2(2ℓ+1) × 2(2ℓ+1)`; columns are the new
`|ℓ, j, m_j⟩` basis vectors expressed in the old `|ℓ, m_ℓ, σ⟩` basis
(Sakurai convention, matching `MOADyna.Algebra.rotate`):

    U[ old=(m_ℓ, σ), new=(j, m_j) ] = ⟨ℓ, m_ℓ; 1/2, σ | j, m_j⟩

(standard Condon-Shortley Clebsch-Gordan).

Old-basis (row) ordering: m-major + dn-then-up, **spin FAST** —
`(m_ℓ=-ℓ, σ=-1//2), (m_ℓ=-ℓ, σ=+1//2), (m_ℓ=-ℓ+1, σ=-1//2), …`.

New-basis (column) ordering: j ascending then m_j ascending; j ranges
over {ℓ-1/2, ℓ+1/2} (the j=ℓ-1/2 block is omitted for ℓ=0).
  * ℓ=0 (s): `(1/2, ±1/2)`.
  * ℓ=1 (p): `(1/2,-1/2), (1/2,+1/2), (3/2,-3/2), …, (3/2,+3/2)`.
  * ℓ=2 (d): `(3/2,-3/2), …, (3/2,+3/2), (5/2,-5/2), …, (5/2,+5/2)`.

`Rational{Int}` half-integer literals (`1//2`, `3//2`) are required by
`WignerSymbols.clebschgordan`.
"""
function to_jlmj(m::ShellModel, shell::Symbol)
    ell = ell_of(m, shell)
    if ell == 0
        # s-shell: only j = 1/2. CG ⟨0,0; 1/2, σ | 1/2, m_j⟩ = δ_{σ, m_j}.
        return ComplexF64[1 0; 0 1]
    end
    # New-basis columns: j ascending, then m_j ascending.
    j_values = (ell - 1//2, ell + 1//2)
    cols_jmj = Tuple{Rational{Int}, Rational{Int}}[]
    for j in j_values
        for m_j in (-j):j
            push!(cols_jmj, (j, m_j))
        end
    end
    n_dim = 2 * (2 * ell + 1)
    @assert length(cols_jmj) == n_dim
    U = zeros(ComplexF64, n_dim, n_dim)
    # CG conservation: m_ℓ + σ = m_j ⇒ at most two nonzero σ per column.
    ell_r = Rational{Int}(ell)
    for (col_idx, (j, m_j)) in enumerate(cols_jmj)
        for σ in (-1//2, +1//2)
            m_l = m_j - σ                  # forced by CG conservation
            (m_l < -ell_r || m_l > ell_r) && continue
            cg = clebschgordan(ell_r, m_l, 1//2, σ, j, m_j)
            iszero(cg) && continue
            # Old-basis row index: m-major + dn-then-up (spin FAST).
            m_l_int = Int(m_l)             # m_l is integer for this CG
            σ_idx = (σ == -1//2) ? 1 : 2
            row_idx = 2 * (m_l_int + ell) + σ_idx
            U[row_idx, col_idx] = ComplexF64(Float64(cg))
        end
    end
    return U
end

function _to_real_d()
    # Rows: m_old = -2, -1, 0, +1, +2. Cols: m_K = -2, -1, 0, +1, +2.
    inv_sqrt2 = 1 / sqrt(2)
    U = zeros(ComplexF64, 5, 5)
    # col 1 (d_xy, m_K = -2): (i/√2)(|m=-2⟩ - |m=+2⟩)
    U[1, 1] = im * inv_sqrt2
    U[5, 1] = -im * inv_sqrt2
    # col 2 (d_yz, m_K = -1): (i/√2)(|m=-1⟩ + |m=+1⟩)
    U[2, 2] = im * inv_sqrt2
    U[4, 2] = im * inv_sqrt2
    # col 3 (d_{3z²-r²}, m_K = 0): |m=0⟩
    U[3, 3] = 1
    # col 4 (d_xz, m_K = +1): (1/√2)(|m=-1⟩ - |m=+1⟩)
    U[2, 4] = inv_sqrt2
    U[4, 4] = -inv_sqrt2
    # col 5 (d_{x²-y²}, m_K = +2): (1/√2)(|m=-2⟩ + |m=+2⟩)
    U[1, 5] = inv_sqrt2
    U[5, 5] = inv_sqrt2
    return U
end
