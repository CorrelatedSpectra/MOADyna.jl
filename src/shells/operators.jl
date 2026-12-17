"""
    onebody(h, m::ShellModel, shells=m.shells; hermitian=false)

Build a one-body operator on the named shells in the supplied order.
Each orbital has two consecutive modes, down then up. For a spin-independent
orbital matrix use [`lift_spin`](@ref) first.

Set `hermitian=true` for a Hamiltonian after a numerical basis change.
Require the infinity norm of `h - h'` to be at most `size(h, 1) * eps * ‖h‖∞`
at the working precision, symmetrize, and drop entries below that tolerance.
"""
function onebody(h::AbstractMatrix{T}, m::ShellModel, shells=m.shells;
                 hermitian::Bool=false) where {T<:Number}
    selected = shells isa Symbol ? (shells,) : shells
    modes = [(site_of(m, s), i) for s in selected for i in 1:length(range_of(m, s))]
    hermitian || return onebody(h, modes)
    size(h) == (length(modes), length(modes)) ||
        throw(DimensionMismatch("matrix size must match the $(length(modes)) selected modes"))
    tol = size(h, 1) * eps(real(float(T))) * opnorm(h, Inf)
    isfinite(tol) || throw(ArgumentError("onebody: matrix norm must be finite"))
    if !ishermitian(h)
        H = float(h)
        opnorm(H - H', Inf) <= tol ||
            throw(ArgumentError("onebody: matrix is not Hermitian within numerical precision"))
        half = H / 2
        h = Hermitian(half + half')
    end
    return chop(onebody(h, modes); tol)
end

# Shell names select whole shells. A pair selects magnetic quantum numbers
# within one shell, in the order given.
function _shell_sum(op, m, shells::Symbol...)
    return sum(op(m, s) for s in (isempty(shells) ? m.shells : shells))
end

_shell_sum(op, m, sel::Pair{Symbol,<:AbstractVector}) =
    sum(op(m, sel.first => mv) for mv in sel.second)

function _shell_sum(op, m, sel::Pair{Symbol,<:Integer})
    shell, mv = sel
    dn, up = _orbital_mode_pair(ell_of(m, shell), mv)
    return _orbital_op(op, site_of(m, shell), dn, up)
end

_orbital_op(::typeof(n), site, dn, up) = n(site, dn) + n(site, up)
_orbital_op(::typeof(Sz), site, dn, up) = (1//2) * (n(site, up) - n(site, dn))
_orbital_op(::typeof(Splus), site, dn, up) = cdag(site, up) * c(site, dn)

"""
    n(m::ShellModel, shells...)
    n(m::ShellModel, shell => m_values)

Number of electrons on the named shells (all shells by default) or on
one or more orbitals selected by magnetic quantum number, with both spins.
"""
n(m::ShellModel, args...) = _shell_sum(n, m, args...)
n(m::ShellModel, shell::Symbol) = n(site_of(m, shell))

"""
    Sz(m::ShellModel, shells...)
    Sz(m::ShellModel, shell => m_values)

Total z-spin on the selected shells or orbitals, in units of ℏ.
"""
Sz(m::ShellModel, args...) = _shell_sum(Sz, m, args...)
Sz(m::ShellModel, shell::Symbol) = Sz(m, shell => _m_values(ell_of(m, shell)))

"""
    Splus(m::ShellModel, shells...)
    Splus(m::ShellModel, shell => m_values)

Raise the spin on the selected shells or orbitals.
"""
Splus(m::ShellModel, args...) = _shell_sum(Splus, m, args...)
Splus(m::ShellModel, shell::Symbol) = Splus(m, shell => _m_values(ell_of(m, shell)))

"""
    Sminus(m::ShellModel, args...) -> OperatorSum

Lowering operator: Hermitian conjugate of `Splus`. Forms parallel to `Splus`.
"""
Sminus(m::ShellModel, args...) = adjoint(Splus(m, args...))

"""
    Sx(m::ShellModel, args...) -> OperatorSum

x-component of total spin. Same dispatch as `Sz`.
"""
Sx(m::ShellModel, args...) =
    (1//2) * (Splus(m, args...) + Sminus(m, args...))

"""
    Sy(m::ShellModel, args...) -> OperatorSum

y-component of total spin. Same dispatch as `Sz`.
"""
Sy(m::ShellModel, args...) =
    (-im/2) * (Splus(m, args...) - Sminus(m, args...))

# --- shell-keyed Ssqr = Sx² + Sy² + Sz² ---
#
# Extends Ssqr from Algebra (imported in Shells.jl) with ShellModel dispatch.

"""
    Ssqr(m::ShellModel, args...) -> OperatorSum

Total spin squared, `S² = Sx² + Sy² + Sz²`. Same dispatch table as
`Sx`/`Sy`/`Sz`: `args...` may be empty (total over all shells), a
single shell `Symbol`, a `Pair{Symbol, Int}` (single orbital), a
`Pair{Symbol, Vector{Int}}` (orbital subset), or several `Symbol`s
(multi-shell sum).

Extends `Ssqr(site::FermionSite, orbital_pairs)` from MOADyna.Algebra.
"""
function Ssqr(m::ShellModel, args...)
    sx = Sx(m, args...)
    sy = Sy(m, args...)
    sz = Sz(m, args...)
    return sx*sx + sy*sy + sz*sz
end
