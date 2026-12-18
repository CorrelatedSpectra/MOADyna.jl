# =====================================================================
# Density-density interaction
# =====================================================================

"""
    density_density(site::FermionSite, orbital_pairs; U, J = 0, Up = U - 2J)

Construct the density terms of the Kanamori interaction. Each `(down, up)`
pair gives the two mode indices of one orbital on `site`. The intra-orbital
repulsion is `U`. Electrons in different orbitals interact with strength
`Up - J` for parallel spins and `Up` for opposite spins.

    H_DD =  U      Σ_α        n_α↑ n_α↓
         + (Up−J)  Σ_{α<β,σ}  n_ασ n_βσ
         +  Up     Σ_{α<β,σ}  n_ασ n_β,−σ
"""
function density_density(site::FermionSite, pairs::AbstractVector;
                         U, J = 0, Up = U - 2J)
    isempty(pairs) && throw(ArgumentError("density_density requires at least one orbital pair"))
    out = sum(U * n(site, u) * n(site, d) for (d, u) in pairs)
    for i in eachindex(pairs), j in (i+1):lastindex(pairs)
        a_d, a_u = pairs[i]
        b_d, b_u = pairs[j]
        out += (Up - J) * (n(site, a_u) * n(site, b_u) + n(site, a_d) * n(site, b_d))
        out += Up * (n(site, a_u) * n(site, b_d) + n(site, a_d) * n(site, b_u))
    end
    return out
end

# =====================================================================
# Full Kanamori interaction
# =====================================================================

"""
    kanamori(site::FermionSite, orbital_pairs; U, J, Up = U - 2J)

Construct the spin-rotation-invariant Kanamori interaction. Each orbital
is a pair of `(down, up)` mode indices. Hund's exchange `J` adds spin flip
and pair hopping to [`density_density`](@ref).

    H     = H_DD + H_SF + H_PH
    H_SF  = −J Σ_{α≠β} c†(α,↑) c(α,↓) c†(β,↓) c(β,↑)   # spin-flip
    H_PH  =  J Σ_{α≠β} c†(α,↑) c†(α,↓) c(β,↓) c(β,↑)   # pair-hop
"""
function kanamori(site::FermionSite, pairs::AbstractVector;
                  U, J, Up = U - 2J)
    H = density_density(site, pairs; U, J, Up)

    for i in eachindex(pairs), j in eachindex(pairs)
        i == j && continue
        a_d, a_u = pairs[i]
        b_d, b_u = pairs[j]
        H += -J * cdag(site, a_u) * c(site, a_d) * cdag(site, b_d) * c(site, b_u)
        H += J * cdag(site, a_u) * cdag(site, a_d) * c(site, b_d) * c(site, b_u)
    end
    return H
end

# =====================================================================
# Spin operators on FermionSite — orbital-pair primitives
# =====================================================================

"""
    Sz(site::FermionSite, orbital_pairs) -> OperatorSum

z-component of total spin on a `FermionSite` restricted to a list of
orbital mode pairs `[(dn, up), …]`:

    Sz = (1/2) Σ_α (n(α, up) − n(α, dn))
"""
function Sz(site::FermionSite, orbital_pairs::AbstractVector)
    isempty(orbital_pairs) && throw(ArgumentError("Sz requires at least one orbital pair"))
    return sum((1//2) * (n(site, p[2]) - n(site, p[1])) for p in orbital_pairs)
end

"""
    Splus(site::FermionSite, orbital_pairs) -> OperatorSum

Raising operator S₊ = Σ_α c†(α, up) c(α, dn) on a `FermionSite`.
"""
function Splus(site::FermionSite, orbital_pairs::AbstractVector)
    isempty(orbital_pairs) && throw(ArgumentError("Splus requires at least one orbital pair"))
    return sum(cdag(site, p[2]) * c(site, p[1]) for p in orbital_pairs)
end

"""
    Sminus(site::FermionSite, orbital_pairs) -> OperatorSum

Lowering operator S₋ = (S₊)† on a `FermionSite`.
"""
Sminus(site::FermionSite, orbital_pairs::AbstractVector) =
    adjoint(Splus(site, orbital_pairs))

"""
    Sx(site::FermionSite, orbital_pairs) -> OperatorSum

x-component of total spin: Sx = (1/2)(S₊ + S₋) on a `FermionSite`.
"""
Sx(site::FermionSite, orbital_pairs::AbstractVector) =
    (1//2) * (Splus(site, orbital_pairs) + Sminus(site, orbital_pairs))

"""
    Sy(site::FermionSite, orbital_pairs) -> OperatorSum

y-component of total spin: Sy = (−i/2)(S₊ − S₋) on a `FermionSite`.
"""
Sy(site::FermionSite, orbital_pairs::AbstractVector) =
    (-im/2) * (Splus(site, orbital_pairs) - Sminus(site, orbital_pairs))

"""
    Ssqr(site::FermionSite, orbital_pairs) -> OperatorSum

Total spin squared S² = Sx² + Sy² + Sz² on a `FermionSite`.
"""
function Ssqr(site::FermionSite, orbital_pairs::AbstractVector)
    sx = Sx(site, orbital_pairs)
    sy = Sy(site, orbital_pairs)
    sz = Sz(site, orbital_pairs)
    return sx*sx + sy*sy + sz*sz
end
