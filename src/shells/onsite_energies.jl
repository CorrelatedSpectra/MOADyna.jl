"""
    onsite_energies(m::ShellModel;
                    anchors::AbstractVector{<:Pair{<:NamedTuple, <:Real}},
                    U::NamedTuple = NamedTuple(),
                    pairs::Tuple   = (),
                    shells         = nothing) -> NamedTuple

Anchor-based solver for shell onsite energies ε_s.

Each anchor pairs a configuration `NamedTuple` (e.g. `(Ni_3d=8, L_3d=10)`)
with its target total energy. The solver subtracts known interaction
corrections from each anchor target, then solves the resulting linear
system `Σ_s occ[s] · ε_s = residual` for the per-shell ε_s. The occupations
must have full column rank. Extra anchors give a least-squares fit. Use
only the selected shell names in `anchors`, `U`, and `pairs`, and supply
each cross-shell pair once.

# Keyword arguments

- `anchors` — vector of `config => energy` pairs. Configuration entries
  default to 0 for shells absent from the NamedTuple.
- `U` — NamedTuple of intra-shell Hubbard `U` scales, keyed by shell tag.
  Each ε_s row picks up the correction `occ[s](occ[s] − 1)/2 · U[s]`.
  Shells absent from `U` contribute zero (the bare onsite, no Hubbard).
- `pairs` — tuple of `Pair{Tuple{Symbol,Symbol}, <:Real}` cross-shell
  density-density couplings, e.g. `((:Ni_2p, :Ni_3d) => 6.5,)`. Each
  pair contributes `occ[a] · occ[b] · U_pair` to the residual.
- `shells` — optional ordering of shells to solve for (defaults to
  `m.shells`).

# Returns

A NamedTuple `(s1 = ε_1, s2 = ε_2, ...)` with one entry per shell in
`shells` (or `m.shells`).

# Example

```julia
m = ShellModel([:Ni_3d, :L_3d])
es = onsite_energies(m;
    U = (Ni_3d = 7.3,),
    anchors = [(Ni_3d=8, L_3d=10) => 0.0,
               (Ni_3d=9, L_3d=9)  => 4.7])
# es.Ni_3d ≈ -41.18888…, es.L_3d ≈ 12.51111…
```
"""
function onsite_energies(m::ShellModel;
                         anchors::AbstractVector{<:Pair{<:NamedTuple, <:Real}},
                         U::NamedTuple   = NamedTuple(),
                         pairs::Tuple    = (),
                         shells          = nothing)
    target_shells = shells === nothing ? m.shells : collect(shells)
    n_shells = length(target_shells)
    n_anchors = length(anchors)
    n_shells > 0 && allunique(target_shells) && all(s -> haskey(m.sites, s), target_shells) ||
        throw(ArgumentError("onsite_energies: select distinct shells from $(m.shells)"))
    n_anchors >= n_shells || throw(ArgumentError("supply at least $n_shells anchors"))
    function check_shell(s)
        s in target_shells || throw(ArgumentError("shell $s is not in the selected shells $target_shells"))
    end
    foreach(check_shell, keys(U))
    seen = Set{Tuple{Symbol,Symbol}}()
    for ((a, b), _) in pairs
        check_shell(a)
        check_shell(b)
        a != b || throw(ArgumentError("cross-shell couplings require two distinct shells"))
        pair = minmax(a, b)
        pair in seen && throw(ArgumentError("duplicate coupling for shells $a and $b"))
        push!(seen, pair)
    end

    A = zeros(Float64, n_anchors, n_shells)
    b = zeros(Float64, n_anchors)

    for (i, anchor_pair) in enumerate(anchors)
        config, E_anchor = anchor_pair
        foreach(check_shell, keys(config))
        residual = float(E_anchor)

        # Coefficient row + intra-shell U corrections.
        for (j, s) in enumerate(target_shells)
            occ_s = float(get(config, s, 0))
            A[i, j] = occ_s
            U_s = float(get(U, s, 0))
            residual -= occ_s * (occ_s - 1) / 2 * U_s
        end

        for ((sa, sb), U_pair) in pairs
            occ_a = float(get(config, sa, 0))
            occ_b = float(get(config, sb, 0))
            residual -= occ_a * occ_b * float(U_pair)
        end

        b[i] = residual
    end

    rank(A) == n_shells || throw(ArgumentError(
        "anchor occupations do not determine all $n_shells onsite energies"))
    return NamedTuple{Tuple(target_shells)}(Tuple(A \ b))
end
