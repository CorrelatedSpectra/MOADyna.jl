# =====================================================================
# Canonical ordering of ladder and spin operators
# =====================================================================
#
# Within each statistics group (fermionic, bosonic, spin), operators are
# normal-ordered:
#   - Fermionic: cdag's left, c's right; sorted by (site_name, label) within
#                each side. Swaps generate -1 sign; same-mode c/cdag swaps
#                generate an additional δ (constant) term.
#   - Bosonic:   bdag's left, b's right; sorted similarly. Same-mode
#                swaps generate a +δ constant term, no sign flip.
#   - Spin:      different sites commute. Keep the original order within a site.
#
# Across statistics groups, operators commute and are sorted in canonical
# group order: fermionic < bosonic < spin.
#
# Pauli zeros (`c*c` or `c'*c'` on the same fermionic mode) vanish as a
# consequence of normal ordering.

"""
    canonicalize(chain) -> Vector{Tuple{Int, Chain}}

Return the signed, normally ordered chains representing the input product.
Contractions can yield several terms. An empty list represents zero.
"""
function canonicalize(chain::Chain)
    return _canonicalize!(Tuple{Int, Chain}[], chain, 1)
end

function _canonicalize!(out::Vector{Tuple{Int, Chain}}, chain::Chain, coef::Int)
    n = length(chain)
    if n <= 1
        push!(out, (coef, chain))
        return out
    end

    # Find the leftmost adjacent pair that's out of canonical order
    for i in 1:(n - 1)
        a = chain[i]; b = chain[i + 1]
        if _should_swap(a, b)
            # Optional constant term from (anti)commutator on same-mode complementary pair
            if _same_mode(a, b) && ((a.kind === :c && b.kind === :cdag) ||
                                    (a.kind === :b && b.kind === :bdag))
                _canonicalize!(out, _drop_two(chain, i), coef)
            end
            sign = _is_fermionic(a) && _is_fermionic(b) ? -coef : coef
            return _canonicalize!(out, _swap_two(chain, i), sign)
        end
    end

    # No inversion found — chain is in canonical order. Final check: Pauli zeros.
    for i in 1:(n - 1)
        if _is_pauli_zero(chain[i], chain[i + 1])
            return out  # drop entire term
        end
    end
    push!(out, (coef, chain))
    return out
end

# --- Helpers: chain manipulation ---

@inline _drop_two(chain::Chain, i::Int) = (chain[1:(i - 1)]..., chain[(i + 2):end]...)
@inline _swap_two(chain::Chain, i::Int) = (chain[1:(i - 1)]..., chain[i + 1], chain[i], chain[(i + 2):end]...)

# --- Statistics group classification ---

@inline _is_fermionic(e::LadderEntry) = e.kind === :c || e.kind === :cdag
@inline _is_bosonic(e::LadderEntry)   = e.kind === :b || e.kind === :bdag
@inline _is_spin(e::LadderEntry)      = e.kind === :Sx || e.kind === :Sy || e.kind === :Sz ||
                                       e.kind === :Splus || e.kind === :Sminus

@inline function _statistics_priority(e::LadderEntry)
    _is_fermionic(e) && return 0
    _is_bosonic(e)   && return 1
    return 2  # spin
end

@inline function _kind_priority(e::LadderEntry)
    k = e.kind
    (k === :cdag || k === :bdag) && return 0   # creations first within group
    (k === :c    || k === :b)    && return 1   # then annihilations
    return 2
end

# Total ordering key for canonical position
@inline function _order_key(e::LadderEntry)
    return (_statistics_priority(e), _kind_priority(e), name(e.site), e.label)
end

@inline _same_mode(a::LadderEntry, b::LadderEntry) = a.site == b.site && a.label == b.label

# --- Swap rules ---

"""
    _should_swap(a, b) -> Bool

Compare entries in canonical order, keeping same-site spins in input order.
"""
function _should_swap(a::LadderEntry, b::LadderEntry)
    if _is_spin(a) && _is_spin(b)
        return name(a.site) > name(b.site)
    end
    return _order_key(a) > _order_key(b)
end

"""
    _is_pauli_zero(a, b) -> Bool

True if `a*b` is identically zero by Pauli exclusion. Detected as adjacent
same-kind same-mode fermionic pairs.
"""
function _is_pauli_zero(a::LadderEntry, b::LadderEntry)
    _is_fermionic(a) && _is_fermionic(b) && a.kind === b.kind && _same_mode(a, b)
end
