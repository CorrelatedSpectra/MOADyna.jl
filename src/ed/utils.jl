_default_eigen_tol(T) = max(1e-10, 100 * eps(real(float(T))))

function _select_indices(λ, n, which)
    return partialsortperm(λ, 1:n; by=which === :LM ? abs : identity, rev=which !== :SR)
end

# Sorting by energy reunites multiplets interleaved by magnitude under :LM.
# Apply QR only within each cluster, preserving the requested column order.
function _orthonormalize_clusters!(V::AbstractMatrix, λ::AbstractVector, degen_tol::Real)
    length(λ) <= 1 && return V
    order = sortperm(λ)
    i = 1
    while i <= length(order)
        j = i
        while j < length(order) && abs(λ[order[j+1]] - λ[order[i]]) <= degen_tol
            j += 1
        end
        if j > i
            cols = @view order[i:j]
            V[:, cols] = Matrix(qr!(V[:, cols]).Q)
        end
        i = j + 1
    end
    return V
end
