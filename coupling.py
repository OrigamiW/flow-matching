"""Mini-batch couplings for the MNIST experiment."""

import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

EPSILON = 0.05


def hungarian_assignment(cost):
    """Minimize total cost. Each row gets one distinct column."""

    cost = np.asarray(cost, dtype=np.float64)
    n = len(cost)

    u = np.zeros(n + 1)
    v = np.zeros(n + 1)

    # Column zero anchors the augmenting path for the current row.
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)

    for row in range(1, n + 1):
        p[0] = row
        j0 = 0

        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)

        while True:
            used[j0] = True
            i0 = p[j0]

            candidates = np.flatnonzero(~used)

            reduced = (
                cost[i0 - 1, candidates - 1]
                - u[i0]
                - v[candidates]
            )

            js = candidates[reduced < minv[candidates]]

            minv[js] = (
                cost[i0 - 1, js - 1] - u[i0] - v[js]
            )
            way[js] = j0

            j1 = candidates[np.argmin(minv[candidates])]
            delta = minv[j1]

            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta

            j0 = j1

            if p[j0] == 0:
                break

        while j0 != 0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    columns = np.empty(n, dtype=int)
    columns[p[1:] - 1] = np.arange(n)

    return columns


def sinkhorn_plan(
    cost,
    epsilon=EPSILON,
    max_iter=5000,
    tol=1e-8,
):
    """Solve for a transport plan with uniform marginals in log space."""

    n = len(cost)
    log_mass = -np.log(n)

    log_K = -cost / epsilon
    log_u = np.zeros(n)
    log_v = np.zeros(n)

    for iteration in range(1, max_iter + 1):
        log_u = log_mass - logsumexp(
            log_K + log_v[None, :],
            axis=1,
        )

        log_v = log_mass - logsumexp(
            log_K + log_u[:, None],
            axis=0,
        )

        if iteration % 10 == 0 or iteration == max_iter:
            plan = np.exp(
                log_K + log_u[:, None] + log_v[None, :]
            )

            error = n * max(
                np.abs(plan.sum(axis=1) - 1 / n).max(),
                np.abs(plan.sum(axis=0) - 1 / n).max(),
            )

            if error <= tol:
                return plan

    raise RuntimeError(
        f"Sinkhorn failed to converge: {error:.3e}"
    )


def pair_images(noise, images, method, rng):
    """Select one target image per noise vector. Sinkhorn permits repeats."""

    n = len(noise)

    if method == "Random":
        columns = rng.permutation(n)

    else:
        a = noise.reshape(n, -1)
        b = images.reshape(n, -1)

        # Average squared distance per pixel.
        cost = cdist(
            a, b, metric="sqeuclidean"
        ) / a.shape[1]

        if method == "Hungarian":
            columns = hungarian_assignment(cost)

        elif method == "Sinkhorn":
            plan = sinkhorn_plan(cost)

            # Normalize each row to obtain P(target j | source i).
            probabilities = plan / plan.sum(
                axis=1, keepdims=True
            )

            columns = np.array([
                rng.choice(n, p=row)
                for row in probabilities
            ])

        else:
            raise ValueError(f"Unknown method: {method}")

    return images[columns]
