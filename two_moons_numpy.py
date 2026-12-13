"""Train Two Moons velocity fields with NumPy and explicit backpropagation."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.datasets import make_moons
from threadpoolctl import threadpool_limits


SEED = 21
STEPS = 3500
BATCH_SIZE = 128
N_SAMPLES = 1500
EULER_STEPS = 120


def initialize(rng):
    """Initialize weights and biases uniformly using the input dimension."""
    params = []
    for n_in, n_out in [(3, 128), (128, 128), (128, 128), (128, 2)]:
        limit = n_in ** -0.5
        for shape in [(n_in, n_out), (n_out,)]:
            params.append(rng.uniform(-limit, limit, size=shape).astype(np.float32))
    return params


def forward(params, x):
    cache = []
    for i in range(0, len(params), 2):
        z = x @ params[i] + params[i + 1]
        cache.append((x, z))
        x = z * expit(z) if i < len(params) - 2 else z
    return x, cache


def backward(params, cache, diff):
    grad = [None] * len(params)
    dz = 2 * diff / diff.size
    for j in reversed(range(len(cache))):
        x, z = cache[j]
        if j < len(cache) - 1:
            s = expit(z)
            # Apply the SiLU derivative only to hidden activations.
            dz *= s * (1 + z * (1 - s))
        grad[2*j] = x.T @ dz
        grad[2*j + 1] = dz.sum(axis=0)
        if j:
            dz = dz @ params[2*j].T
    return grad


def train(data, pairing):
    rng = np.random.default_rng(SEED)
    params = initialize(rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    losses, costs = [], []
    for step in range(1, STEPS + 1):
        noise = rng.standard_normal((BATCH_SIZE, 2), dtype=np.float32)
        targets = data[rng.integers(len(data), size=BATCH_SIZE)]
        if pairing == "OT":
            _, columns = linear_sum_assignment(cdist(noise, targets, "sqeuclidean"))
            targets = targets[columns]

        t = rng.random((BATCH_SIZE, 1), dtype=np.float32)
        xt = (1 - t) * noise + t * targets
        velocity = targets - noise
        pred, cache = forward(params, np.column_stack((xt, t)))
        diff = pred - velocity
        losses.append(np.mean(diff**2))
        costs.append(np.mean(np.sum(velocity**2, axis=1)))

        for p, g, first, second in zip(params, backward(params, cache, diff), m, v):
            first *= 0.9
            first += 0.1 * g
            second *= 0.999
            second += 0.001 * g**2
            p -= 0.002 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)

    return params, np.mean(costs, dtype=np.float64), np.mean(losses[-500:], dtype=np.float64)


def sample(params, start):
    x = start.copy()
    for step in range(EULER_STEPS):
        t = np.full((len(x), 1), step / EULER_STEPS, dtype=np.float32)
        velocity, _ = forward(params, np.column_stack((x, t)))
        x += velocity / EULER_STEPS
    return x


def main():
    out = Path("runs/two_moons_numpy")
    out.mkdir(parents=True, exist_ok=True)
    data, _ = make_moons(n_samples=12000, noise=0.065, random_state=SEED)
    data = (data - data.mean(axis=0)).astype(np.float32)
    data[:, 1] *= 1.25
    start = np.random.default_rng(SEED + 100).standard_normal((N_SAMPLES, 2), dtype=np.float32)
    points = [start]

    with (out / "two_moons.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pairing", "training_steps", "mean_squared_pair_distance", "last_500_train_mse"])
        for pairing in ["Random", "OT"]:
            params, cost, loss = train(data, pairing)
            points.append(sample(params, start))
            writer.writerow([pairing, STEPS, f"{cost:.8f}", f"{loss:.8f}"])
            print(f"{pairing}  squared distance {cost:.8f}  training MSE {loss:.8f}", flush=True)

    points.append(data[:N_SAMPLES])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)
    titles = ["Gaussian noise", "Random pairing", "Mini-batch OT", "Two Moons data"]
    colors = ["#50668d", "#2369ac", "#008169", "#b56123"]
    for ax, x, title, color in zip(axes, points, titles, colors):
        ax.scatter(*x.T, s=4, alpha=0.6, color=color, linewidths=0)
        ax.set(xlim=(-3.5, 3.5), ylim=(-2.6, 2.6), title=title, aspect="equal")
        ax.set_xticks([-3, 0, 3])
        ax.set_yticks([-2, 0, 2])
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.13)
    fig.savefig(out / "two_moons.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
