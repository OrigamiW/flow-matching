"""Train and animate Two Moons velocity fields with PyTorch."""

from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import make_moons
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

SEED = 21
STEPS = 3500
BATCH_SIZE = 128
GENERATED_SAMPLES = 1500
EULER_STEPS = 120


def create_model():
    return nn.Sequential(
        nn.Linear(3, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 2),
    )


def get_matched_targets(x0, x1):
    """Assign targets one-to-one to minimize the sum of squared distances."""
    cost = torch.cdist(x0, x1).square().numpy()
    row_indices, col_indices = linear_sum_assignment(cost)
    assert np.array_equal(row_indices, np.arange(len(x0)))
    return x1[torch.as_tensor(col_indices, dtype=torch.long)]


def train(coupling, real_data):
    torch.manual_seed(SEED)
    model = create_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    losses = []
    start = time.perf_counter()
    model.train()
    for step in range(1, STEPS + 1):
        x0 = torch.randn(BATCH_SIZE, 2)
        idx = torch.randint(len(real_data), (BATCH_SIZE,))
        x1 = real_data[idx]

        if coupling == "ot":
            x1 = get_matched_targets(x0, x1)

        t = torch.rand(BATCH_SIZE, 1)
        xt = (1 - t) * x0 + t * x1
        target_velocity = x1 - x0
        predicted_velocity = model(torch.cat([xt, t], dim=1))
        loss = (predicted_velocity - target_velocity).square().mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if step in (1, STEPS // 2, STEPS):
            print(f"{coupling.upper():6s} step={step:4d}, loss={losses[-1]:.4f}", flush=True)

    elapsed = time.perf_counter() - start
    print(f"{coupling.upper():6s} training time: {elapsed:.1f} seconds", flush=True)
    model.eval()
    return model, np.asarray(losses), elapsed


@torch.no_grad()
def generate_trajectory(model, start_noise, n_steps=EULER_STEPS):
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    x = start_noise.clone()
    trajectory = [x.numpy().copy()]
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((len(x), 1), k * dt)
        velocity = model(torch.cat([x, t], dim=1))
        x = x + dt * velocity
        if (k + 1) % max(1, n_steps // 12) == 0 or k + 1 == n_steps:
            trajectory.append(x.numpy().copy())
    return np.stack(trajectory)


def plot_results(out_dir, start_noise, random_traj, ot_traj, data, random_losses, ot_losses):
    limx, limy = (-3.4, 3.4), (-2.6, 2.6)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), constrained_layout=True)
    items = [
        (start_noise.numpy(), "Start: Gaussian", "#4289C7"),
        (random_traj[-1], "Random FM", "#328CBA"),
        (ot_traj[-1], "Mini-batch OT-FM", "#258D76"),
        (data[:GENERATED_SAMPLES], "Target: Two Moons", "#D98A3D"),
    ]
    for ax, (dots, title, color) in zip(axes, items):
        ax.scatter(dots[:, 0], dots[:, 1], s=4, alpha=.5, c=color, linewidths=0)
        ax.set(xlim=limx, ylim=limy, title=title)
        ax.set_aspect("equal")
        ax.grid(alpha=.12)
    fig.savefig(out_dir / "comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    scatters = []
    for ax, color in zip(axes, ["#328CBA", "#258D76"]):
        sc = ax.scatter([], [], s=5, c=color, alpha=.55, linewidths=0)
        ax.set(xlim=limx, ylim=limy, xlabel="x", ylabel="y")
        ax.set_aspect("equal")
        ax.grid(alpha=.12)
        scatters.append(sc)

    def update(frame):
        scatters[0].set_offsets(random_traj[frame])
        scatters[1].set_offsets(ot_traj[frame])
        for ax, name in zip(axes, ["Random FM", "OT-FM"]):
            ax.set_title(f"{name}    |    t={frame / (len(random_traj) - 1):.2f}")
        return scatters

    anim = FuncAnimation(fig, update, frames=len(random_traj), interval=250, blit=False)
    anim.save(out_dir / "comparison.gif", writer=PillowWriter(fps=4), dpi=90)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    window = 40
    for losses, label, color in [(random_losses, "Random FM", "#328CBA"), (ot_losses, "OT-FM", "#258D76")]:
        rolling = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window, len(losses) + 1), rolling, label=label, linewidth=1.2, color=color)
    ax.set(xlabel="Training step", ylabel="Velocity MSE (40-step average)", title="Training loss")
    ax.grid(alpha=.15)
    ax.legend()
    fig.savefig(out_dir / "loss.png", dpi=145)
    plt.close(fig)

    print(f"Saved outputs to {out_dir}")


def main():
    out_dir = Path("runs/two_moons")
    out_dir.mkdir(exist_ok=True, parents=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    data, _ = make_moons(n_samples=12000, noise=0.065, random_state=SEED)
    data = (data - data.mean(axis=0)).astype(np.float32)
    data[:, 1] *= 1.25
    real_data = torch.from_numpy(data)

    random_model, random_losses, _ = train("random", real_data)
    ot_model, ot_losses, _ = train("ot", real_data)

    torch.manual_seed(SEED + 100)
    start_noise = torch.randn(GENERATED_SAMPLES, 2)
    random_traj = generate_trajectory(random_model, start_noise)
    ot_traj = generate_trajectory(ot_model, start_noise)

    torch.manual_seed(SEED + 101)
    x0_example = torch.randn(BATCH_SIZE, 2)
    x1_example = real_data[torch.randint(len(real_data), (BATCH_SIZE,))]
    matched = get_matched_targets(x0_example, x1_example)
    cost_random = (x1_example - x0_example).square().sum(1).mean().item()
    cost_ot = (matched - x0_example).square().sum(1).mean().item()
    print(f"Example batch mean squared pair cost: Random={cost_random:.4f}, OT={cost_ot:.4f}", flush=True)

    torch.save({"random": random_model.state_dict(), "ot": ot_model.state_dict(),
                "seed": SEED, "steps": STEPS, "batch_size": BATCH_SIZE},
               out_dir / "models.pt")
    np.savez_compressed(out_dir / "trajectories.npz",
                        random=random_traj, ot=ot_traj, reference=data[:GENERATED_SAMPLES],
                        loss_random=random_losses, loss_ot=ot_losses)
    plot_results(out_dir, start_noise, random_traj, ot_traj, data, random_losses, ot_losses)


if __name__ == "__main__":
    main()
