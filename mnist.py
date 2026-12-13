"""Train and sample unconditional velocity fields on MNIST."""

import argparse
import copy
from datetime import datetime
import math
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from coupling import EPSILON, pair_images

SEED = 42
BATCH_SIZE = 128
TRAIN_STEPS = 10_000
LR = 2e-4
LOG_EVERY = 500
SAVE_EVERY = 1000
ODE_STEPS = 100
N_SAMPLES = 64
METHODS = ["Random", "Hungarian", "Sinkhorn"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TimeEmbedding(nn.Module):
    """Embed each time value with sinusoids and an MLP."""

    def __init__(self, dim=64, out_dim=128):
        super().__init__()

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(dim // 2)
            / (dim // 2 - 1)
        )

        self.register_buffer("frequencies", frequencies)

        self.mlp = nn.Sequential(
            nn.Linear(dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t):
        angles = (
            t[:, None]
            * 1000
            * self.frequencies[None, :]
        )

        embedding = torch.cat(
            [angles.sin(), angles.cos()],
            dim=1,
        )

        return self.mlp(embedding)


class ResBlock(nn.Module):
    """Residual convolutional block with additive time conditioning."""

    def __init__(self, in_ch, out_ch, time_dim=128):
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, 3, padding=1
        )

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, 3, padding=1
        )

        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, 1)
        )

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))

        time_features = self.time_proj(F.silu(emb))
        h = h + time_features[:, :, None, None]

        h = self.conv2(F.silu(self.norm2(h)))

        return h + self.skip(x)


class UNetVelocity(nn.Module):
    def __init__(self):
        super().__init__()

        self.time = TimeEmbedding()

        # 28 × 28
        self.input = nn.Conv2d(1, 32, 3, padding=1)
        self.enc1 = ResBlock(32, 32)

        # 28 → 14
        self.down1 = nn.Conv2d(
            32, 64, 3, stride=2, padding=1
        )
        self.enc2 = ResBlock(64, 64)

        # 14 → 7
        self.down2 = nn.Conv2d(
            64, 128, 3, stride=2, padding=1
        )
        self.mid1 = ResBlock(128, 128)
        self.mid2 = ResBlock(128, 128)

        # 7 → 14, skip from enc2
        self.up2 = nn.Conv2d(128, 64, 3, padding=1)
        self.dec2 = ResBlock(128, 64)

        # 14 → 28, skip from enc1
        self.up1 = nn.Conv2d(64, 32, 3, padding=1)
        self.dec1 = ResBlock(64, 32)

        self.output = nn.Sequential(
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

        # Start with a zero velocity field.
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, t):
        emb = self.time(t)

        h1 = self.enc1(self.input(x), emb)
        h2 = self.enc2(self.down1(h1), emb)

        h = self.down2(h2)
        h = self.mid1(h, emb)
        h = self.mid2(h, emb)

        h = F.interpolate(
            h, size=h2.shape[-2:], mode="nearest"
        )
        h = self.up2(h)
        h = self.dec2(torch.cat([h, h2], dim=1), emb)

        h = F.interpolate(
            h, size=h1.shape[-2:], mode="nearest"
        )
        h = self.up1(h)
        h = self.dec1(torch.cat([h, h1], dim=1), emb)

        return self.output(h)


def cpu_state(model):
    """Copy model state to the CPU for checkpointing."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }


@torch.no_grad()
def update_ema(ema, model, step):
    decay = min(0.999, (1 + step) / (10 + step))

    for target, source in zip(
        ema.parameters(), model.parameters()
    ):
        target.mul_(decay).add_(
            source, alpha=1 - decay
        )


def sync_device():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def train_one(method, train_images, initial_state, out_dir, steps):
    model = UNetVelocity().to(DEVICE)
    model.load_state_dict(initial_state)
    model.train()

    ema = copy.deepcopy(model).eval()
    ema.requires_grad_(False)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )

    # Use separate streams for data sampling and target assignment.
    data_rng = np.random.default_rng(SEED + 1)
    pair_rng = np.random.default_rng(SEED + 2)

    history = []

    sync_device()
    started = perf_counter()

    for step in range(1, steps + 1):

        ids = data_rng.choice(
            len(train_images),
            BATCH_SIZE,
            replace=False,
        )

        images = (
            train_images[ids, None].astype(np.float32)
            / 127.5 - 1.0
        )

        noise = data_rng.standard_normal(
            images.shape,
            dtype=np.float32,
        )

        times = data_rng.random(
            BATCH_SIZE,
            dtype=np.float32,
        )

        targets = pair_images(
            noise, images, method, pair_rng
        )

        x0 = torch.from_numpy(noise).to(DEVICE)
        x1 = torch.from_numpy(targets).to(DEVICE)
        t = torch.from_numpy(times).to(DEVICE)

        w = t[:, None, None, None]

        xt = (1 - w) * x0 + w * x1
        target_velocity = x1 - x0

        optimizer.zero_grad(set_to_none=True)

        predicted_velocity = model(xt, t)

        loss = F.mse_loss(
            predicted_velocity,
            target_velocity,
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"{method}, step {step}: non-finite loss"
            )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()
        update_ema(ema, model, step)

        history.append(float(loss.item()))

        if (
            step == 1
            or step % LOG_EVERY == 0
            or step == steps
        ):
            mean_loss = np.mean(history[-LOG_EVERY:])
            minutes = (perf_counter() - started) / 60

            print(
                f"{method:9s} | "
                f"{step:5d}/{steps} | "
                f"MSE {mean_loss:.5f} | "
                f"{minutes:.1f} min"
            )

        if (
            step % SAVE_EVERY == 0
            or step == steps
        ):
            torch.save(
                {
                    "method": method,
                    "step": step,
                    "model_state": cpu_state(model),
                    "ema_state": cpu_state(ema),
                    "optimizer_state": optimizer.state_dict(),
                    "loss_history": history,
                    "data_rng_state": data_rng.bit_generator.state,
                    "pair_rng_state": pair_rng.bit_generator.state,
                    "config": {
                        "seed": SEED,
                        "batch_size": BATCH_SIZE,
                        "lr": LR,
                        "epsilon": EPSILON,
                    },
                },
                out_dir / f"{method.lower()}_checkpoint.pt",
            )

    sync_device()
    seconds = perf_counter() - started

    del model, optimizer

    return ema, history, seconds


@torch.no_grad()
def generate(model, noise, steps=ODE_STEPS):
    """Integrate with Heun and save five frames for the first four samples."""
    assert steps > 0 and steps % 4 == 0

    model.eval()

    x = noise.to(DEVICE).clone()
    dt = 1.0 / steps

    snapshots = [x[:4].cpu().clone()]

    for k in range(steps):
        t = torch.full(
            (len(x),),
            k / steps,
            device=DEVICE,
        )

        t_next = torch.full(
            (len(x),),
            (k + 1) / steps,
            device=DEVICE,
        )

        v1 = model(x, t)
        prediction = x + dt * v1

        v2 = model(prediction, t_next)

        x = x + 0.5 * dt * (v1 + v2)

        if (k + 1) % (steps // 4) == 0:
            snapshots.append(x[:4].cpu().clone())

    if not torch.isfinite(x).all().item():
        raise RuntimeError("Non-finite generated samples")

    return x.cpu(), torch.stack(snapshots, dim=1)


def save_figure(out_dir, fig, name):
    path = out_dir / name

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def show_image(ax, x):
    ax.imshow(
        x.squeeze().numpy(),
        cmap="gray",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks([])
    ax.set_yticks([])


def plot_results(out_dir, losses, generation_noise, generated, trajectories):
    fig, ax = plt.subplots(figsize=(8, 4))

    for method in METHODS:
        smoothed = (
            pd.Series(losses[method])
            .rolling(100, min_periods=1)
            .mean()
        )

        ax.plot(
            np.arange(1, len(smoothed) + 1),
            smoothed,
            label=method,
        )

    ax.set_xlabel("Training step")
    ax.set_ylabel("Velocity MSE (100-step average)")
    ax.set_title("Training loss")
    ax.legend()

    fig.tight_layout()
    save_figure(out_dir, fig, "01_training_loss.png")

    fig, axes = plt.subplots(
        4, 8,
        figsize=(12, 6),
        squeeze=False,
    )

    for row, name in enumerate(["Noise"] + METHODS):
        images = (
            generation_noise
            if name == "Noise"
            else generated[name]
        )

        for col in range(8):
            show_image(axes[row, col], images[col])

        axes[row, 0].set_ylabel(
            name,
            fontsize=12,
        )

    fig.suptitle("Generated samples from the same noise")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    save_figure(out_dir, fig, "02_generated_comparison.png")

    display_times = [0, 0.25, 0.50, 0.75, 1.00]

    for number, method in enumerate(METHODS, start=3):
        fig, axes = plt.subplots(
            4, 5,
            figsize=(10, 8),
            squeeze=False,
        )

        for row in range(4):
            for col, t in enumerate(display_times):
                show_image(
                    axes[row, col],
                    trajectories[method][row, col],
                )

                if row == 0:
                    axes[row, col].set_title(
                        f"t = {t:.2f}"
                    )

            axes[row, 0].set_ylabel(f"Noise #{row}")

        fig.suptitle(
            method,
            x=0.5,
            ha="center",
            fontsize=18,
        )

        fig.tight_layout(rect=[0, 0, 1, 0.95])

        save_figure(
            out_dir, fig,
            f"{number:02d}_{method.lower()}_generation_path.png",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="MNIST .npz containing x_train")
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    steps = args.steps
    if steps < 1:
        parser.error("--steps must be positive")

    with np.load(args.data, allow_pickle=False) as data:
        train_images = data["x_train"].copy()
    if (train_images.shape[1:] != (28, 28) or len(train_images) < BATCH_SIZE
            or train_images.dtype != np.uint8):
        parser.error("Expected at least 128 uint8 images of shape (28, 28)")

    out_dir = args.output or Path("runs") / datetime.now().strftime("mnist_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training on {DEVICE} with {len(train_images)} images")
    print(f"Output directory: {out_dir}")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    initial_state = cpu_state(UNetVelocity())

    test_generator = torch.Generator().manual_seed(
        SEED + 1000
    )

    generation_noise = torch.randn(
        N_SAMPLES,
        1,
        28,
        28,
        generator=test_generator,
    )

    losses = {}
    generated = {}
    trajectories = {}
    records = []

    for method in METHODS:
        print("\nTraining:", method)

        ema, losses[method], train_seconds = train_one(
            method, train_images, initial_state, out_dir, steps
        )

        sync_device()
        started = perf_counter()

        generated[method], trajectories[method] = generate(
            ema,
            generation_noise,
        )

        sync_device()
        generation_seconds = perf_counter() - started

        records.append({
            "method": method,
            "training_steps": steps,
            f"last_{min(500, steps)}_train_mse": np.mean(
                losses[method][-500:]
            ),
            "train_minutes": train_seconds / 60,
            "generation_seconds": generation_seconds,
            "ode_steps": ODE_STEPS,
            "network_evaluations": 2 * ODE_STEPS,
        })

        del ema

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    summary = pd.DataFrame(records)

    summary.to_csv(
        out_dir / "training_summary.csv",
        index=False,
    )

    pd.DataFrame(
        losses,
        index=np.arange(1, steps + 1),
    ).rename_axis("step").to_csv(
        out_dir / "loss_history.csv"
    )

    np.savez_compressed(
        out_dir / "generated_samples.npz",
        noise=generation_noise.numpy(),
        **{
            method: generated[method].numpy()
            for method in METHODS
        },
        **{
            method + "_trajectory": trajectories[method].numpy()
            for method in METHODS
        },
    )

    print("\nTraining finished:")
    print(summary.to_string(index=False))
    plot_results(out_dir, losses, generation_noise, generated, trajectories)


if __name__ == "__main__":
    main()
