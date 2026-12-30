"""Run a 2D or 3D spin simulation and export numerical results."""

import argparse

import numpy as np

from .model import IsingModel


def main(default_backend="numpy", default_dimensions=2):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument(
        "--dimensions", type=int, choices=[2, 3], default=default_dimensions
    )
    parser.add_argument("--temperature", type=float, default=2.2)
    parser.add_argument("--sweeps", type=int, default=300)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument(
        "--backend", choices=["numpy", "torch"], default=default_backend
    )
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="ising_state.npz")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    model = IsingModel(
        (args.size,) * args.dimensions,
        temperature=args.temperature,
        backend=args.backend,
        device=args.device,
        seed=args.seed,
    )
    result = model.run(args.sweeps, sample_every=args.sample_every)
    np.savez_compressed(
        args.output,
        spins=model.configuration(),
        sweeps=result.sweeps,
        energy=result.energy,
        magnetization=result.magnetization,
        acceptance=result.acceptance,
    )
    print(f"Saved {len(result.sweeps)} samples to {args.output}; device={model.device}")
    if args.plot:
        import matplotlib.pyplot as plt

        config = model.configuration()
        figure, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(
            config if config.ndim == 2 else config[:, :, args.size // 2],
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
        )
        axes[0].set_title("Final spin configuration")
        axes[1].plot(result.sweeps, result.magnetization)
        axes[1].set(xlabel="Sweep", ylabel="Magnetization / spin")
        axes[2].plot(result.sweeps, result.energy)
        axes[2].set(xlabel="Sweep", ylabel="Energy / spin")
        figure.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
