"""Render finite-size Ising phase dynamics and fluctuation observables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

from ising_model import IsingModel, temperature_scan

DARK = "#202b3e"
PANEL = "#29384f"
TEXT = "#edf1ff"
MINT = "#a8e6ce"
PINK = "#f7b5d4"
PEACH = "#ffc8ad"
BLUE = "#a9d8f5"
LILAC = "#c8b9f5"
COLORS = [MINT, PINK, PEACH]


def generate(output):
    temperatures = [1.55, 2.27, 3.5]
    models = [IsingModel((96, 96), temperature=t, seed=42) for t in temperatures]
    results = [
        model.run(240, sample_every=4, store_configurations=True) for model in models
    ]
    cube = IsingModel((24, 24, 24), temperature=4.1, seed=53).run(
        240, sample_every=4, store_configurations=True
    )
    scan = temperature_scan(
        (40, 40),
        np.linspace(1.2, 4.2, 17),
        burn_in=200,
        sweeps=200,
        sample_every=5,
        seed=70,
        initial="up",
    )
    critical = 2 / np.log(1 + np.sqrt(2))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": "#bbc9db",
            "ytick.color": "#bbc9db",
            "axes.titlecolor": TEXT,
        }
    )
    figure = plt.figure(figsize=(12.6, 7.2), facecolor=DARK)
    layout = figure.add_gridspec(
        2,
        4,
        height_ratios=[1.1, 1],
        wspace=0.37,
        hspace=0.46,
        left=0.075,
        right=0.92,
        bottom=0.14,
        top=0.81,
    )
    spatial_axes = [figure.add_subplot(layout[0, index]) for index in range(4)]
    magnet_axis = figure.add_subplot(layout[1, :2])
    energy_axis = figure.add_subplot(layout[1, 2])
    capacity_axis = figure.add_subplot(layout[1, 3])
    for axis in [*spatial_axes, magnet_axis, energy_axis, capacity_axis]:
        axis.set_facecolor(PANEL)
        for spine in axis.spines.values():
            spine.set_color("#496079")
    figure.text(
        0.075, 0.955, "STATISTICAL MECHANICS", color=MINT, fontsize=10, weight="bold"
    )
    figure.text(
        0.075,
        0.905,
        "Magnetic order at the phase transition",
        fontsize=22,
        weight="bold",
    )
    status = figure.text(0.96, 0.925, "", ha="right", color=BLUE, fontsize=10)
    maps = [
        ListedColormap([LILAC, MINT]),
        ListedColormap([BLUE, PINK]),
        ListedColormap([LILAC, PEACH]),
        ListedColormap([PINK, BLUE]),
    ]
    images = []
    for index, result in enumerate(results):
        axis = spatial_axes[index]
        images.append(
            axis.imshow(
                result.configurations[0],
                cmap=maps[index],
                vmin=-1,
                vmax=1,
                interpolation="nearest",
            )
        )
        axis.set_title(f"2D · T = {temperatures[index]:.2f}", fontsize=11, pad=9)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel("96 × 96 spins", fontsize=9)
    images.append(
        spatial_axes[3].imshow(
            cube.configurations[0, :, :, 12],
            cmap=maps[3],
            vmin=-1,
            vmax=1,
            interpolation="nearest",
        )
    )
    spatial_axes[3].set_title("3D · T = 4.10", fontsize=11, pad=9)
    spatial_axes[3].set_xlabel("24³ lattice · center slice", fontsize=9)
    spatial_axes[3].set_xticks([])
    spatial_axes[3].set_yticks([])
    mag_lines = []
    energy_lines = []
    for temp, result, color in zip(temperatures, results, COLORS):
        mag_lines.append(
            magnet_axis.plot([], [], lw=2, color=color, label=f"T = {temp:.2f}")[0]
        )
        energy_lines.append(energy_axis.plot([], [], lw=1.6, color=color)[0])
    magnet_axis.set(
        title="Magnetization evolution",
        xlim=(0, 240),
        ylim=(-1.05, 1.05),
        xlabel="Monte Carlo sweep",
        ylabel="m per spin",
    )
    energy_axis.set(
        title="Energy evolution",
        xlim=(0, 240),
        ylim=(-2.1, 0.15),
        xlabel="Sweep",
        ylabel="E / spin",
    )
    magnet_axis.legend(
        facecolor=PANEL, edgecolor="#496079", labelcolor=TEXT, loc="best", fontsize=9
    )
    capacity_axis.plot(
        scan.temperatures,
        scan.heat_capacity,
        "o-",
        color=PEACH,
        lw=1.7,
        ms=4,
        label="Heat capacity",
    )
    capacity_axis.axvline(critical, color=TEXT, ls="--", lw=1, alpha=0.6)
    capacity_axis.set(
        title="Thermal fluctuations", xlabel="Temperature", ylabel="C / spin"
    )
    order_axis = capacity_axis.twinx()
    order_axis.plot(
        scan.temperatures, scan.absolute_magnetization, "s--", ms=3, color=MINT, lw=1.3
    )
    order_axis.set_ylabel("|m|", color=MINT)
    order_axis.tick_params(axis="y", colors=MINT)
    order_axis.set_ylim(0, 1.05)
    for axis in [magnet_axis, energy_axis, capacity_axis]:
        axis.grid(alpha=0.15)
    figure.text(
        0.075,
        0.035,
        "Two colors = ±1 spins  •  Periodic lattices  •  Metropolis sweeps  •  Finite-size temperature scan; dashed line is the exact 2D critical temperature",
        color="#bbc9db",
        fontsize=9,
    )

    def update(frame):
        for image, result in zip(images[:3], results):
            image.set_data(result.configurations[frame])
        images[3].set_data(cube.configurations[frame, :, :, 12])
        for mag_line, energy_line, result in zip(mag_lines, energy_lines, results):
            mag_line.set_data(
                result.sweeps[: frame + 1], result.magnetization[: frame + 1]
            )
            energy_line.set_data(result.sweeps[: frame + 1], result.energy[: frame + 1])
        status.set_text(f"SWEEP {results[0].sweeps[frame]:03d}")
        return [*images, *mag_lines, *energy_lines, status]

    output.mkdir(parents=True, exist_ok=True)
    update(60)
    figure.savefig(output / "phase_dashboard.png", dpi=125, facecolor=DARK)
    animation = FuncAnimation(figure, update, frames=61, interval=95)
    animation.save(
        output / "ising_phase_transition.gif", writer=PillowWriter(fps=12), dpi=95
    )
    plt.close(figure)


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent / "results")
