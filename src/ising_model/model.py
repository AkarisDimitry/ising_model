"""Metropolis spin dynamics with graph-colored vectorized updates."""

from dataclasses import dataclass

import numpy as np


def _colors(shape, periodic):
    # An odd periodic cycle needs three colors; summing axis colors modulo
    # three colors the Cartesian product while keeping adjacent sites distinct.
    three = periodic and any(size % 2 for size in shape)
    modulus = 3 if three else 2
    colors = np.zeros(shape, dtype=np.int8)
    for axis, size in enumerate(shape):
        line = np.arange(size, dtype=np.int64) % 2
        if three and size % 2:
            line[-1] = 2
        broadcast = [1] * len(shape)
        broadcast[axis] = size
        colors += line.reshape(broadcast).astype(np.int8)
    return [(colors % modulus) == index for index in range(modulus)]


@dataclass
class IsingResult:
    """Sampled sweeps, energy and magnetization per spin."""

    sweeps: np.ndarray
    energy: np.ndarray
    magnetization: np.ndarray
    acceptance: np.ndarray
    configurations: np.ndarray | None = None


class IsingModel:
    """Nearest-neighbor 2D/3D Ising Hamiltonian with Metropolis updates.

    Temperature is expressed in units with k_B = 1. Energy counts each bond once.
    NumPy runs on CPU; the optional PyTorch backend supports CPU, CUDA and MPS.
    """

    def __init__(
        self,
        shape,
        *,
        temperature=2.0,
        coupling=1.0,
        field=0.0,
        boundary="periodic",
        initial="random",
        seed=None,
        backend="numpy",
        device=None,
    ):
        if isinstance(shape, (int, np.integer)):
            shape = (shape, shape)
        self.shape = tuple(shape)
        if len(self.shape) not in (2, 3) or any(
            not isinstance(size, (int, np.integer)) or size < 2 for size in self.shape
        ):
            raise ValueError("shape must contain two or three integer lengths >= 2")
        if boundary not in {"periodic", "open"}:
            raise ValueError("boundary must be periodic or open")
        if not np.isfinite([temperature, coupling, field]).all() or temperature < 0:
            raise ValueError("Temperature must be nonnegative and parameters finite")
        if backend not in {"numpy", "torch"}:
            raise ValueError("backend must be numpy or torch")
        self.temperature = float(temperature)
        self.coupling = float(coupling)
        self.field = float(field)
        self.boundary = boundary
        self.backend = backend
        self.count = int(np.prod(self.shape))
        self.sweep_count = 0
        self.rng = np.random.default_rng(seed)
        if isinstance(initial, str):
            if initial == "random":
                spins = self.rng.choice([-1, 1], size=self.shape).astype(np.int8)
            elif initial in {"up", "down"}:
                spins = np.full(self.shape, 1 if initial == "up" else -1, dtype=np.int8)
            else:
                raise ValueError("initial must be random, up, down or an array")
        else:
            spins = np.asarray(initial)
            if spins.shape != self.shape or not np.isin(spins, [-1, 1]).all():
                raise ValueError("Initial spins must match shape and contain only ±1")
            spins = spins.astype(np.int8, copy=True)
        masks = _colors(self.shape, boundary == "periodic")
        self._torch = None
        if backend == "torch":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("Install akaris-ising-model[torch]") from exc
            self._torch = torch
            if device is None:
                device = (
                    "cuda"
                    if torch.cuda.is_available()
                    else "mps"
                    if torch.backends.mps.is_available()
                    else "cpu"
                )
            self.device = torch.device(device)
            # Float32 is broadly supported on all PyTorch accelerator devices.
            self.spins = torch.as_tensor(
                spins, dtype=torch.float32, device=self.device
            ).clone()
            self.masks = [torch.as_tensor(mask, device=self.device) for mask in masks]
            generator_device = "cpu" if self.device.type == "mps" else self.device
            self._generator = torch.Generator(device=generator_device)
            self._generator.manual_seed(
                int(seed) if seed is not None else int(self.rng.integers(0, 2**63 - 1))
            )
        else:
            self.device = "cpu"
            self.spins = spins
            self.masks = masks

    def _roll(self, shift, axis):
        if self._torch is None:
            return np.roll(self.spins, shift, axis=axis)
        return self._torch.roll(self.spins, shift, dims=axis)

    def _neighbors(self):
        neighbors = self.spins * 0
        for axis in range(len(self.shape)):
            for direction in (-1, 1):
                rolled = self._roll(direction, axis)
                if self.boundary == "open":
                    edge = [slice(None)] * len(self.shape)
                    edge[axis] = 0 if direction == 1 else -1
                    rolled[tuple(edge)] = 0
                neighbors += rolled
        return neighbors

    def _uniform(self):
        if self._torch is None:
            return self.rng.random(self.shape)
        device = "cpu" if self.device.type == "mps" else self.device
        return self._torch.rand(
            self.shape, generator=self._generator, device=device
        ).to(self.device)

    def configuration(self):
        """Return an independent NumPy copy of the spin lattice."""
        if self._torch is None:
            return self.spins.copy()
        return self.spins.detach().cpu().numpy().astype(np.int8)

    def energy(self):
        """Total energy with each nearest-neighbor bond counted once."""
        bonds = (self.spins * self._neighbors()).sum()
        return float(
            (-0.5 * self.coupling * bonds - self.field * self.spins.sum()).item()
        )

    def magnetization(self):
        """Total signed magnetization."""
        return float(self.spins.sum().item())

    def sweep(self):
        """Attempt one Metropolis update per spin, returning accepted fraction."""
        accepted_count = 0
        for mask in self.masks:
            delta_energy = (
                2 * self.spins * (self.coupling * self._neighbors() + self.field)
            )
            if self.temperature == 0:
                flips = (delta_energy <= 0) & mask
            elif self._torch is None:
                flips = (
                    self._uniform()
                    < np.exp(-np.maximum(delta_energy, 0) / self.temperature)
                ) & mask
            else:
                flips = (
                    self._uniform()
                    < self._torch.exp(-delta_energy.clamp_min(0) / self.temperature)
                ) & mask
            self.spins[flips] *= -1
            accepted_count += flips.sum()
        self.sweep_count += 1
        return float(accepted_count.item()) / self.count

    def run(self, sweeps, *, sample_every=1, store_configurations=False):
        """Advance the chain and record initial, interval and final observables."""
        if (
            not isinstance(sweeps, (int, np.integer))
            or sweeps < 0
            or not isinstance(sample_every, (int, np.integer))
            or sample_every < 1
        ):
            raise ValueError("Invalid sweep and sampling count")
        samples = []
        configurations = []

        def sample(acceptance):
            samples.append(
                (
                    self.sweep_count,
                    self.energy() / self.count,
                    self.magnetization() / self.count,
                    acceptance,
                )
            )
            if store_configurations:
                configurations.append(self.configuration())

        sample(0.0)
        for index in range(1, sweeps + 1):
            acceptance = self.sweep()
            if index % sample_every == 0 or index == sweeps:
                sample(acceptance)
        indices, energy, magnetization, acceptance = map(np.asarray, zip(*samples))
        return IsingResult(
            indices.astype(int),
            energy,
            magnetization,
            acceptance,
            np.asarray(configurations) if store_configurations else None,
        )
