"""Temperature scans and fluctuation observables."""

from dataclasses import dataclass

import numpy as np

from .model import IsingModel


@dataclass
class TemperatureScan:
    """Independent-chain estimates as functions of temperature."""

    temperatures: np.ndarray
    absolute_magnetization: np.ndarray
    energy: np.ndarray
    heat_capacity: np.ndarray
    susceptibility: np.ndarray


def temperature_scan(
    shape,
    temperatures,
    *,
    burn_in=100,
    sweeps=200,
    sample_every=2,
    seed=None,
    initial="random",
    **model_options,
):
    """Estimate finite-system equilibrium observables at positive temperatures.

    Heat capacity and susceptibility use the variance of energy and signed
    magnetization per spin, multiplied by the number of spins.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    if (
        temperatures.ndim != 1
        or not len(temperatures)
        or not np.isfinite(temperatures).all()
        or np.any(temperatures <= 0)
    ):
        raise ValueError("Temperatures must be a nonempty positive finite vector")
    if (
        not isinstance(burn_in, (int, np.integer))
        or burn_in < 0
        or not isinstance(sweeps, (int, np.integer))
        or sweeps < 1
    ):
        raise ValueError("Invalid burn-in or sampling duration")
    generator = np.random.default_rng(seed)
    observations = []
    for temperature in temperatures:
        model = IsingModel(
            shape,
            temperature=temperature,
            seed=int(generator.integers(0, 2**63 - 1)),
            initial=initial,
            **model_options,
        )
        for _ in range(burn_in):
            model.sweep()
        result = model.run(sweeps, sample_every=sample_every)
        energy = result.energy[1:]
        magnetization = result.magnetization[1:]
        observations.append(
            (
                np.abs(magnetization).mean(),
                energy.mean(),
                model.count * energy.var() / temperature**2,
                model.count * magnetization.var() / temperature,
            )
        )
    magnetization, energy, capacity, susceptibility = map(
        np.asarray, zip(*observations)
    )
    return TemperatureScan(
        temperatures, magnetization, energy, capacity, susceptibility
    )
