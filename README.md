# Ising Model: 2D and 3D Spin Dynamics

[![Tests](https://github.com/AkarisDimitry/ising_model/actions/workflows/tests.yml/badge.svg)](https://github.com/AkarisDimitry/ising_model/actions/workflows/tests.yml)
[![Documentation](https://github.com/AkarisDimitry/ising_model/actions/workflows/pages.yml/badge.svg)](https://akarisdimitry.github.io/ising_model/)

A vectorized implementation of the classical Ising model for studying magnetic
ordering and phase transitions. Run on NumPy, or select the optional PyTorch
backend for CPU, CUDA and Apple Metal (MPS) devices.

![Animated Ising phase transition dashboard](examples/results/ising_phase_transition.gif)

Explore three 96 × 96 spin lattices at different temperatures and a slice of a
24³ lattice. The dashboard also tracks magnetization, energy, and the finite-size
heat-capacity peak.

## Install

```bash
git clone https://github.com/AkarisDimitry/ising_model.git
cd ising_model
pip install .
pip install ".[torch,visualization]"  # optional device backend and plots
```

## 30-second example

```python
from ising_model import IsingModel, temperature_scan

model = IsingModel((96, 96), temperature=2.27, seed=42)
result = model.run(240, sample_every=4, store_configurations=True)
print(result.magnetization[-1], result.energy[-1])

scan = temperature_scan(
    (40, 40), [1.5, 2.0, 2.27, 2.5, 3.0],
    burn_in=200, sweeps=200, initial="up", seed=42,
)
print(scan.heat_capacity)
```

Set a three-dimensional shape for a cubic lattice, or use
`backend="torch", device="cuda"` for a supported NVIDIA GPU. The default
PyTorch device is CUDA, MPS or CPU, depending on availability.

## Physics and API

The model uses nearest-neighbor interactions with an external magnetic field.
The Hamiltonian counts each bond once. A Metropolis sweep attempts every spin
once, updating independent graph-color groups together.

| Object | Purpose |
| --- | --- |
| `IsingModel` | 2D/3D state with configurable temperature, coupling, field and boundary |
| `IsingModel.run` | Observable history and optional lattice snapshots |
| `IsingResult` | Energy and magnetization per spin, acceptance and configurations |
| `temperature_scan` | Independent temperature chains and fluctuation observables |
| `TemperatureScan` | Energy, absolute magnetization, heat capacity and susceptibility |

Open and periodic boundaries are supported, including odd lattice lengths.
Temperature is expressed with (k_B=1). Specific heat is computed from the
energy variance, and susceptibility from the signed magnetization variance.
Finite-size, finite-sampling estimates depend on equilibration and autocorrelation.

## Command line and notebook

```bash
ising-model --size 96 --temperature 2.27 --sweeps 240
ising-model --dimensions 3 --size 24 --backend torch --plot
```

The original script entry points are retained. Explore the
[interactive notebook](examples/ising_quickstart.ipynb) or regenerate the gallery.

![Ising observables and final spin configurations](examples/results/phase_dashboard.png)

```bash
pip install ".[visualization]"
python examples/phase_gallery.py
```

## Development

```text
src/ising_model/     Spin state, updates, thermodynamics and CLI
examples/            Notebook, gallery and reproducible outputs
tests/               Exact-energy, sampling and backend tests
docs/source/          Sphinx documentation
.github/workflows/   Continuous integration and Pages
```

The vectorized site-color algorithm removes the original per-attempt full-lattice
magnetization reductions and hard-coded lattice sizes. Physical accelerator
performance depends on hardware.

[Documentation website](https://akarisdimitry.github.io/ising_model/)

```bash
pip install ".[docs,visualization]"
python -m unittest discover -s tests -v
sphinx-build -W -b html docs/source docs/_build/html
```
