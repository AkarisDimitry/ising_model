Development
===========

Architecture
------------

The model module owns validated lattice state, site coloring, nearest-neighbor calculations and Metropolis updates. The thermodynamics module runs independent chains and computes fluctuation observables. The CLI exports NPZ results and optionally plots the final state.

Tests cover exact ground-state energies, open and periodic boundaries, odd-periodic color partitions, seeded runs, the temperature scan, and PyTorch execution on CPU. Physical GPU speed depends on the selected device.

.. code-block:: bash

   pip install '.[docs,visualization]'
   python -m unittest discover -s tests -v
   sphinx-build -W -b html docs/source docs/_build/html
