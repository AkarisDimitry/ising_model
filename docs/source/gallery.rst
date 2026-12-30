Examples and gallery
====================

Magnetic domains and thermal fluctuations
-----------------------------------------

.. image:: ../../examples/results/ising_phase_transition.gif
   :alt: Animated comparison of ordered, critical and disordered spin systems
   :width: 100%

Three independent 96 × 96 lattices begin with random spins below, near and above the exact 2D critical temperature. The fourth panel displays a central slice of a 24³ lattice. The lower panels track per-spin magnetization, energy and a seeded finite-size heat-capacity scan. The pastel colors indicate the two spin directions in each lattice.

.. code-block:: bash

   pip install '.[visualization]'
   python examples/phase_gallery.py

The examples/ising_quickstart.ipynb notebook provides a second starting point for interactive experiments.
