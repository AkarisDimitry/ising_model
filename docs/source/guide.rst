User guide
==========

Installation
------------

.. code-block:: bash

   git clone https://github.com/AkarisDimitry/ising_model.git
   cd ising_model
   pip install .

Add the optional device backend and plotting libraries:

.. code-block:: bash

   pip install '.[torch,visualization]'

Quickstart
----------

.. code-block:: python

   from ising_model import IsingModel

   model = IsingModel((96, 96), temperature=2.27, seed=42)
   result = model.run(200, sample_every=4, store_configurations=True)
   print(result.magnetization[-1], result.energy[-1])

A shape with three axes creates a 3D model. The backend='torch' option selects PyTorch; device='cuda', device='mps' or device='cpu' selects an explicit device. The default backend uses NumPy.

Physics and units
-----------------

The nearest-neighbor Hamiltonian is

.. math::

   H = -J\sum_{\langle i,j\rangle}s_i s_j - h\sum_i s_i.

Each bond is counted once. A sweep attempts every spin once. Independent site colors allow simultaneous updates without adjacent spin conflicts. Even periodic and open grids use two colors; odd periodic dimensions use a three-color partition. Temperature uses units with :math:`k_B=1`. The exact square-lattice zero-field critical temperature is :math:`2J/\ln(1+\sqrt{2})`. Finite grids and finite sampling produce approximate thermodynamic estimates.

Command-line usage
------------------

.. code-block:: bash

   ising-model --size 96 --temperature 2.27 --sweeps 240
   ising-model --dimensions 3 --size 24 --backend torch --plot

The output NPZ contains the last lattice, sweeps, energy, magnetization and acceptance.
