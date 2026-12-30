import unittest

import numpy as np

from ising_model import IsingModel, temperature_scan


class IsingTests(unittest.TestCase):
    def test_energy_counts_bonds_once(self):
        self.assertEqual(IsingModel((4, 6), initial="up").energy(), -48)
        self.assertEqual(
            IsingModel((4, 6), initial="up", boundary="open").energy(), -38
        )
        self.assertEqual(IsingModel((4, 4, 4), initial="up").energy(), -192)

    def test_zero_temperature_ground_state(self):
        model = IsingModel((6, 6), temperature=0, initial="up", seed=11)
        result = model.run(5, store_configurations=True)
        np.testing.assert_array_equal(result.configurations, 1)
        np.testing.assert_array_equal(result.energy, -2)
        np.testing.assert_array_equal(result.magnetization, 1)

    def test_color_masks_independent(self):
        for shape in [(4, 6), (5, 7), (4, 5, 6)]:
            model = IsingModel(shape, seed=5)
            np.testing.assert_array_equal(np.sum(model.masks, axis=0), 1)
            for mask in model.masks:
                for axis in range(len(shape)):
                    self.assertFalse(np.any(mask & np.roll(mask, 1, axis)))

    def test_reproducibility_and_sampling(self):
        a = IsingModel((8, 8), seed=42).run(
            11, sample_every=3, store_configurations=True
        )
        b = IsingModel((8, 8), seed=42).run(
            11, sample_every=3, store_configurations=True
        )
        np.testing.assert_array_equal(a.sweeps, [0, 3, 6, 9, 11])
        np.testing.assert_array_equal(a.configurations, b.configurations)
        self.assertTrue(np.isin(a.configurations, [-1, 1]).all())
        self.assertTrue((a.acceptance >= 0).all() and (a.acceptance <= 1).all())

    def test_temperature_scan(self):
        scan = temperature_scan(
            (8, 8), [1.0, 4.0], burn_in=10, sweeps=20, initial="up", seed=4
        )
        self.assertTrue(np.isfinite(scan.energy).all())
        self.assertTrue((scan.heat_capacity >= 0).all())
        self.assertGreater(
            scan.absolute_magnetization[0], scan.absolute_magnetization[1]
        )

    def test_torch_backend(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        model = IsingModel(
            (6, 6), initial="up", temperature=0, backend="torch", device="cpu", seed=8
        )
        self.assertEqual(model.energy(), -72)
        result = model.run(5, store_configurations=True)
        np.testing.assert_array_equal(result.configurations, 1)
        self.assertTrue(torch.is_tensor(model.spins))


if __name__ == "__main__":
    unittest.main()
