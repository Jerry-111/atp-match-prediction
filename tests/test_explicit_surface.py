"""Surface conditioning must preserve arbitrary player orientation."""
import unittest

import numpy as np
import pandas as pd

from scripts.check_explicit_surface import add_surface
from scripts.train_market_residual_round8 import mirror_input


class SurfaceInputTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame(dict(strength_diff=[2., 3., -4.],
                                   surface_is_clay=[0, 1, 0], surface_is_grass=[0, 0, 1]))
        self.s = pd.Series(['Hard', 'Clay', 'Grass'])

    def test_known_contrasts_and_original_preservation(self):
        out, cols = add_surface(self.x, self.s, ['strength_diff'])
        np.testing.assert_array_equal(out[cols], [[0, 0], [3, 0], [0, -4]])
        pd.testing.assert_frame_equal(out[self.x.columns], self.x)

    def test_player_swap_commutes_with_augmentation(self):
        out, _ = add_surface(self.x, self.s, ['strength_diff'])
        swapped, _ = add_surface(mirror_input(self.x), self.s, ['strength_diff'])
        pd.testing.assert_frame_equal(swapped, mirror_input(out))

    def test_invalid_context_is_rejected(self):
        for s in (pd.Series(['Carpet', 'Clay', 'Grass']),
                  pd.Series(['Grass', 'Clay', 'Grass']), self.s.set_axis([3, 4, 5])):
            with self.subTest(surface=s.tolist()), self.assertRaises(ValueError):
                add_surface(self.x, s, ['strength_diff'])
        with self.assertRaises(ValueError):
            add_surface(self.x, self.s, ['surface_is_clay'])


if __name__ == '__main__':
    unittest.main()
