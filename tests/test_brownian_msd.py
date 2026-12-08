"""Check the MSD calculation on trajectories with known answers."""

import unittest

import numpy as np

from thermosnooker.brownian_msd import (
    _mean_square_displacement,
    _resample_positions,
    _sample_tracer,
)


class BrownianMSDTests(unittest.TestCase):
    def test_resample_irregular_events_on_a_uniform_time_grid(self):
        event_times = [0.0, 0.7, 2.3]
        positions = [[0.0, 0.0], [1.4, -0.7], [1.4, 2.5]]
        actual = _resample_positions(event_times, positions, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(actual, [[0.5, -0.25], [1.0, -0.5], [1.4, -0.6], [1.4, -0.1]])

    def test_msd_uses_both_coordinates_and_all_time_origins(self):
        positions = np.array([[0, 0], [1, 2], [3, 2]])
        np.testing.assert_allclose(_mean_square_displacement(positions, [1, 2]), [4.5, 13.0])

    def test_seeded_tracer_samples_are_reproducible(self):
        sample_times = np.linspace(0, 2.0, 101)
        first = _sample_tracer(sample_times, seed=821)
        second = _sample_tracer(sample_times, seed=821)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(np.linalg.norm(first[-1] - first[0]), 0)


if __name__ == "__main__":
    unittest.main()
