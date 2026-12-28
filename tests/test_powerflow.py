import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from powerflow import newton_raphson_2bus, solve_load_flow


class MultiBusLoadFlowTests(unittest.TestCase):
    def test_two_bus_matches_existing_solver(self):
        expected_v, expected_angle, _ = newton_raphson_2bus()
        result = solve_load_flow(
            [
                {"type": "slack", "v": 1.0},
                {"type": "pq", "p": -0.5, "q": -0.2},
            ],
            [(0, 1, 0.02 + 0.06j)],
        )
        self.assertAlmostEqual(result["magnitudes"][1], expected_v, places=7)
        self.assertAlmostEqual(result["angles_deg"][1], expected_angle, places=6)
        self.assertLess(result["mismatch"], 1e-8)

    def test_pv_voltage_and_slack_angle_are_held(self):
        result = solve_load_flow(
            [
                {"type": "slack", "v": 1.05, "angle": 0.0},
                {"type": "pv", "v": 1.02, "p": 0.60},
                {"type": "pq", "p": -0.80, "q": -0.30},
            ],
            [
                (0, 1, 0.02 + 0.06j),
                (0, 2, 0.03 + 0.09j),
                (1, 2, 0.025 + 0.075j),
            ],
        )
        self.assertAlmostEqual(result["magnitudes"][0], 1.05)
        self.assertAlmostEqual(result["magnitudes"][1], 1.02)
        self.assertAlmostEqual(result["angles_deg"][0], 0.0)
        self.assertAlmostEqual(result["p"][1], 0.60, places=7)
        self.assertAlmostEqual(result["p"][2], -0.80, places=7)
        self.assertAlmostEqual(result["q"][2], -0.30, places=7)

    def test_exactly_one_slack_is_required(self):
        with self.assertRaises(ValueError):
            solve_load_flow(
                [{"type": "pq", "p": -0.1, "q": -0.05}],
                [],
            )


if __name__ == "__main__":
    unittest.main()
