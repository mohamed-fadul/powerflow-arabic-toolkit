import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from powerflow import (
    newton_raphson_2bus,
    solve_fast_decoupled,
    solve_load_flow,
)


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


class FastDecoupledTests(unittest.TestCase):
    buses = [
        {"type": "slack", "v": 1.05, "angle": 0.0},
        {"type": "pv", "v": 1.02, "p": 0.60},
        {"type": "pq", "v": 1.00, "p": -0.80, "q": -0.30},
    ]
    lines = [
        (0, 1, 0.02 + 0.06j),
        (0, 2, 0.03 + 0.09j),
        (1, 2, 0.025 + 0.075j),
    ]

    def test_matches_newton_raphson_on_three_bus_system(self):
        expected = solve_load_flow(
            [dict(bus) for bus in self.buses], self.lines
        )
        result = solve_fast_decoupled(
            [dict(bus) for bus in self.buses], self.lines
        )
        self.assertEqual(result["method"], "fast_decoupled")
        self.assertLess(result["mismatch"], 1e-8)
        for magnitude, expected_magnitude in zip(
            result["magnitudes"], expected["magnitudes"]
        ):
            self.assertAlmostEqual(magnitude, expected_magnitude, places=6)
        for angle, expected_angle in zip(
            result["angles_deg"], expected["angles_deg"]
        ):
            self.assertAlmostEqual(angle, expected_angle, places=5)

    def test_pv_voltage_and_slack_angle_are_held(self):
        result = solve_fast_decoupled(
            [dict(bus) for bus in self.buses], self.lines
        )
        self.assertAlmostEqual(result["magnitudes"][0], 1.05)
        self.assertAlmostEqual(result["magnitudes"][1], 1.02)
        self.assertAlmostEqual(result["angles_deg"][0], 0.0)
        self.assertAlmostEqual(result["p"][1], 0.60, places=7)
        self.assertAlmostEqual(result["p"][2], -0.80, places=7)
        self.assertAlmostEqual(result["q"][2], -0.30, places=7)

    def test_two_bus_matches_existing_solver(self):
        expected_v, expected_angle, _ = newton_raphson_2bus()
        result = solve_fast_decoupled(
            [
                {"type": "slack", "v": 1.0},
                {"type": "pq", "p": -0.5, "q": -0.2},
            ],
            [(0, 1, 0.02 + 0.06j)],
        )
        self.assertAlmostEqual(result["magnitudes"][1], expected_v, places=6)
        self.assertAlmostEqual(
            result["angles_deg"][1], expected_angle, places=5
        )

    def test_zero_reactance_line_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_fast_decoupled(
                [
                    {"type": "slack", "v": 1.0},
                    {"type": "pq", "p": -0.5, "q": -0.2},
                ],
                [(0, 1, 0.02 + 0j)],
            )


if __name__ == "__main__":
    unittest.main()
