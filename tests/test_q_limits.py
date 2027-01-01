import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from powerflow import solve_fast_decoupled, solve_power_flow

LINES = [(0, 1, 0.02 + 0.06j), (0, 2, 0.03 + 0.09j), (1, 2, 0.025 + 0.075j)]


def _buses(**pv_extra):
    pv = {"type": "pv", "p": 0.8, "v": 1.02}
    pv.update(pv_extra)
    return [
        {"type": "slack", "v": 1.02, "angle_deg": 0.0},
        pv,
        {"type": "pq", "p": -0.9, "q": -0.45},
    ]


def test_no_limits_unchanged():
    # من غير حدود: القضيب يبقى PV وجهده ثابت، وQ المحسوبة ~0.173
    result = solve_power_flow(_buses(), LINES)
    assert result["bus_types"] == ["slack", "pv", "pq"]
    assert result["q_limited_buses"] == []
    assert abs(result["v_mag"][1] - 1.02) < 1e-12
    assert abs(result["q"][1] - 0.1731) < 0.001


def test_q_max_converts_pv_to_pq():
    # حد أعلى أصغر من Q اللازمة: يتحول إلى PQ عند الحد وينخفض جهده
    result = solve_power_flow(_buses(q_max=0.0), LINES)
    assert result["bus_types"] == ["slack", "pq", "pq"]
    assert result["q_limited_buses"] == [1]
    assert abs(result["q"][1] - 0.0) < 1e-8
    assert result["v_mag"][1] < 1.02
    assert abs(result["p"][1] - 0.8) < 1e-8


def test_q_min_converts_pv_to_pq():
    # حد أدنى أكبر من Q اللازمة: يتحول إلى PQ عند الحد ويرتفع جهده
    result = solve_power_flow(_buses(q_min=0.5), LINES)
    assert result["q_limited_buses"] == [1]
    assert abs(result["q"][1] - 0.5) < 1e-8
    assert result["v_mag"][1] > 1.02


def test_limits_not_binding_keep_pv():
    result = solve_power_flow(_buses(q_min=-0.3, q_max=0.3), LINES)
    assert result["bus_types"][1] == "pv"
    assert result["q_limited_buses"] == []
    assert abs(result["v_mag"][1] - 1.02) < 1e-12


def test_fast_decoupled_q_limits_match_newton():
    newton = solve_power_flow(_buses(q_max=0.0), LINES)
    decoupled = solve_fast_decoupled(_buses(q_max=0.0), LINES)
    assert decoupled["q_limited_buses"] == [1]
    for i in range(3):
        assert abs(decoupled["v_mag"][i] - newton["v_mag"][i]) < 1e-6
        assert abs(decoupled["angle_deg"][i] - newton["angle_deg"][i]) < 1e-5


def test_invalid_limits_rejected():
    try:
        solve_power_flow(_buses(q_min=0.5, q_max=0.1), LINES)
    except ValueError:
        return
    raise AssertionError("كان لازم يرفض q_min أكبر من q_max")
