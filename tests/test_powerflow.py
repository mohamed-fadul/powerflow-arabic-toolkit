import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from powerflow import build_ybus, newton_raphson_2bus


def test_ybus_two_bus():
    ybus = build_ybus(2, [(0, 1, 0.02 + 0.06j)])
    assert abs(ybus[0][1] + ybus[0][0]) < 1e-9


def test_newton_raphson_example():
    v, ang, _ = newton_raphson_2bus()
    assert abs(v - 0.9771) < 0.001
    assert abs(ang - (-1.52)) < 0.05


def test_line_flow_losses_are_positive():
    from powerflow import line_flow
    _, _, losses = line_flow(1 + 0j, 0.98 - 0.02j, 0.02 + 0.06j)
    assert losses.real > 0


def test_solve_power_flow_matches_2bus_example():
    # الحل العام متعدد القضبان لازم يطابق مثال القضيبين المعروف
    from powerflow import solve_power_flow
    result = solve_power_flow(
        [{"type": "slack", "v": 1.0}, {"type": "pq", "p": -0.5, "q": -0.2}],
        [(0, 1, 0.02 + 0.06j)],
    )
    v, ang, _ = newton_raphson_2bus()
    assert abs(result["v_mag"][1] - v) < 1e-9
    assert abs(result["angle_deg"][1] - ang) < 1e-7


def test_solve_power_flow_3bus_slack_pv_pq():
    from powerflow import solve_power_flow
    buses = [
        {"type": "slack", "v": 1.02, "angle_deg": 0.0},
        {"type": "pv", "p": 0.8, "v": 1.02},
        {"type": "pq", "p": -0.9, "q": -0.45},
    ]
    lines = [(0, 1, 0.02 + 0.06j), (0, 2, 0.03 + 0.09j), (1, 2, 0.025 + 0.075j)]
    result = solve_power_flow(buses, lines)
    # القيم المعلومة لازم تتحقق: جهد Slack وPV، وقدرة PV الفعالة، وحمل PQ
    assert abs(result["v_mag"][0] - 1.02) < 1e-12
    assert abs(result["angle_deg"][0]) < 1e-12
    assert abs(result["v_mag"][1] - 1.02) < 1e-12
    assert abs(result["p"][1] - 0.8) < 1e-8
    assert abs(result["p"][2] - (-0.9)) < 1e-8
    assert abs(result["q"][2] - (-0.45)) < 1e-8
    assert result["max_mismatch"] < 1e-8
    # مجموع القدرات الفعالة المحقونة = فقد الخطوط، ولازم يكون موجبًا
    assert sum(result["p"]) > 0


def test_solve_power_flow_requires_one_slack():
    from powerflow import solve_power_flow
    try:
        solve_power_flow(
            [{"type": "pq", "p": -0.5, "q": -0.2}, {"type": "pq", "p": 0.5, "q": 0.0}],
            [(0, 1, 0.02 + 0.06j)],
        )
    except ValueError:
        return
    raise AssertionError("كان لازم يرفض نظامًا من غير قضيب Slack")


def test_fast_decoupled_matches_newton_raphson_3bus():
    # Fast Decoupled تحل نفس معادلات القدرة، فلازم تطابق نيوتن-رافسون
    from powerflow import solve_fast_decoupled, solve_power_flow
    buses = [
        {"type": "slack", "v": 1.02, "angle_deg": 0.0},
        {"type": "pv", "p": 0.8, "v": 1.02},
        {"type": "pq", "p": -0.9, "q": -0.45},
    ]
    lines = [(0, 1, 0.02 + 0.06j), (0, 2, 0.03 + 0.09j), (1, 2, 0.025 + 0.075j)]
    newton = solve_power_flow(buses, lines)
    decoupled = solve_fast_decoupled(buses, lines)
    for i in range(3):
        assert abs(decoupled["v_mag"][i] - newton["v_mag"][i]) < 1e-6
        assert abs(decoupled["angle_deg"][i] - newton["angle_deg"][i]) < 1e-5
    # القيم المعلومة لازم تتحقق بنفس دقة نيوتن-رافسون
    assert abs(decoupled["p"][1] - 0.8) < 1e-8
    assert abs(decoupled["p"][2] - (-0.9)) < 1e-8
    assert abs(decoupled["q"][2] - (-0.45)) < 1e-8
    assert decoupled["max_mismatch"] < 1e-8
    # تكراراتها أرخص لكن عددها أكبر عادة من نيوتن-رافسون
    assert decoupled["iterations"] > newton["iterations"]


def test_fast_decoupled_matches_2bus_example():
    from powerflow import solve_fast_decoupled
    result = solve_fast_decoupled(
        [{"type": "slack", "v": 1.0}, {"type": "pq", "p": -0.5, "q": -0.2}],
        [(0, 1, 0.02 + 0.06j)],
    )
    v, ang, _ = newton_raphson_2bus()
    assert abs(result["v_mag"][1] - v) < 1e-6
    assert abs(result["angle_deg"][1] - ang) < 1e-5


def test_fast_decoupled_requires_one_slack():
    from powerflow import solve_fast_decoupled
    try:
        solve_fast_decoupled(
            [{"type": "pq", "p": -0.5, "q": -0.2}, {"type": "pq", "p": 0.5, "q": 0.0}],
            [(0, 1, 0.02 + 0.06j)],
        )
    except ValueError:
        return
    raise AssertionError("كان لازم يرفض نظامًا من غير قضيب Slack")


def _three_bus_system():
    buses = [
        {"type": "slack", "v": 1.02, "angle_deg": 0.0},
        {"type": "pv", "p": 0.8, "v": 1.02},
        {"type": "pq", "p": -0.9, "q": -0.45},
    ]
    lines = [(0, 1, 0.02 + 0.06j), (0, 2, 0.03 + 0.09j), (1, 2, 0.025 + 0.075j)]
    return buses, lines


def test_trace_records_every_step():
    from powerflow import solve_power_flow
    buses, lines = _three_bus_system()
    result = solve_power_flow(buses, lines, trace=True)
    steps = result["steps"]
    # خطوة للتخمين الابتدائي + خطوة بعد كل تصحيح
    assert len(steps) == result["iterations"] + 1
    assert [s["iteration"] for s in steps] == list(range(len(steps)))
    # التخمين الابتدائي: زوايا صفر وجهد PQ عند 1.0
    assert steps[0]["angle_deg"] == [0.0, 0.0, 0.0]
    assert steps[0]["v_mag"][2] == 1.0
    assert not steps[0]["converged"]
    # الخطوة الأخيرة هي الحل النهائي نفسه ومتقاربة
    assert steps[-1]["converged"]
    assert steps[-1]["v_mag"] == result["v_mag"]
    assert steps[-1]["angle_deg"] == result["angle_deg"]
    assert steps[-1]["max_mismatch"] < 1e-8
    assert steps[-1]["correction_theta_deg"] == {}
    # أخطاء القدرة فقط للقضبان/المعادلات المجهولة: ΔP لـ PV وPQ، ΔQ لـ PQ
    assert set(steps[0]["mismatch_p"]) == {1, 2}
    assert set(steps[0]["mismatch_q"]) == {2}
    # التصحيحات: زوايا PV وPQ، وجهد PQ فقط
    assert set(steps[0]["correction_theta_deg"]) == {1, 2}
    assert set(steps[0]["correction_v"]) == {2}
    # أكبر خطأ يتناقص من خطوة لأخرى في هذا المثال
    errors = [s["max_mismatch"] for s in steps]
    assert all(b < a for a, b in zip(errors, errors[1:]))
    # تصحيح الخطوة الأولى يقود فعلًا إلى جهود/زوايا الخطوة الثانية
    assert abs(
        steps[0]["angle_deg"][2] + steps[0]["correction_theta_deg"][2]
        - steps[1]["angle_deg"][2]
    ) < 1e-12
    assert abs(
        steps[0]["v_mag"][2] + steps[0]["correction_v"][2]
        - steps[1]["v_mag"][2]
    ) < 1e-12


def test_trace_off_by_default():
    from powerflow import solve_power_flow
    buses, lines = _three_bus_system()
    assert "steps" not in solve_power_flow(buses, lines)


def test_format_steps_arabic_explains_each_step():
    from powerflow import format_steps_arabic, solve_power_flow
    buses, lines = _three_bus_system()
    result = solve_power_flow(buses, lines, trace=True)
    text = format_steps_arabic(buses, result["steps"])
    assert "التخمين الابتدائي" in text
    assert "الجاكوبيان" in text
    assert "تقارب الحل" in text
    # كل خطوة مذكورة برقمها
    for s in result["steps"]:
        assert f"الخطوة {s['iteration']}" in text
