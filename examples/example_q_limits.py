"""مثال محلول: حدود القدرة غير الفعالة Q limits لقضبان PV.

نفس نظام example_3bus.py: القضيب 1 مولد PV يولّد 0.8 pu ويحافظ
على جهده عند 1.02 pu، ويحتاج لذلك قدرة غير فعالة Q ≈ 0.17 pu.
لكن المولد الحقيقي له حد أقصى؛ فإذا كان q_max = 0.0 مثلًا عجز عن
تثبيت الجهد، فتحول إلى قضيب PQ بقدرة غير فعالة ثابتة عند الحد،
وانخفض جهده عن 1.02 pu. قارن الحالتين في الناتج.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from powerflow import solve_power_flow

lines = [
    (0, 1, 0.02 + 0.06j),
    (0, 2, 0.03 + 0.09j),
    (1, 2, 0.025 + 0.075j),
]


def show(title, buses):
    result = solve_power_flow(buses, lines)
    print(title)
    for i in range(3):
        print(
            f"  القضيب {i} ({result['bus_types'][i]}): "
            f"|V| = {result['v_mag'][i]:.4f} pu، "
            f"الزاوية = {result['angle_deg'][i]:+.3f} درجة، "
            f"P = {result['p'][i]:+.4f} pu، Q = {result['q'][i]:+.4f} pu"
        )
    if result["q_limited_buses"]:
        print(f"  قضبان بلغت حد Q وتحولت إلى PQ: {result['q_limited_buses']}")
    print()
    return result


base = [
    {"type": "slack", "v": 1.02, "angle_deg": 0.0},
    {"type": "pv", "p": 0.8, "v": 1.02},
    {"type": "pq", "p": -0.9, "q": -0.45},
]
show("من غير حدود Q — المولد يثبّت جهده عند 1.02 pu:", base)

limited = [dict(bus) for bus in base]
limited[1]["q_max"] = 0.0
show("مع q_max = 0.0 — المولد عاجز عن تثبيت الجهد فينخفض:", limited)

print("الخلاصة: حد Q يحوّل قضيب PV إلى PQ عند الحد المتجاوَز،")
print("فيصبح الجهد نتيجة للحل بدل أن يكون قيمة معلومة.")
