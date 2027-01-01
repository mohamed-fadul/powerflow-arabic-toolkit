"""مثال: ماذا يحدث عندما يبلغ قضيب PV حد القدرة غير الفعالة؟

نفس نظام الثلاثة قضبان في example_3bus.py، لكن قضيب التوليد (PV)
لا يستطيع امتصاص أكثر من 0.30 pu من القدرة غير الفعالة
(q_min = -0.30)، بينما يحتاج امتصاص نحو 0.57 pu لتثبيت جهده
عند 1.02 pu. لذلك يتحول إلى قضيب PQ عند الحد، ويرتفع جهده
فوق القيمة المطلوبة لأنه لم يعد قادرًا على تثبيتها.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from powerflow import solve_load_flow

lines = [
    (0, 1, 0.02 + 0.06j),
    (0, 2, 0.03 + 0.09j),
    (1, 2, 0.025 + 0.075j),
]

without_limits = solve_load_flow(
    [
        {"type": "slack", "v": 1.05, "angle": 0.0},
        {"type": "pv", "v": 1.02, "p": 0.60},
        {"type": "pq", "p": -0.80, "q": -0.30},
    ],
    lines,
)
with_limits = solve_load_flow(
    [
        {"type": "slack", "v": 1.05, "angle": 0.0},
        {"type": "pv", "v": 1.02, "p": 0.60, "q_min": -0.30, "q_max": 0.30},
        {"type": "pq", "p": -0.80, "q": -0.30},
    ],
    lines,
)

print("بدون حدود: جهد قضيب التوليد "
      f"{without_limits['magnitudes'][1]:.4f} pu، "
      f"وQ عنده {without_limits['q'][1]:.4f} pu")
print("مع الحدود: جهد قضيب التوليد "
      f"{with_limits['magnitudes'][1]:.4f} pu، "
      f"وQ عنده {with_limits['q'][1]:.4f} pu")
print(f"أنواع القضبان النهائية: {with_limits['bus_types']}")
print(f"القضبان التي تحوّلت بسبب الحد: {with_limits['q_limited_buses']}")
