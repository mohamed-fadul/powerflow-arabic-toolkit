"""مثال محلول: مقارنة Fast Decoupled مع نيوتن-رافسون على نفس النظام.

نظام من ثلاثة قضبان Slack وPV وPQ، بنفس بيانات مثال الثلاثة قضبان،
حتى يرى الطالب أن الطريقتين تصلان لنفس الحل، مع اختلاف عدد التكرارات.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from powerflow import solve_fast_decoupled, solve_load_flow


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

for name, solver in [
    ("نيوتن-رافسون", solve_load_flow),
    ("Fast Decoupled", solve_fast_decoupled),
]:
    result = solver([dict(bus) for bus in buses], lines)
    print(f"طريقة {name}: تقارب الحل في {result['iterations']} تكرارات")
    for i, (magnitude, angle) in enumerate(
        zip(result["magnitudes"], result["angles_deg"]), start=1
    ):
        print(f"  القضيب {i}: |V| = {magnitude:.4f} pu، الزاوية = {angle:.2f} درجة")
