"""مثال محلول خطوة بخطوة: نظام 3 قضبان مع شرح عربي لكل تكرار.

نفس نظام example_3bus.py، لكن مع trace=True فنرى كيف يبدأ الحل
من التخمين الابتدائي (Flat Start)، وكيف تُحسب أخطاء القدرة ΔP وΔQ
في كل تكرار، وكيف تصحّح معادلة الجاكوبيان الزوايا والجهود حتى
يصبح أكبر خطأ أصغر من حد التقارب.

القضيب 0: Slack بجهد 1.02 pu.
القضيب 1: PV يولّد 0.8 pu ويحافظ على جهده عند 1.02 pu.
القضيب 2: PQ عليه حمل 0.9 + j0.45 pu (لذلك القيم المحقونة سالبة).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from powerflow import format_steps_arabic, solve_power_flow

buses = [
    {"type": "slack", "v": 1.02, "angle_deg": 0.0},
    {"type": "pv", "p": 0.8, "v": 1.02},
    {"type": "pq", "p": -0.9, "q": -0.45},
]
lines = [
    (0, 1, 0.02 + 0.06j),
    (0, 2, 0.03 + 0.09j),
    (1, 2, 0.025 + 0.075j),
]

result = solve_power_flow(buses, lines, trace=True)

print(format_steps_arabic(buses, result["steps"]))
print()
print(f"تقارب الحل في {result['iterations']} تكرارات")
print("لاحظ كيف يتناقص أكبر خطأ بسرعة: هذه هي سرعة تقارب نيوتن-رافسون")
print("التربيعية قرب الحل، ولذلك تكفي تكرارات قليلة عادة.")
