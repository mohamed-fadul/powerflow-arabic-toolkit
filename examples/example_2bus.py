"""مثال محلول: نظام قضيبين وحساب فقد الخط."""
import cmath
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from powerflow import line_flow, newton_raphson_2bus

v_mag, angle_deg, iterations = newton_raphson_2bus()
v1 = 1.0 + 0j
v2 = cmath.rect(v_mag, math.radians(angle_deg))
s_from, s_to, losses = line_flow(v1, v2, 0.02 + 0.06j)

print(f"جهد القضيب الثاني: {v_mag:.4f} pu بزاوية {angle_deg:.2f} درجة")
print(f"عدد التكرارات: {iterations}")
print(f"القدرة المرسلة من القضيب الأول: {s_from.real:.4f} + j{s_from.imag:.4f} pu")
print(f"فقد الخط: {losses.real:.4f} + j{losses.imag:.4f} pu")
