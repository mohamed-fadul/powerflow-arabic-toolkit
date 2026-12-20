"""أدوات بسيطة لحساب تدفق القدرة (Load Flow) بطريقة نيوتن-رافسون."""
import cmath
import math


def build_ybus(n_buses, lines):
    """بناء مصفوفة Ybus من قائمة خطوط: (from_bus, to_bus, impedance)."""
    ybus = [[0j] * n_buses for _ in range(n_buses)]
    for f, t, z in lines:
        y = 1 / z
        ybus[f][f] += y
        ybus[t][t] += y
        ybus[f][t] -= y
        ybus[t][f] -= y
    return ybus


def newton_raphson_2bus(v1=1.0, p2=-0.5, q2=-0.2, z=0.02 + 0.06j, tol=1e-8, max_iter=50):
    """مثال تعليمي: نظام من قضيبين، الأول Slack والثاني PQ.

    القيم الافتراضية: حمل 0.5 + j0.2 pu على القضيب الثاني.
    يعيد (|V2|, زاوية V2 بالدرجات, عدد التكرارات).
    """
    y = 1 / z
    g, b = y.real, y.imag
    v, delta = 1.0, 0.0
    for i in range(1, max_iter + 1):
        # القدرة المحقونة عند القضيب الثاني
        p = v * (g * v - v1 * (g * math.cos(delta) + b * math.sin(delta)))
        q = v * (-b * v + v1 * (b * math.cos(delta) - g * math.sin(delta)))
        dp, dq = p2 - p, q2 - q
        if abs(dp) < tol and abs(dq) < tol:
            return v, math.degrees(delta), i - 1
        # عناصر الجاكوبيان
        h = v * v1 * (g * math.sin(delta) - b * math.cos(delta))
        n = 2 * g * v - v1 * (g * math.cos(delta) + b * math.sin(delta))
        m = -v * v1 * (g * math.cos(delta) + b * math.sin(delta))
        l = -2 * b * v + v1 * (b * math.cos(delta) - g * math.sin(delta))
        det = h * l - n * m
        d_delta = (l * dp - n * dq) / det
        d_v = (-m * dp + h * dq) / det
        delta += d_delta
        v += d_v
    raise RuntimeError("لم يتقارب الحل")


if __name__ == "__main__":
    v, ang, iters = newton_raphson_2bus()
    print(f"|V2| = {v:.4f} pu")
    print(f"زاوية V2 = {ang:.2f} درجة")
    print(f"تقارب الحل في {iters} تكرارات")


def line_flow(v_from, v_to, z):
    """حساب القدرة المرسلة في خط وفقد الخط.

    المدخلات جهود مركبة بالـper-unit وممانعة الخط.
    يعيد (S_from, S_to, losses) بالـper-unit.
    """
    y = 1 / z
    i_from = y * (v_from - v_to)
    i_to = y * (v_to - v_from)
    s_from = v_from * i_from.conjugate()
    s_to = v_to * i_to.conjugate()
    return s_from, s_to, s_from + s_to
