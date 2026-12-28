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


def _solve_linear_system(matrix, vector):
    """حل نظام خطي صغير بالحذف الغاوسي مع اختيار المحور الجزئي."""
    n = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise RuntimeError("مصفوفة الجاكوبيان شبه منفردة؛ راجع بيانات النظام")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        pivot_value = rows[col][col]
        for j in range(col, n + 1):
            rows[col][j] /= pivot_value
        for r in range(n):
            if r == col:
                continue
            factor = rows[r][col]
            if factor:
                for j in range(col, n + 1):
                    rows[r][j] -= factor * rows[col][j]
    return [rows[i][n] for i in range(n)]


def solve_load_flow(buses, lines, tol=1e-8, max_iter=50):
    """حل تدفق قدرة متعدد القضبان بطريقة نيوتن-رافسون.

    كل قضيب قاموس فيه:
    - ``type``: واحد من ``"slack"`` أو ``"pv"`` أو ``"pq"``
    - ``v``: مقدار الجهد بالـper-unit (مطلوب لـSlack وPV، وتخمين أولي لـPQ)
    - ``angle``: زاوية الجهد بالدرجات (اختيارية، الافتراضي صفر)
    - ``p`` و``q``: القدرة الفعالة وغير الفعالة المحقونة بالـper-unit.
      الحمل يكون سالبًا، والتوليد موجبًا.

    الخطوط قائمة من ``(from_bus, to_bus, impedance)`` بترقيم يبدأ من صفر.
    يعيد قاموسًا فيه الجهود المركبة ومقاديرها وزواياها بالدرجات،
    والقدرات المحقونة المحسوبة، وعدد التكرارات، وأكبر عدم تطابق.
    """
    if not buses:
        raise ValueError("يجب إدخال قضيب واحد على الأقل")

    types = [str(bus.get("type", "pq")).lower() for bus in buses]
    if any(kind not in {"slack", "pv", "pq"} for kind in types):
        raise ValueError("نوع القضيب يجب أن يكون slack أو pv أو pq")
    if types.count("slack") != 1:
        raise ValueError("يجب وجود قضيب Slack واحد بالضبط")

    n = len(buses)
    ybus = build_ybus(n, lines)
    voltage = [float(bus.get("v", 1.0)) for bus in buses]
    angle = [math.radians(float(bus.get("angle", 0.0))) for bus in buses]
    p_specified = [float(bus.get("p", 0.0)) for bus in buses]
    q_specified = [float(bus.get("q", 0.0)) for bus in buses]

    angle_buses = [i for i, kind in enumerate(types) if kind != "slack"]
    voltage_buses = [i for i, kind in enumerate(types) if kind == "pq"]

    def injections():
        p_calc = [0.0] * n
        q_calc = [0.0] * n
        for i in range(n):
            for k in range(n):
                g = ybus[i][k].real
                b = ybus[i][k].imag
                diff = angle[i] - angle[k]
                p_calc[i] += voltage[i] * voltage[k] * (
                    g * math.cos(diff) + b * math.sin(diff)
                )
                q_calc[i] += voltage[i] * voltage[k] * (
                    g * math.sin(diff) - b * math.cos(diff)
                )
        return p_calc, q_calc

    mismatch = float("inf")
    for iteration in range(max_iter + 1):
        p_calc, q_calc = injections()
        errors = [p_specified[i] - p_calc[i] for i in angle_buses]
        errors += [q_specified[i] - q_calc[i] for i in voltage_buses]
        mismatch = max((abs(error) for error in errors), default=0.0)
        if mismatch < tol:
            voltages = [
                cmath.rect(voltage[i], angle[i]) for i in range(n)
            ]
            return {
                "voltages": voltages,
                "magnitudes": voltage[:],
                "angles_deg": [math.degrees(value) for value in angle],
                "p": p_calc,
                "q": q_calc,
                "iterations": iteration,
                "mismatch": mismatch,
            }
        if iteration == max_iter:
            break

        # الجاكوبيان: [dP/dδ dP/dV; dQ/dδ dQ/dV]
        variables = [(i, "angle") for i in angle_buses]
        variables += [(i, "voltage") for i in voltage_buses]
        equations = [(i, "p") for i in angle_buses]
        equations += [(i, "q") for i in voltage_buses]
        jacobian = []
        for i, equation in equations:
            row = []
            for k, variable in variables:
                g_ik = ybus[i][k].real
                b_ik = ybus[i][k].imag
                diff = angle[i] - angle[k]
                if equation == "p" and variable == "angle":
                    if i == k:
                        value = -q_calc[i] - ybus[i][i].imag * voltage[i] ** 2
                    else:
                        value = voltage[i] * voltage[k] * (
                            g_ik * math.sin(diff) - b_ik * math.cos(diff)
                        )
                elif equation == "p" and variable == "voltage":
                    if i == k:
                        value = p_calc[i] / voltage[i] + ybus[i][i].real * voltage[i]
                    else:
                        value = voltage[i] * (
                            g_ik * math.cos(diff) + b_ik * math.sin(diff)
                        )
                elif equation == "q" and variable == "angle":
                    if i == k:
                        value = p_calc[i] - ybus[i][i].real * voltage[i] ** 2
                    else:
                        value = -voltage[i] * voltage[k] * (
                            g_ik * math.cos(diff) + b_ik * math.sin(diff)
                        )
                else:  # dQ/dV
                    if i == k:
                        value = q_calc[i] / voltage[i] - ybus[i][i].imag * voltage[i]
                    else:
                        value = voltage[i] * (
                            g_ik * math.sin(diff) - b_ik * math.cos(diff)
                        )
                row.append(value)
            jacobian.append(row)

        correction = _solve_linear_system(jacobian, errors)
        for (bus_index, variable), delta in zip(variables, correction):
            if variable == "angle":
                angle[bus_index] += delta
            else:
                voltage[bus_index] += delta

    raise RuntimeError("لم يتقارب حل تدفق القدرة")


if __name__ == "__main__":
    v, ang, iters = newton_raphson_2bus()
    print(f"|V2| = {v:.4f} pu")
    print(f"زاوية V2 = {ang:.2f} درجة")
    print(f"تقارب الحل في {iters} تكرارات")
