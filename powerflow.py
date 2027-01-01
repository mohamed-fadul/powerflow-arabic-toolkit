"""أدوات بسيطة لحساب تدفق القدرة (Load Flow).

تتضمن طريقتي نيوتن-رافسون (Newton-Raphson) وFast Decoupled،
مع شرح بالعربية لكل خطوة أساسية.
"""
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


def _prepare_system(buses, lines):
    """التحقق من بيانات القضبان وتجهيز القيم الأولية المشتركة بين الطريقتين."""
    if not buses:
        raise ValueError("يجب إدخال قضيب واحد على الأقل")

    types = [str(bus.get("type", "pq")).lower() for bus in buses]
    if any(kind not in {"slack", "pv", "pq"} for kind in types):
        raise ValueError("نوع القضيب يجب أن يكون slack أو pv أو pq")
    if types.count("slack") != 1:
        raise ValueError("يجب وجود قضيب Slack واحد بالضبط")

    n = len(buses)
    return {
        "types": types,
        "n": n,
        "ybus": build_ybus(n, lines),
        "voltage": [float(bus.get("v", 1.0)) for bus in buses],
        "angle": [math.radians(float(bus.get("angle", 0.0))) for bus in buses],
        "p_specified": [float(bus.get("p", 0.0)) for bus in buses],
        "q_specified": [float(bus.get("q", 0.0)) for bus in buses],
        # الزاوية مجهولة في كل القضبان عدا Slack، ومقدار الجهد مجهول في PQ فقط
        "angle_buses": [i for i, kind in enumerate(types) if kind != "slack"],
        "voltage_buses": [i for i, kind in enumerate(types) if kind == "pq"],
    }


def _power_injections(ybus, voltage, angle):
    """حساب القدرة الفعالة وغير الفعالة المحقونة عند كل قضيب."""
    n = len(voltage)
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


def _result(voltage, angle, p_calc, q_calc, iterations, mismatch, method):
    """تجميع نتيجة الحل بنفس الشكل في الطريقتين."""
    return {
        "voltages": [cmath.rect(v, a) for v, a in zip(voltage, angle)],
        "magnitudes": voltage[:],
        "angles_deg": [math.degrees(value) for value in angle],
        "p": p_calc,
        "q": q_calc,
        "iterations": iterations,
        "mismatch": mismatch,
        "method": method,
    }


def _solve_newton_raphson_once(buses, lines, tol=1e-8, max_iter=50):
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
    system = _prepare_system(buses, lines)
    ybus = system["ybus"]
    voltage = system["voltage"]
    angle = system["angle"]
    p_specified = system["p_specified"]
    q_specified = system["q_specified"]
    angle_buses = system["angle_buses"]
    voltage_buses = system["voltage_buses"]

    mismatch = float("inf")
    for iteration in range(max_iter + 1):
        p_calc, q_calc = _power_injections(ybus, voltage, angle)
        errors = [p_specified[i] - p_calc[i] for i in angle_buses]
        errors += [q_specified[i] - q_calc[i] for i in voltage_buses]
        mismatch = max((abs(error) for error in errors), default=0.0)
        if mismatch < tol:
            return _result(
                voltage, angle, p_calc, q_calc, iteration, mismatch,
                "newton_raphson",
            )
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


def _solve_fast_decoupled_once(buses, lines, tol=1e-8, max_iter=100):
    """حل تدفق قدرة متعدد القضبان بطريقة Fast Decoupled.

    الفكرة التعليمية: في شبكات النقل تكون المقاومة أصغر بكثير من المفاعلة،
    فتتأثر القدرة الفعالة P أساسًا بزوايا الجهد δ، وتتأثر القدرة غير
    الفعالة Q أساسًا بمقادير الجهد V. لذلك نفصل المسألة إلى خطوتين
    ثابتتين لا تتغير مصفوفتاهما أثناء التكرار:

    - ``ΔP / V = B' · Δδ``  لكل القضبان عدا Slack
    - ``ΔQ / V = B'' · ΔV`` لقضبان PQ فقط

    حيث تُبنى B' من مقلوب مفاعلة الخطوط ``1/x`` مع إهمال المقاومة،
    وتُبنى B'' من سالب الجزء التخيلي لمصفوفة Ybus.
    المدخلات والمخرجات بنفس صيغة ``solve_load_flow`` تمامًا،
    حتى يسهل مقارنة الطريقتين على نفس المثال.

    ملاحظة: لأن المصفوفتين ثابتتان، تحتاج هذه الطريقة عادة تكرارات
    أكثر من نيوتن-رافسون، لكن كل تكرار أرخص حسابيًا. وتضعف دقة
    التقارب إذا كانت نسبة R/X كبيرة.
    """
    system = _prepare_system(buses, lines)
    ybus = system["ybus"]
    voltage = system["voltage"]
    angle = system["angle"]
    p_specified = system["p_specified"]
    q_specified = system["q_specified"]
    angle_buses = system["angle_buses"]
    voltage_buses = system["voltage_buses"]

    # بناء B': القطر مجموع 1/x للخطوط المتصلة بالقضيب،
    # وخارج القطر سالب 1/x للخط الرابط بين القضيبين
    position = {bus: idx for idx, bus in enumerate(angle_buses)}
    b_prime = [[0.0] * len(angle_buses) for _ in angle_buses]
    for f, t, z in lines:
        if z.imag == 0:
            raise ValueError(
                "طريقة Fast Decoupled تتطلب مفاعلة خط غير صفرية (x ≠ 0)"
            )
        inv_x = 1.0 / z.imag
        for bus in (f, t):
            if bus in position:
                b_prime[position[bus]][position[bus]] += inv_x
        if f in position and t in position:
            b_prime[position[f]][position[t]] -= inv_x
            b_prime[position[t]][position[f]] -= inv_x

    # بناء B'': سالب الجزء التخيلي من Ybus لقضبان PQ
    b_double_prime = [
        [-ybus[i][k].imag for k in voltage_buses] for i in voltage_buses
    ]

    mismatch = float("inf")
    for iteration in range(max_iter + 1):
        p_calc, q_calc = _power_injections(ybus, voltage, angle)
        dp = [p_specified[i] - p_calc[i] for i in angle_buses]
        dq = [q_specified[i] - q_calc[i] for i in voltage_buses]
        mismatch = max(
            (abs(error) for error in dp + dq), default=0.0
        )
        if mismatch < tol:
            return _result(
                voltage, angle, p_calc, q_calc, iteration, mismatch,
                "fast_decoupled",
            )
        if iteration == max_iter:
            break

        # الخطوة الأولى: تصحيح الزوايا من عدم تطابق القدرة الفعالة
        if angle_buses:
            rhs = [dp[idx] / voltage[i] for idx, i in enumerate(angle_buses)]
            for i, delta in zip(
                angle_buses, _solve_linear_system(b_prime, rhs)
            ):
                angle[i] += delta

        # الخطوة الثانية: إعادة حساب Q بعد تحديث الزوايا، ثم تصحيح الجهود
        if voltage_buses:
            _, q_calc = _power_injections(ybus, voltage, angle)
            rhs = [
                (q_specified[i] - q_calc[i]) / voltage[i]
                for i in voltage_buses
            ]
            for i, delta in zip(
                voltage_buses, _solve_linear_system(b_double_prime, rhs)
            ):
                voltage[i] += delta

    raise RuntimeError(
        "لم يتقارب حل Fast Decoupled؛ جرّب نيوتن-رافسون، "
        "خصوصًا إذا كانت نسبة R/X كبيرة"
    )



def _solve_with_q_limits(buses, lines, solver_once, tol, max_iter):
    """تطبيق حدود القدرة غير الفعالة على قضبان PV فوق أي من الطريقتين.

    إذا تجاوزت Q المحسوبة عند قضيب PV حدَّها الأدنى ``q_min`` أو الأعلى
    ``q_max``، فهذا يعني عمليًا أن المولد بلغ أقصى قدرته على توليد أو
    امتصاص القدرة غير الفعالة، فلا يستطيع تثبيت الجهد عند القيمة
    المطلوبة. عندها يتحول القضيب إلى PQ بقدرة غير فعالة ثابتة عند
    الحد المتجاوَز، ويصبح مقدار جهده مجهولًا يُحسب من الحل، ثم يُعاد
    الحل من آخر قيم وصلنا إليها (warm start). يبقى القضيب المحوَّل
    PQ حتى نهاية الحل حتى لا يتذبذب بين النوعين.
    """
    for bus in buses:
        q_min, q_max = bus.get("q_min"), bus.get("q_max")
        if q_min is not None and q_max is not None and float(q_min) > float(q_max):
            raise ValueError("يجب أن يكون q_min أصغر من q_max أو مساويًا له")

    working = [dict(bus) for bus in buses]
    limited_buses = []
    total_iterations = 0
    while True:
        result = solver_once(working, lines, tol=tol, max_iter=max_iter)
        total_iterations += result["iterations"]

        violations = []
        for i, bus in enumerate(working):
            if str(bus.get("type", "pq")).lower() != "pv":
                continue
            q_min, q_max = bus.get("q_min"), bus.get("q_max")
            if q_min is not None and result["q"][i] < float(q_min) - 1e-9:
                violations.append((i, float(q_min)))
            elif q_max is not None and result["q"][i] > float(q_max) + 1e-9:
                violations.append((i, float(q_max)))

        if not violations:
            result["iterations"] = total_iterations
            result["bus_types"] = [
                str(bus.get("type", "pq")).lower() for bus in working
            ]
            result["q_limited_buses"] = limited_buses
            return result

        # تحويل كل قضيب متجاوز لحدّه إلى PQ عند الحد، مع بدء الحل
        # التالي من الجهود والزوايا الحالية لتسريع التقارب
        for i, limit in violations:
            working[i]["type"] = "pq"
            working[i]["q"] = limit
            limited_buses.append(i)
        for i, bus in enumerate(working):
            kind = str(bus.get("type", "pq")).lower()
            if kind != "slack":
                bus["angle"] = result["angles_deg"][i]
            if kind == "pq":
                bus["v"] = result["magnitudes"][i]


def solve_load_flow(buses, lines, tol=1e-8, max_iter=50):
    """حل تدفق قدرة متعدد القضبان بطريقة نيوتن-رافسون.

    صيغة القضبان والخطوط والمخرجات موثقة في
    ``_solve_newton_raphson_once``. إضافة إلى ذلك، يمكن لقضيب PV أن
    يحدد ``q_min`` و/أو ``q_max`` بالـper-unit؛ فإذا تجاوزت القدرة
    غير الفعالة اللازمة لتثبيت جهده أحد الحدين، تحوّل إلى قضيب PQ
    عند ذلك الحد ولم يعد جهده مثبتًا. النتيجة تتضمن أيضًا
    ``bus_types`` (النوع النهائي لكل قضيب) و``q_limited_buses``
    (أرقام القضبان التي تحوّلت بسبب الحدود).
    """
    return _solve_with_q_limits(
        buses, lines, _solve_newton_raphson_once, tol, max_iter
    )


def solve_fast_decoupled(buses, lines, tol=1e-8, max_iter=100):
    """حل تدفق قدرة متعدد القضبان بطريقة Fast Decoupled.

    بنفس صيغة ``solve_load_flow`` تمامًا، بما فيها حدود ``q_min``
    و``q_max`` لقضبان PV وتحوّلها إلى PQ عند تجاوز الحد، ومفتاحا
    ``bus_types`` و``q_limited_buses`` في النتيجة. شرح فكرة الفصل
    بين P-δ وQ-V موجود في ``_solve_fast_decoupled_once``.
    """
    return _solve_with_q_limits(
        buses, lines, _solve_fast_decoupled_once, tol, max_iter
    )


if __name__ == "__main__":
    v, ang, iters = newton_raphson_2bus()
    print(f"|V2| = {v:.4f} pu")
    print(f"زاوية V2 = {ang:.2f} درجة")
    print(f"تقارب الحل في {iters} تكرارات")
