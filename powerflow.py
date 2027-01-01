"""أدوات بسيطة لحساب تدفق القدرة (Load Flow) بطريقة نيوتن-رافسون."""
import cmath
import math

__version__ = "0.6.0"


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


def _solve_linear(matrix, rhs):
    """حل نظام خطي A x = b بالحذف الغاوسي مع اختيار المحور الجزئي."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise RuntimeError("مصفوفة الجاكوبيان شاذة (singular)، راجع بيانات النظام")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(col + 1, n):
            factor = aug[r][col] / aug[col][col]
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))) / aug[i][i]
    return x


def _power_injections(ybus, v_mag, theta):
    """حساب القدرة الفعالة وغير الفعالة المحقونة عند كل قضيب.

    P_i = sum_k V_i V_k (G_ik cos(theta_i-theta_k) + B_ik sin(theta_i-theta_k))
    Q_i = sum_k V_i V_k (G_ik sin(theta_i-theta_k) - B_ik cos(theta_i-theta_k))
    """
    n = len(v_mag)
    p = [0.0] * n
    q = [0.0] * n
    for i in range(n):
        for k in range(n):
            g, b = ybus[i][k].real, ybus[i][k].imag
            angle = theta[i] - theta[k]
            p[i] += v_mag[i] * v_mag[k] * (g * math.cos(angle) + b * math.sin(angle))
            q[i] += v_mag[i] * v_mag[k] * (g * math.sin(angle) - b * math.cos(angle))
    return p, q


def _solve_power_flow_nr(buses, lines, tol=1e-8, max_iter=50, trace=False):
    """حل تدفق القدرة لنظام متعدد القضبان بطريقة نيوتن-رافسون.

    المدخلات:
      buses: قائمة قواميس، واحد لكل قضيب، بالترتيب من القضيب 0:
        - {"type": "slack", "v": 1.05, "angle_deg": 0.0}
          قضيب مرجعي واحد فقط: الجهد والزاوية معلومان.
        - {"type": "pv", "p": 0.8, "v": 1.02}
          قضيب توليد: القدرة الفعالة ومقدار الجهد معلومان.
        - {"type": "pq", "p": -0.6, "q": -0.25}
          قضيب حمل: القدرتان معلومتان.
        القيم p و q هي القدرة المحقونة (التوليد ناقص الحمل) بالـper-unit،
        فالحمل الصافي تكون قيمته سالبة.
      lines: قائمة خطوط (from_bus, to_bus, impedance) كما في build_ybus.

    يعيد قاموسًا فيه:
      voltages: الجهود المركبة، v_mag: مقادير الجهود،
      angle_deg: زوايا الجهود بالدرجات، p و q: القدرات المحقونة المحسوبة
      عند كل قضيب (منها قدرة قضيب Slack وقدرة PV غير الفعالة)،
      iterations: عدد التكرارات، max_mismatch: أكبر خطأ متبقٍّ،
      mismatch_history: أكبر خطأ في كل تكرار (لرؤية سرعة التقارب).

    إذا مرّرت trace=True يضاف مفتاح steps: قائمة بكل خطوة من الحل
    (الجهود والزوايا والقدرات المحسوبة وأخطاء القدرة والتصحيحات
    في كل تكرار)، تصلح للشرح التعليمي عبر format_steps_arabic.
    """
    n = len(buses)
    if n < 2:
        raise ValueError("النظام يحتاج قضيبين على الأقل")
    types = [str(bus.get("type", "")).lower() for bus in buses]
    if types.count("slack") != 1:
        raise ValueError("النظام يحتاج قضيب Slack واحدًا بالضبط")
    if any(t not in ("slack", "pv", "pq") for t in types):
        raise ValueError("نوع القضيب يجب أن يكون slack أو pv أو pq")

    ybus = build_ybus(n, lines)
    v_mag = [float(bus.get("v", 1.0)) for bus in buses]
    theta = [math.radians(float(bus.get("angle_deg", bus.get("angle", 0.0)))) for bus in buses]
    p_spec = [float(bus.get("p", 0.0)) for bus in buses]
    q_spec = [float(bus.get("q", 0.0)) for bus in buses]

    # المجهولات: زوايا كل القضبان عدا Slack، ومقادير جهد قضبان PQ فقط.
    angle_buses = [i for i in range(n) if types[i] != "slack"]
    voltage_buses = [i for i in range(n) if types[i] == "pq"]

    mismatch_history = []
    steps = []
    for iteration in range(1, max_iter + 1):
        p_calc, q_calc = _power_injections(ybus, v_mag, theta)
        # أخطاء القدرة: المعلوم ناقص المحسوب
        mismatch = [p_spec[i] - p_calc[i] for i in angle_buses]
        mismatch += [q_spec[i] - q_calc[i] for i in voltage_buses]
        max_mismatch = max((abs(m) for m in mismatch), default=0.0)
        mismatch_history.append(max_mismatch)
        step = None
        if trace:
            step = {
                # رقم الخطوة = عدد التصحيحات المطبقة حتى الآن
                # (0 هي التخمين الابتدائي قبل أي تصحيح)
                "iteration": iteration - 1,
                "v_mag": v_mag[:],
                "angle_deg": [math.degrees(t) for t in theta],
                "p_calc": p_calc[:],
                "q_calc": q_calc[:],
                "mismatch_p": {i: p_spec[i] - p_calc[i] for i in angle_buses},
                "mismatch_q": {i: q_spec[i] - q_calc[i] for i in voltage_buses},
                "max_mismatch": max_mismatch,
                "correction_theta_deg": {},
                "correction_v": {},
                "converged": max_mismatch < tol,
            }
            steps.append(step)
        if max_mismatch < tol:
            voltages = [cmath.rect(v_mag[i], theta[i]) for i in range(n)]
            result = {
                "voltages": voltages,
                "v_mag": v_mag[:],
                "angle_deg": [math.degrees(t) for t in theta],
                "p": p_calc,
                "q": q_calc,
                "iterations": iteration - 1,
                "max_mismatch": max_mismatch,
                "mismatch_history": mismatch_history,
                "magnitudes": v_mag[:],
                "angles_deg": [math.degrees(t) for t in theta],
                "bus_types": types[:],
                "q_limited_buses": [],
            }
            if trace:
                result["steps"] = steps
            return result

        # بناء الجاكوبيان: [dP/dtheta  dP/dV; dQ/dtheta  dQ/dV]
        rows = [(i, "p") for i in angle_buses] + [(i, "q") for i in voltage_buses]
        cols = [(k, "theta") for k in angle_buses] + [(k, "v") for k in voltage_buses]
        jacobian = []
        for i, kind in rows:
            row = []
            for k, var in cols:
                g, b = ybus[i][k].real, ybus[i][k].imag
                angle = theta[i] - theta[k]
                if i == k:
                    if kind == "p" and var == "theta":
                        value = -q_calc[i] - b * v_mag[i] ** 2
                    elif kind == "p":
                        value = p_calc[i] / v_mag[i] + g * v_mag[i]
                    elif var == "theta":
                        value = p_calc[i] - g * v_mag[i] ** 2
                    else:
                        value = q_calc[i] / v_mag[i] - b * v_mag[i]
                elif kind == "p" and var == "theta":
                    value = v_mag[i] * v_mag[k] * (
                        g * math.sin(angle) - b * math.cos(angle)
                    )
                elif kind == "p":
                    value = v_mag[i] * (g * math.cos(angle) + b * math.sin(angle))
                elif var == "theta":
                    value = -v_mag[i] * v_mag[k] * (
                        g * math.cos(angle) + b * math.sin(angle)
                    )
                else:
                    value = v_mag[i] * (g * math.sin(angle) - b * math.cos(angle))
                row.append(value)
            jacobian.append(row)

        correction = _solve_linear(jacobian, mismatch)
        for idx, i in enumerate(angle_buses):
            theta[i] += correction[idx]
            if step is not None:
                step["correction_theta_deg"][i] = math.degrees(correction[idx])
        for idx, i in enumerate(voltage_buses):
            v_mag[i] += correction[len(angle_buses) + idx]
            if step is not None:
                step["correction_v"][i] = correction[len(angle_buses) + idx]

    raise RuntimeError("لم يتقارب الحل، جرّب مراجعة البيانات أو زيادة max_iter")


def format_steps_arabic(buses, steps, tol=1e-8):
    """تحويل خطوات الحل (من solve_power_flow مع trace=True) إلى شرح عربي.

    يشرح كل خطوة بأرقامها الفعلية: التخمين الابتدائي، حساب القدرة
    المحقونة، أخطاء القدرة ΔP وΔQ (المعلوم ناقص المحسوب)، حل معادلة
    الجاكوبيان [ΔP; ΔQ] = J [Δθ; ΔV] للحصول على التصحيحات، ثم تحديث
    الزوايا والجهود، حتى يصبح أكبر خطأ أصغر من tol فيتقارب الحل.
    """
    types = [str(bus.get("type", "")).lower() for bus in buses]
    lines_out = []
    lines_out.append("شرح حل تدفق القدرة بطريقة نيوتن-رافسون خطوة بخطوة")
    lines_out.append("=" * 55)
    lines_out.append(
        "المجهولات: زوايا جهد كل القضبان عدا Slack، "
        "ومقادير جهد قضبان PQ فقط؛ أما جهد Slack وPV وقدراتهما "
        "المعلومة فثابتة طوال الحل."
    )
    for step in steps:
        lines_out.append("")
        if step["iteration"] == 0:
            lines_out.append(
                "الخطوة 0 — التخمين الابتدائي (Flat Start): نبدأ بزوايا صفر "
                "وجهود PQ عند 1.0 pu ما لم يُعطَ تخمين آخر، "
                "ثم نحسّن التخمين تكرارًا بعد تكرار."
            )
        else:
            lines_out.append(f"الخطوة {step['iteration']} — بعد تطبيق التصحيح السابق:")
        for i, bus_type in enumerate(types):
            lines_out.append(
                f"  القضيب {i} ({bus_type}): |V| = {step['v_mag'][i]:.4f} pu، "
                f"الزاوية = {step['angle_deg'][i]:+.3f} درجة، "
                f"P المحسوبة = {step['p_calc'][i]:+.4f} pu، "
                f"Q المحسوبة = {step['q_calc'][i]:+.4f} pu"
            )
        lines_out.append(
            "  أخطاء القدرة (المعلوم ناقص المحسوب): "
            + "، ".join(
                [f"ΔP{i} = {v:+.4f}" for i, v in step["mismatch_p"].items()]
                + [f"ΔQ{i} = {v:+.4f}" for i, v in step["mismatch_q"].items()]
            )
            + " pu"
        )
        lines_out.append(f"  أكبر خطأ = {step['max_mismatch']:.3e} pu")
        if step["converged"]:
            lines_out.append(
                f"  أكبر خطأ أصغر من حد التقارب tol = {tol:.0e}، "
                "إذن تقارب الحل والجهود أعلاه هي النتيجة النهائية."
            )
        else:
            lines_out.append(
                "  نحل معادلة الجاكوبيان [ΔP; ΔQ] = J [Δθ; ΔV] "
                "للحصول على تصحيحات الزوايا والجهود:"
            )
            for i, d_theta in step["correction_theta_deg"].items():
                lines_out.append(
                    f"    Δθ{i} = {d_theta:+.3f} درجة، "
                    f"فتصبح الزاوية {step['angle_deg'][i] + d_theta:+.3f} درجة"
                )
            for i, d_v in step["correction_v"].items():
                lines_out.append(
                    f"    ΔV{i} = {d_v:+.4f} pu، "
                    f"فيصبح |V{i}| = {step['v_mag'][i] + d_v:.4f} pu"
                )
    return "\n".join(lines_out)




def _solve_fast_decoupled_core(buses, lines, tol=1e-8, max_iter=100):
    """حل تدفق القدرة بطريقة Fast Decoupled (FDLF) — صيغة XB.

    الفكرة: في شبكات النقل X أكبر بكثير من R، وزوايا الجهود صغيرة،
    ومقادير الجهود قريبة من 1 pu. عندها ترتبط القدرة الفعالة P
    بزوايا الجهد theta أساسًا، والقدرة غير الفعالة Q بمقادير الجهد V
    أساسًا، فينفصل الحل إلى معادلتين خطيتين ثابتتين لا تتغيران
    من تكرار لآخر (بدل بناء الجاكوبيان الكامل كل مرة كما في نيوتن-رافسون):

        [dP / V] = B'  [d_theta]      (لقضبان PV وPQ)
        [dQ / V] = B''  [dV]          (لقضبان PQ فقط)

    حيث B' تُبنى من مقلوب مفاعلات الخطوط 1/x مع إهمال المقاومة،
    وB'' هي سالب الجزء التخيلي من Ybus. لذلك تكون كل تكراراتها
    أرخص حسابيًا، لكنها تحتاج عادة تكرارات أكثر من نيوتن-رافسون،
    وقد تتقارب ببطء أو لا تتقارب إذا لم يتحقق شرط X >> R.

    المدخلات والمخرجات بنفس صيغة solve_power_flow تمامًا،
    فيسهل مقارنة نتيجتي الطريقتين على نفس النظام.
    """
    n = len(buses)
    if n < 2:
        raise ValueError("النظام يحتاج قضيبين على الأقل")
    types = [str(bus.get("type", "")).lower() for bus in buses]
    if types.count("slack") != 1:
        raise ValueError("النظام يحتاج قضيب Slack واحدًا بالضبط")
    if any(t not in ("slack", "pv", "pq") for t in types):
        raise ValueError("نوع القضيب يجب أن يكون slack أو pv أو pq")

    ybus = build_ybus(n, lines)
    v_mag = [float(bus.get("v", 1.0)) for bus in buses]
    theta = [math.radians(float(bus.get("angle_deg", bus.get("angle", 0.0)))) for bus in buses]
    p_spec = [float(bus.get("p", 0.0)) for bus in buses]
    q_spec = [float(bus.get("q", 0.0)) for bus in buses]

    angle_buses = [i for i in range(n) if types[i] != "slack"]
    voltage_buses = [i for i in range(n) if types[i] == "pq"]

    # B': من مفاعلات الخطوط فقط (إهمال المقاومة R)
    b_prime_full = [[0.0] * n for _ in range(n)]
    for f, t, z in lines:
        if abs(z.imag) < 1e-14:
            raise ValueError("طريقة Fast Decoupled تحتاج مفاعلة خط غير صفرية")
        susceptance = 1.0 / z.imag
        b_prime_full[f][f] += susceptance
        b_prime_full[t][t] += susceptance
        b_prime_full[f][t] -= susceptance
        b_prime_full[t][f] -= susceptance
    b_prime = [[b_prime_full[i][k] for k in angle_buses] for i in angle_buses]

    # B'': سالب الجزء التخيلي من Ybus لقضبان PQ
    b_double_prime = [
        [-ybus[i][k].imag for k in voltage_buses] for i in voltage_buses
    ]

    mismatch_history = []
    for iteration in range(1, max_iter + 1):
        p_calc, q_calc = _power_injections(ybus, v_mag, theta)
        mismatch_p = [p_spec[i] - p_calc[i] for i in angle_buses]
        mismatch_q = [q_spec[i] - q_calc[i] for i in voltage_buses]
        max_mismatch = max(
            (abs(m) for m in mismatch_p + mismatch_q), default=0.0
        )
        mismatch_history.append(max_mismatch)
        if max_mismatch < tol:
            voltages = [cmath.rect(v_mag[i], theta[i]) for i in range(n)]
            return {
                "voltages": voltages,
                "v_mag": v_mag[:],
                "angle_deg": [math.degrees(t) for t in theta],
                "p": p_calc,
                "q": q_calc,
                "iterations": iteration - 1,
                "max_mismatch": max_mismatch,
                "mismatch_history": mismatch_history,
                "magnitudes": v_mag[:],
                "angles_deg": [math.degrees(t) for t in theta],
                "bus_types": types[:],
                "q_limited_buses": [],
            }

        # نصف التكرار الأول: تحديث الزوايا من أخطاء القدرة الفعالة
        if angle_buses:
            rhs = [
                mismatch_p[idx] / v_mag[i]
                for idx, i in enumerate(angle_buses)
            ]
            d_theta = _solve_linear(b_prime, rhs)
            for idx, i in enumerate(angle_buses):
                theta[i] += d_theta[idx]

        # نصف التكرار الثاني: تحديث مقادير الجهد من أخطاء القدرة
        # غير الفعالة بعد إعادة حسابها بالزوايا الجديدة
        if voltage_buses:
            _, q_calc = _power_injections(ybus, v_mag, theta)
            rhs = [
                (q_spec[i] - q_calc[i]) / v_mag[i] for i in voltage_buses
            ]
            # المعادلة: dQ/V = B'' dV حيث B'' سالب الجزء التخيلي من Ybus
            d_v = _solve_linear(b_double_prime, rhs)
            for idx, i in enumerate(voltage_buses):
                v_mag[i] += d_v[idx]

    raise RuntimeError(
        "لم يتقارب الحل بطريقة Fast Decoupled، "
        "جرّب نيوتن-رافسون أو راجع شرط X >> R في بيانات الخطوط"
    )


def _with_q_limits(core_solver, buses, lines, kwargs):
    """تطبيق حدود القدرة غير الفعالة Q limits لقضبان PV حول أي طريقة حل.

    المولد الحقيقي لا يستطيع توليد أو امتصاص قدرة غير فعالة بلا نهاية:
    إذا احتاج تثبيت جهد قضيب PV قدرة Q خارج حديه الاختياريين
    q_min وq_max، يتحول القضيب إلى PQ بقدرة غير فعالة ثابتة عند
    الحد المتجاوَز ويصبح جهده مجهولًا يُحسب من الحل، ثم يُعاد الحل.
    النتيجة تخبرك بما حدث عبر bus_types (النوع النهائي لكل قضيب)
    وq_limited_buses (أرقام القضبان المتحوّلة). من غير حدود يبقى
    السلوك كما كان تمامًا (توافق خلفي).
    """
    for bus in buses:
        if str(bus.get("type", "")).lower() == "pv":
            q_min, q_max = bus.get("q_min"), bus.get("q_max")
            if q_min is not None and q_max is not None and q_min > q_max:
                raise ValueError("q_min يجب أن يكون أصغر من q_max أو يساويه")
    working = [dict(bus) for bus in buses]
    q_limited_buses = []
    while True:
        result = core_solver(working, lines, **kwargs)
        violations = []
        for i, bus in enumerate(working):
            if str(bus.get("type", "")).lower() != "pv":
                continue
            q_max, q_min = bus.get("q_max"), bus.get("q_min")
            if q_max is not None and result["q"][i] > q_max + 1e-9:
                violations.append((i, float(q_max)))
            elif q_min is not None and result["q"][i] < q_min - 1e-9:
                violations.append((i, float(q_min)))
        if not violations:
            break
        for i, limit in violations:
            # يتحول إلى PQ عند الحد، ويبقى جهده الحالي تخمينًا ابتدائيًا
            working[i] = {**working[i], "type": "pq", "q": limit,
                          "v": result["v_mag"][i]}
            q_limited_buses.append(i)
    result["bus_types"] = [
        str(bus.get("type", "")).lower() for bus in working
    ]
    result["q_limited_buses"] = q_limited_buses
    return result


def solve_power_flow(buses, lines, tol=1e-8, max_iter=50, trace=False):
    """حل تدفق القدرة متعدد القضبان (Slack/PV/PQ) بنيوتن-رافسون.

    يدعم حدود القدرة غير الفعالة الاختيارية q_min/q_max لقضبان PV
    (انظر _with_q_limits)، وخيار trace=True للشرح العربي خطوة بخطوة
    عبر format_steps_arabic. المدخلات والمخرجات موثقة في
    _solve_power_flow_nr.
    """
    return _with_q_limits(
        _solve_power_flow_nr, buses, lines,
        {"tol": tol, "max_iter": max_iter, "trace": trace},
    )


def solve_fast_decoupled(buses, lines, tol=1e-8, max_iter=100):
    """حل تدفق القدرة بطريقة Fast Decoupled (صيغة XB).

    بنفس مدخلات ومخرجات solve_power_flow، ويدعم حدود q_min/q_max
    لقضبان PV بنفس الطريقة.
    """
    return _with_q_limits(
        _solve_fast_decoupled_core, buses, lines,
        {"tol": tol, "max_iter": max_iter},
    )


# أسماء بديلة متوافقة مع النسخ المرفوعة على GitHub
solve_load_flow = solve_power_flow
load_flow = solve_power_flow
fast_decoupled_load_flow = solve_fast_decoupled
