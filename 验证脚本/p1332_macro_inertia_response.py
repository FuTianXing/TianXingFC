"""宏观惯性响应的质量分账（判据第 1332 号）。

P3-54 的响应层。第 1329 号给了会计层（质心动量偏差 = 组分修正加权平均），
第 1328 号给了单粒子定律 $F=M_tan a$，第 1327 号给了切线/割线分家。
本轮把三者接到宏观惯性响应：总力均分给 N 个组分时，质心加速度用哪个质量。

单位 l_P = t_P = c = hbar = 1。一维色散 omega^2 = m^2 + 4 sin^2(k/2)。
切线 M_tan = 1/(dv/dk)（惯性），割线 M_sec = k/v（动量）。

X1 低速极限      小 k 下质心加速度回到 F_tot/M（相对差 <1e-6）。
X2 带内失效       k~1 时与 F_tot/M 的偏差 >0.1（会计层不再适用）。
X3 割线误用更差   用 M_sec 当惯性算加速度，偏差大于切线方案的 2 倍。
X4 负惯性聚合     组分全在负切线区（k>k_*）时，质心加速度与外力反号。
X5 偏差标度       低速偏差随 v 按 v^2（斜率 2）。
X6 聚合一致性     加权公式与逐粒子相加一致（1e-12）。
"""

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


def omega1(k, m):
    return np.sqrt(m * m + 4.0 * np.sin(0.5 * k) ** 2)


def v1(k, m):
    return np.sin(k) / omega1(k, m)


def dv1(k, m):
    w = omega1(k, m)
    return (np.cos(k) * w - np.sin(k) * (np.sin(k) / w)) / w ** 2


def Mtan1(k, m):
    return 1.0 / dv1(k, m)


def Msec1(k, m):
    return k / v1(k, m)


def k_of_v(v, m):
    s = np.sign(v)
    a = abs(v)
    lo, hi = 0.0, np.pi - 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if v1(mid, m) < a:
            lo = mid
        else:
            hi = mid
    return s * 0.5 * (lo + hi)


def acc_cm(masses, ks, Ftot, kind):
    """总力均分给 N 个组分，返回质心加速度。"""
    masses = np.asarray(masses, dtype=float)
    M = masses.sum()
    N = len(masses)
    F = Ftot / N
    if kind == "tan":
        Minert = np.array([Mtan1(k, m) for k, m in zip(ks, masses)])
    elif kind == "sec":
        Minert = np.array([Msec1(k, m) for k, m in zip(ks, masses)])
    else:
        Minert = masses.copy()
    a = F / Minert
    return float(np.sum(masses * a) / M)


print("=" * 78)
print("第 1332 号：宏观惯性响应的质量分账")
print("=" * 78)

rng = np.random.default_rng(1332)
N = 60
masses = rng.choice([0.5, 1.0, 2.0], size=N)

# ---------------- X1 低速极限 ----------------
ks_small = np.array([k_of_v(v, m) for v, m in zip(rng.uniform(-1e-3, 1e-3, N), masses)])
a_tan = acc_cm(masses, ks_small, 1.0, "tan")
a_newton = acc_cm(masses, ks_small, 1.0, "m")
rel1 = abs(a_tan - a_newton) / abs(a_newton)
ok1 = rel1 < 1e-6
record("X1", ok1, "低速 v~1e-3: a_cm 与 F/M 相对差 %.2e（切线->静质量）" % rel1)

# ---------------- X2 带内失效 ----------------
ks_mid = np.array([k_of_v(v, m) for v, m in zip(rng.uniform(0.4, 0.9, N), masses)])
a_tan2 = acc_cm(masses, ks_mid, 1.0, "tan")
a_newton2 = acc_cm(masses, ks_mid, 1.0, "m")
rel2 = abs(a_tan2 - a_newton2) / abs(a_newton2)
ok2 = rel2 > 0.1
record("X2", ok2, "带内 v~0.4-0.9: a_cm 与 F/M 相对差 %.3f（会计层失效）" % rel2)

# ---------------- X3 割线误用 ----------------
a_sec = acc_cm(masses, ks_mid, 1.0, "sec")
rel3 = abs(a_sec - a_tan2) / abs(a_tan2)
ok3 = rel3 > 2.0 * rel2
record("X3", ok3, "割线当惯性: 与切线方案相对差 %.3f（切线方案对 F/M 的偏差 %.3f 的 %.1f 倍）"
       % (rel3, rel2, rel3 / rel2))

# ---------------- X4 负惯性聚合 ----------------
ks_neg = np.full(N, 2.0)
masses_neg = np.ones(N)
a_neg = acc_cm(masses_neg, ks_neg, 1.0, "tan")
a_pos = acc_cm(masses_neg, np.full(N, 0.5), 1.0, "tan")
ok4 = a_neg < 0.0 < a_pos
record("X4", ok4, "k=2（负切线区）a_cm=%.4f，k=0.5（正区）a_cm=%.4f（外力均为 +1）"
       % (a_neg, a_pos))

# ---------------- X5 偏差标度 ----------------
vs = np.array([2e-4, 4e-4, 8e-4, 1.6e-3])
devs = []
for vv in vs:
    kk = np.array([k_of_v(vv * np.sign(x) if x != 0 else vv, m) for x, m in zip(rng.uniform(-1, 1, N), masses)])
    at = acc_cm(masses, kk, 1.0, "tan")
    an = acc_cm(masses, kk, 1.0, "m")
    devs.append(abs(at - an) / abs(an))
devs = np.array(devs)
slope5 = np.polyfit(np.log(vs), np.log(devs), 1)[0]
ok5 = abs(slope5 - 2.0) < 0.1
record("X5", ok5, "低速偏差随 v 的 log-log 斜率 %.3f（预言 2）" % slope5)

# ---------------- X6 聚合一致性 ----------------
Msum = masses.sum()
F = 1.0 / N
a_manual = sum(m * (F / Mtan1(k, m)) for m, k in zip(masses, ks_mid)) / Msum
rel6 = abs(a_tan2 - a_manual) / abs(a_manual)
ok6 = rel6 < 1e-12
record("X6", ok6, "加权公式与逐粒子相加相对差 %.1e" % rel6)

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)
print("\n[等效惯性质量]")
M_eff = 1.0 / a_tan2
print("  带内（v~0.4-0.9, N=60, 三档质量）: M_eff/M_tot = %.4f" % (M_eff / Msum))
print("  低速: M_eff/M_tot = %.6f" % (1.0 / a_newton / Msum))
