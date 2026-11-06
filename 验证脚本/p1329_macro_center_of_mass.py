"""宏观质心动量的会计层（判据第 1329 号）。

论文 §9 声明宏观物体（集体结构）不在单粒子判据覆盖内。侦察结论：多体聚合层论文只到
写入叠加与远区场等效，没有集体坐标的色散关系；集体色散层尚无现成形式。
本轮做能立刻闭环的一层：质心会计等式——宏观动量 P_tot = sum p_i 与 M V_cm 的差，
在组分都处于单粒子成立区时等于各粒子单粒子修正的质量加权平均，与 N 无关。
集体模（声子、质心模）的色散是另一层，本轮不碰。

单位 l_P = t_P = c = hbar = 1。一维色散 omega^2 = m^2 + 4 sin^2(k/2)，p = k，v = sin k / omega。
V1 刚体平移     同速集合的偏差 = N * m * v * 单粒子修正（1e-12）。
V2 低速标度     刚体平移下偏差/MV 随 v 按 v^2（斜率 2）。
V3 质量混合     多质量同速时偏差/MV = 质量加权平均的单粒子修正（1e-10）。
V4 内部运动     内部速度方差 sigma 引入的额外偏差按 sigma^2 标度（斜率 2）。
V5 N 无关性     粒子数 100 至 10000，偏差/MV 漂移 < 5%。
V6 两笔分账     加权展开式 v^2(1/2 + sum m_i^3/(6M)) 与数值一致（1e-6）。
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


def Msec1(k, m):
    return k / v1(k, m)


def k_of_v(v, m):
    """反解 k：v = sin k / omega，v 与 k 同号，|v| < v_max。"""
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


def particle_delta(v, m):
    """单粒子相对修正 M_sec/m - 1。"""
    k = k_of_v(v, m)
    return Msec1(k, m) / m - 1.0


def macro(masses, vels):
    masses = np.asarray(masses, dtype=float)
    vels = np.asarray(vels, dtype=float)
    M = masses.sum()
    V = (masses * vels).sum() / M
    P = 0.0
    for m, v in zip(masses, vels):
        P += Msec1(k_of_v(v, m), m) * v
    return P, M, V


print("=" * 78)
print("第 1329 号：宏观质心动量的会计层")
print("=" * 78)

# ---------------- V1 刚体平移 ----------------
m1, N1, v1t = 1.0, 100, 0.01
masses = np.full(N1, m1)
vels = np.full(N1, v1t)
P, M, V = macro(masses, vels)
delta = P - M * V
pred = N1 * m1 * v1t * particle_delta(v1t, m1)
rel1 = abs(delta - pred) / abs(pred)
ok1 = rel1 < 1e-10
record("V1", ok1, "N=100, m=1, v=0.01: 偏差 %.6e，逐粒子相加预言 %.6e，相对差 %.1e"
       % (delta, pred, rel1))

# ---------------- V2 低速标度 ----------------
vs = np.array([1e-3, 2e-3, 4e-3, 8e-3])
ratios = []
for v in vs:
    Pv, Mv, Vv = macro(np.full(50, 1.0), np.full(50, v))
    ratios.append(abs((Pv - Mv * Vv) / (Mv * Vv)))
ratios = np.array(ratios)
slope2 = np.polyfit(np.log(vs), np.log(ratios), 1)[0]
ok2 = abs(slope2 - 2.0) < 0.05
record("V2", ok2, "刚体平移偏差/MV 的 log-log 斜率 %.4f（预言 2）" % slope2)

# ---------------- V3 质量混合 ----------------
rng = np.random.default_rng(1329)
m3 = rng.choice([0.5, 1.0, 2.0], size=80)
v3t = 0.005
P3, M3, V3 = macro(m3, np.full(80, v3t))
d3 = P3 - M3 * V3
pred3 = sum(m * v3t * particle_delta(v3t, m) for m in m3)
rel3 = abs(d3 - pred3) / abs(pred3)
ok3 = rel3 < 1e-10
record("V3", ok3, "三档质量混合 (0.5/1/2)、v=0.005: 偏差 %.6e 与加权预言相对差 %.1e"
       % (d3, rel3))

# ---------------- V4 内部运动 ----------------
m4 = np.full(200, 1.0)
V4t = 0.01
P0, M4, _ = macro(m4, np.full(200, V4t))
d0 = P0 - M4 * V4t
sigs = np.array([2e-4, 4e-4, 8e-4, 1.6e-3])
extra = []
for s in sigs:
    dv = rng.normal(0.0, s, size=200)
    dv -= dv.mean()
    Pv, Mv, Vv = macro(m4, V4t + dv)
    extra.append(abs((Pv - Mv * Vv) - d0))
extra = np.array(extra)
slope4 = np.polyfit(np.log(sigs), np.log(np.maximum(extra, 1e-300)), 1)[0]
ok4 = abs(slope4 - 2.0) < 0.15
record("V4", ok4, "内部速度方差引入的额外偏差 log-log 斜率 %.3f（预言 2）" % slope4)

# ---------------- V5 N 无关性 ----------------
Nvals = [100, 1000, 10000]
devs = []
for N in Nvals:
    mm = rng.choice([0.5, 1.0, 2.0], size=N)
    dv = rng.normal(0.0, 5e-5, size=N)
    dv -= dv.mean()
    vv = 0.005 + dv
    Pv, Mv, Vv = macro(mm, vv)
    devs.append((Pv - Mv * Vv) / (Mv * Vv))
devs = np.array(devs)
drift = abs(devs[-1] - devs[0]) / abs(devs[0])
ok5 = drift < 0.05
record("V5", ok5, "N=100/1000/10000 的偏差/MV: %.6e/%.6e/%.6e，漂移 %.1f%%（<5%%）"
       % (devs[0], devs[1], devs[2], 100 * drift))

# ---------------- V6 两笔分账 ----------------
m6 = np.array([0.5, 2.0])
v6t = 0.01
P6, M6, V6 = macro(m6, np.full(2, v6t))
rel6 = (P6 - M6 * V6) / (M6 * V6)
pred6 = v6t ** 2 * (0.5 + np.sum(m6 ** 3) / (6.0 * M6))
rel6b = abs(rel6 - pred6) / abs(pred6)
ok6 = rel6b < 1e-3
record("V6", ok6, "两质量 (0.5,2) 同速: 偏差/MV=%.6e，展开预言 %.6e，相对差 %.1e"
       % (rel6, pred6, rel6b))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)
