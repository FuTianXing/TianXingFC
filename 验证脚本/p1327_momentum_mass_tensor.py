"""P3-53 动量质量张量的带内谱与惯性质量分家（判据第 1327 号）。

上一轮（第 1326 号）判明 $P=MV$ 中的 $M$ 只能读割线，切线雅可比是惯性质量。
本轮把两者在带内的分家判成台账：变号点、发散标度、三维非对角分量、低速退化。

单位 l_P = t_P = c = hbar = 1。一维色散 omega^2 = m^2 + 4 sin^2(k/2)；
三维 omega^2 = m^2 + 4 sum_a sin^2(k_a/2)。
切线质量 = dv/dk 的倒数（惯性质量）；割线质量 = k/v（动量质量）。

T1 切线变号点    dv/dk = 0 的数值根应等于解析 k_* = arccos((m^2+2-sqrt(m^4+4m^2))/2)。
                 恒真对照：漏掉 v 的第二项后根跑到 pi/2。三档质量。
T2 切线发散标度  k -> k_* 时 M_tan ~ C/|k-k_*|（log-log 斜率 -1），M_sec 有限。
                 若割线也发散，或斜率不是 -1，判据 FAIL。
T3 三维割线精确性 非对称方向 k0=(0.3,0.5,0.7) 上积分割线张量应满足 M v = k（机器精度）且对称。
                 恒真对照：用切线 H^{-1} 冒充 M，残差应为 O(1)。
T4 非对角分量    M 的非对角/对角比随尺度 s 按 s^2 趋零（三档尺度拟合斜率 2）。
                 若张量各向同性（非对角恒零）或斜率不是 2，判据 FAIL。
T5 两质量异号    沿 [100]、m=1、k=2（越过 k_*）处切线为负、割线为正。
                 若两质量同号，判据 FAIL。
T6 低速退化      ||M - mI|| 与 ||M - M_tan|| 随 s 按 s^2 趋零（斜率 2）。
                 若为线性（斜率 1），判据 FAIL。
"""

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


# ---------------- 一维 ----------------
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


def kstar_analytic(m):
    c = (m * m + 2.0 - np.sqrt(m ** 4 + 4.0 * m * m)) / 2.0
    return np.arccos(c)


def bisect(f, a, b):
    fa = f(a)
    for _ in range(90):
        mid = 0.5 * (a + b)
        fm = f(mid)
        if fa * fm <= 0.0:
            b = mid
        else:
            a = mid
            fa = fm
    return 0.5 * (a + b)


# ---------------- 三维 ----------------
def omega3(kv, m):
    return np.sqrt(m * m + 4.0 * np.sum(np.sin(0.5 * np.asarray(kv)) ** 2))


def v3(kv, m):
    return np.sin(kv) / omega3(kv, m)


def Hmat(kv, m):
    """H[j,i] = d v_j / d k_i = delta_ij cos k_j / omega - v_j v_i / omega（对称）。"""
    kv = np.asarray(kv, dtype=float)
    w = omega3(kv, m)
    v = v3(kv, m)
    return np.diag(np.cos(kv) / w) - np.outer(v, v) / w


def solve_k(vt, m, k0, iters=60):
    k = np.array(k0, dtype=float)
    for _ in range(iters):
        dk = np.linalg.solve(Hmat(k, m), vt - v3(k, m))
        k = k + dk
        if np.linalg.norm(dk) < 1e-15:
            break
    return k


def Msec_tensor(k0, m, nt=400):
    """沿 v 射线积分切线，Simpson 权重（nt 取偶数，误差 O(nt^-4)）。"""
    k0 = np.asarray(k0, dtype=float)
    v0 = v3(k0, m)
    acc = np.zeros((3, 3))
    for i in range(nt + 1):
        t = i / nt
        if i == 0:
            A = m * np.eye(3)
        else:
            kt = solve_k(t * v0, m, t * k0)
            A = np.linalg.inv(Hmat(kt, m))
        w = 1.0 if i in (0, nt) else (4.0 if i % 2 == 1 else 2.0)
        acc += w * A
    return acc / (3.0 * nt)


print("=" * 78)
print("第 1327 号：P3-53 动量质量张量的带内谱与惯性质量分家")
print("=" * 78)

# ---------------- T1 切线变号点 ----------------
ok1 = True
detail1 = []
for m in [0.1, 1.0, 10.0]:
    ks = np.linspace(1e-6, np.pi - 1e-6, 200000)
    d = dv1(ks, m)
    idx = np.argmax(d < 0.0)
    a, b = ks[idx - 1], ks[idx]
    kroot = bisect(lambda k: dv1(k, m), a, b)
    ka = kstar_analytic(m)
    rel = abs(kroot - ka) / ka
    vmax = (np.sqrt(m * m + 4.0) - m) / 2.0
    dv_rel = abs(v1(kroot, m) - vmax) / vmax
    detail1.append((m, kroot, ka, rel, dv_rel))
    ok1 = ok1 and rel < 1e-10 and dv_rel < 1e-12
# 恒真对照用轻档：漏项根 pi/2 与真根相距远，v 读数应显著偏离 v_max。
# 重档真根趋 pi/2，该对照在重档无区分力，故只在 m=0.1 上判。
m_ctrl = 0.1
vmax_ctrl = (np.sqrt(m_ctrl ** 2 + 4.0) - m_ctrl) / 2.0
ctrl_rel = abs(v1(np.pi / 2.0, m_ctrl) - vmax_ctrl) / vmax_ctrl
ok1 = ok1 and ctrl_rel > 0.05
record("T1", ok1, "变号点 m=0.1/1/10: %.6f/%.6f/%.6f 与解析相对差 %.1e/%.1e/%.1e；"
       "v(k*) 与 v_max 相对差 %.1e/%.1e/%.1e；漏项对照偏离 %.1f%%（轻档）"
       % (detail1[0][1], detail1[1][1], detail1[2][1],
          detail1[0][3], detail1[1][3], detail1[2][3],
          detail1[0][4], detail1[1][4], detail1[2][4], 100 * ctrl_rel))

# ---------------- T2 切线发散标度 ----------------
m2 = 1.0
ks2 = kstar_analytic(m2)
eps = np.array([1e-3, 1e-4, 1e-5])
Mtan_eps = np.array([Mtan1(ks2 + e, m2) for e in eps])
slope2 = np.polyfit(np.log(eps), np.log(np.abs(Mtan_eps)), 1)[0]
Msec_star = Msec1(ks2, m2)
Msec_near = Msec1(ks2 + 1e-5, m2)
rel_sec = abs(Msec_near - Msec_star) / Msec_star
ok2 = abs(slope2 + 1.0) < 0.05 and rel_sec < 1e-3
record("T2", ok2, "切线 log-log 斜率 %.4f（预言 -1）；割线在 k_*=%.4f 处 %.4f，邻近相对变 %.1e（有限）"
       % (slope2, ks2, Msec_star, rel_sec))

# ---------------- T3 三维割线精确性 ----------------
m3 = 1.0
k0 = np.array([0.3, 0.5, 0.7])
v0 = v3(k0, m3)
M = Msec_tensor(k0, m3, nt=1200)
res_sec = np.linalg.norm(M @ v0 - k0) / np.linalg.norm(k0)
asym = np.linalg.norm(M - M.T) / np.linalg.norm(M)
Mtan_mat = np.linalg.inv(Hmat(k0, m3))
res_tan = np.linalg.norm(Mtan_mat @ v0 - k0) / np.linalg.norm(k0)
ok3 = res_sec < 1e-9 and asym < 1e-9 and res_tan > 1e-2
record("T3", ok3, "M v = k 残差 %.2e、对称性 %.2e；切线冒充残差 %.3f（应有 O(1) 偏离）"
       % (res_sec, asym, res_tan))

# ---------------- T4 非对角分量与缩放 ----------------
ok4 = True
detail4 = []
for s in [1.0, 0.1, 0.01]:
    Ms = Msec_tensor(s * k0, m3, nt=200)
    r = abs(Ms[0, 1]) / abs(Ms[0, 0])
    detail4.append((s, r, Ms))
slope4 = np.polyfit(np.log([d[0] for d in detail4]), np.log([d[1] for d in detail4]), 1)[0]
ok4 = abs(slope4 - 2.0) < 0.05 and detail4[0][1] > 0.01
record("T4", ok4, "非对角/对角比 s=1/0.1/0.01: %.4f/%.2e/%.2e，log-log 斜率 %.3f（预言 2）"
       % (detail4[0][1], detail4[1][1], detail4[2][1], slope4))

# ---------------- T5 两质量异号 ----------------
m5, k5 = 1.0, 2.0
kv5 = np.array([k5, 0.0, 0.0])
H5 = Hmat(kv5, m5)
Mtan5 = 1.0 / H5[0, 0]
Msec5 = k5 / v3(kv5, m5)[0]
ok5 = Mtan5 < 0.0 < Msec5
record("T5", ok5, "沿[100] m=1, k=2（越过 k_*=%.3f）: 切线 %.3f（负）、割线 %.3f（正）"
       % (kstar_analytic(m5), Mtan5, Msec5))

# ---------------- T6 低速退化 ----------------
ok6 = True
detail6 = []
nhat = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
for s in [0.02, 0.01, 0.005]:
    Ms = Msec_tensor(s * nhat, m3, nt=200)
    Mt = np.linalg.inv(Hmat(s * nhat, m3))
    d1 = np.linalg.norm(Ms - m3 * np.eye(3))
    d2 = np.linalg.norm(Ms - Mt)
    detail6.append((s, d1, d2))
slope6a = np.polyfit(np.log([d[0] for d in detail6]), np.log([d[1] for d in detail6]), 1)[0]
slope6b = np.polyfit(np.log([d[0] for d in detail6]), np.log([d[2] for d in detail6]), 1)[0]
ok6 = abs(slope6a - 2.0) < 0.1 and abs(slope6b - 2.0) < 0.1
record("T6", ok6, "低速退化斜率 ||M-mI|| %.3f、||M-M_tan|| %.3f（均预言 2）"
       % (slope6a, slope6b))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)

print("\n[T3/T4/T5 矩阵明细]")
np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("k0=(0.3,0.5,0.7), m=1: M_sec =")
print(M)
print("切线 H^-1 =")
print(Mtan_mat)
print("T5: H_xx=%.4f, H^-1_xx=%.4f" % (H5[0, 0], Mtan5))
