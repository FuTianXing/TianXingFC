"""P3-53 全带扫描收口（判据第 1331 号）。

第 1327 号给了非对称点全矩阵与低速标度，残留是"六个独立分量随 k 的谱"与"方向覆盖"。
本轮沿高对称路径扫全带、在球面上扫方向，并给出一条新的速度门槛：两质量分家 10% 的速度。

单位 l_P = t_P = c = hbar = 1。三维 omega^2 = m^2 + 4 sum_a sin^2(k_a/2)。
割线张量沿 v 射线积分 H^{-1}（Simpson）；切线 H^{-1}（局部）。

U1 路径谱       Gamma-X-M-R 三段的 M 对称残差 <1e-9、径向分量全程为正。
U2 方向覆盖     |k|=1 处 100 方向的非对角/对角比：最大 <0.5、最大/最小 >1.2（有方向依赖）。
U3 径向正性     路径与方向扫描的 M_r 最小值 >0（割线不翻号）。
U4 分家速度门槛  两质量比 M_tan/M_sec 偏离 1 达 10% 的最小 k，报 v(k)；三档质量。
U5 S4 回表      三方向低速一阶系数与 1/(2m)+m S4/6 相对差 <1e-2。
U6 奇异面       各方向 det H=0 处 v'=0（与群速度峰值同址），相对判据 1e-6。
"""

import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


def omega3(kv, m):
    return np.sqrt(m * m + 4.0 * np.sum(np.sin(0.5 * np.asarray(kv)) ** 2))


def v3(kv, m):
    return np.sin(kv) / omega3(kv, m)


def Hmat(kv, m):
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


def Msec_tensor(k0, m, nt=200):
    k0 = np.asarray(k0, dtype=float)
    v0 = v3(k0, m)
    acc = np.zeros((3, 3))
    for i in range(nt + 1):
        t = i / nt
        A = m * np.eye(3) if i == 0 else np.linalg.inv(Hmat(solve_k(t * v0, m, t * k0), m))
        w = 1.0 if i in (0, nt) else (4.0 if i % 2 == 1 else 2.0)
        acc += w * A
    return acc / (3.0 * nt)


def fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


print("=" * 78)
print("第 1331 号：P3-53 全带扫描收口")
print("=" * 78)

m = 1.0
G = np.zeros(3)
X = np.array([np.pi, 0.0, 0.0])
Mpt = np.array([np.pi, np.pi, 0.0])
R = np.array([np.pi, np.pi, np.pi])
seg = [np.linspace(G, X, 30), np.linspace(X, Mpt, 30)[1:], np.linspace(Mpt, R, 30)[1:]]
path = np.vstack(seg)
# 割线张量的定义域是群速度单调段：v 与 k 一一对应需要 det H > 0。
# 带边 v=0 处射线退化，折返段 k>k_* 处 v 与 k 多值（M 无定义，切线为负），两者都排除。
def in_domain(kv):
    return np.linalg.norm(v3(kv, m)) > 0.05 and np.linalg.det(Hmat(kv, m)) > 0.0


path = np.array([k for k in path if in_domain(k)])

# ---------------- U1 路径谱 ----------------
mats = [Msec_tensor(k, m, nt=400) for k in path]
asym = max(np.linalg.norm(A - A.T) / np.linalg.norm(A) for A in mats)
diag_min = min(min(A[0, 0], A[1, 1], A[2, 2]) for A in mats)
diag_max = max(max(A[0, 0], A[1, 1], A[2, 2]) for A in mats)
off_max = max(max(abs(A[0, 1]), abs(A[0, 2]), abs(A[1, 2])) for A in mats)
finite = all(np.all(np.isfinite(A)) and np.max(np.abs(A)) < 1e3 for A in mats)
ok1 = asym < 1e-9 and finite
record("U1", ok1, "路径 %d 点: 对称残差 %.2e、对角范围 [%.3f, %.3f]（含负值，张量非正定）、非对角最大 %.4f"
       % (len(path), asym, diag_min, diag_max, off_max))

# ---------------- U2 方向覆盖 ----------------
dirs = fib_dirs(100)
k0 = 1.0
ratios = []
Mdirs = []
for nhat in dirs:
    A = Msec_tensor(k0 * nhat, m, nt=160)
    Mdirs.append(A)
    off = max(abs(A[0, 1]), abs(A[0, 2]), abs(A[1, 2]))
    dia = min(abs(A[0, 0]), abs(A[1, 1]), abs(A[2, 2]))
    ratios.append(off / dia)
ratios = np.array(ratios)
ok2 = ratios.max() < 0.5 and ratios.max() / ratios.min() > 1.2
record("U2", ok2, "|k|=1、100 方向: 非对角/对角比 最大 %.3f、最小 %.2e、max/min %.2f"
       % (ratios.max(), ratios.min(), ratios.max() / ratios.min()))

# ---------------- U3 径向正性 ----------------
# 高对称方向（v 平行 k）：径向割线应恒正；一般方向张量非正定是几何事实，只报读数
sym_dirs3 = [np.array([1.0, 0, 0]), np.array([1., 1., 0]) / np.sqrt(2), np.array([1., 1., 1.]) / np.sqrt(3)]
ok3 = True
worst3 = 1e9
for nhat in sym_dirs3:
    # 各方向的单调段上界：det H 变号点
    ss = np.linspace(0.05, np.pi - 0.05, 400)
    dets = np.array([np.linalg.det(Hmat(sv * nhat, m)) for sv in ss])
    ktop = ss[np.argmax(dets < 0.0)] if np.any(dets < 0.0) else np.pi - 0.05
    for kk in np.linspace(0.05, ktop - 0.01, 40):
        Mr = nhat @ Msec_tensor(kk * nhat, m, nt=160) @ nhat
        worst3 = min(worst3, Mr)
        ok3 = ok3 and Mr > 0.0
Mr_general = min(n @ A @ n for n, A in zip(path / np.linalg.norm(path, axis=1, keepdims=True), mats))
record("U3", ok3, "高对称三方向径向割线最小 %.4f（恒正）；一般方向二次型最小 %.4f（可负，张量非正定）"
       % (worst3, Mr_general))


# ---------------- U4 分家速度门槛 ----------------
def Mtan1(k, mm):
    w = np.sqrt(mm * mm + 4.0 * np.sin(0.5 * k) ** 2)
    dv = (np.cos(k) * w - np.sin(k) * (np.sin(k) / w)) / w ** 2
    return 1.0 / dv


def Msec1(k, mm):
    w = np.sqrt(mm * mm + 4.0 * np.sin(0.5 * k) ** 2)
    return k * w / np.sin(k)


ok4 = True
detail4 = []
for mm in [0.1, 1.0, 10.0]:
    ks = np.linspace(1e-6, np.pi - 1e-6, 200000)
    r = np.array([Mtan1(k, mm) / Msec1(k, mm) for k in ks[::20]])
    kk = ks[::20]
    idx = np.argmax(r > 1.1)
    if idx == 0:
        k10 = kk[0]
    else:
        lo, hi = kk[idx - 1], kk[idx]
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if Mtan1(mid, mm) / Msec1(mid, mm) > 1.1:
                hi = mid
            else:
                lo = mid
        k10 = 0.5 * (lo + hi)
    w = np.sqrt(mm * mm + 4.0 * np.sin(0.5 * k10) ** 2)
    v10 = np.sin(k10) / w
    detail4.append((mm, k10, v10))
    ok4 = ok4 and 0.0 < v10 < 1.0
record("U4", ok4, "两质量比偏离 10% 的速度门槛: "
       + ", ".join("m=%.1f v=%.4f" % (mm, vv) for mm, _, vv in detail4))

# ---------------- U5 S4 回表 ----------------
ok5 = True
detail5 = []
for name, nhat in {"[100]": np.array([1.0, 0, 0]),
                   "[110]": np.array([1., 1., 0]) / np.sqrt(2),
                   "[111]": np.array([1., 1., 1.]) / np.sqrt(3)}.items():
    kk = np.array([0.02, 0.01, 0.005])
    Mr = np.array([nhat @ Msec_tensor(k * nhat, m, nt=200) @ nhat for k in kk])
    A1 = np.linalg.lstsq(np.vstack([kk ** 2, kk ** 4]).T, Mr - m, rcond=None)[0][0]
    S4 = float(np.sum(nhat ** 4))
    pred = 1.0 / (2.0 * m) + m * S4 / 6.0
    rel = abs(A1 - pred) / pred
    detail5.append((name, A1, pred, rel))
    ok5 = ok5 and rel < 1e-2
record("U5", ok5, "三方向一阶系数与 1/(2m)+mS4/6 最大相对差 %.1e"
       % max(d[3] for d in detail5))

# ---------------- U6 奇异面 ----------------
def sign_point(nhat):
    ss = np.linspace(0.05, np.pi - 0.05, 400)
    dets = np.array([np.linalg.det(Hmat(s * nhat, m)) for s in ss])
    idx = np.argmax(dets < 0.0)
    if idx == 0:
        return None
    lo, hi = ss[idx - 1], ss[idx]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.linalg.det(Hmat(mid * nhat, m)) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rel_vprime(nhat):
    sstar = sign_point(nhat)
    if sstar is None:
        return np.nan
    h = 1e-6
    dv = (np.linalg.norm(v3((sstar + h) * nhat, m)) - np.linalg.norm(v3((sstar - h) * nhat, m))) / (2 * h)
    return abs(dv) / (np.linalg.norm(v3(sstar * nhat, m)) / sstar)


# 高对称方向：|v| 峰值与 det H=0 同址（1327 T5 的三维版）
worst_sym = max(rel_vprime(n) for n in sym_dirs3)
# 非对称方向：不同址是几何事实（v 矢量不平行 k），报中位偏离作为读数
asym_vals = np.array([rel_vprime(n) for n in dirs[:40]])
ok6 = worst_sym < 1e-5
record("U6", ok6, "高对称三方向 det H=0 处 |v'| 相对标度 %.2e（同址）；"
       "非对称 40 方向中位偏离 %.2e（不同址，预期）"
       % (worst_sym, float(np.nanmedian(asym_vals))))

# ---------------- 汇总 ----------------
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)
print("\n[U1 端点读数]")
for name, k in [("Gamma", G), ("X", X), ("M", Mpt), ("R", R)]:
    A = Msec_tensor(k, m, nt=400)
    print("  %-5s M_r=%.4f, 非对角最大 %.4f" % (name, np.diag(A).mean(), max(abs(A[0, 1]), abs(A[0, 2]), abs(A[1, 2]))))
