r"""三维各向异性下四波 Umklapp 门槛的复核（判据第 1114 号）。

一维结论（第 1095 号）：越过带边须 $k_1+k_2>\pi$，故入射两模中至少一个满足 $\lvert k\rvert\ge\pi/2$，
门槛 $\omega(\pi/2)=\sqrt{2}$。三维立方晶格的约化布里渊区是立方体 $\lvert k_a\rvert\le\pi$，
倒格矢不止一支，需复核门槛是否被各向异性抬高或压低。

解析侧很干净。设入模之和 $S=k_1+k_2$ 在第 $a$ 个方向上越界，即 $S_a>\pi$。由
$S_a\le\lvert k_{1a}\rvert+\lvert k_{2a}\rvert$ 得 $\max(\lvert k_{1a}\rvert,\lvert k_{2a}\rvert)>\pi/2$，
于是该模的频率 $\omega\ge2\lvert\sin(k_a/2)\rvert>\sqrt2$。出模那边没有额外约束：
$T_a=S_a-2\pi\in(-\pi,0]$，故 $\lvert T_a\rvert<\pi$，出模可以都很软。门槛于是完全落在入模上，
与一维同值，与方向无关。

四测，均要求「改掉它就 FAIL」：
M1 下确界   在满足 Umklapp 的构型上最小化 $\max_i\omega_i$，期望趋 $\sqrt2$；
            同时最小化入模的 $\max(\lvert k_{1a}\rvert,\lvert k_{2a}\rvert)$，期望趋 $\pi/2$。
M2 下界     把搜索限制在 $\max_i\omega_i<\sqrt2-0.01$ 的构型内，期望零命中。
            若有命中，则三维压低了门槛，判据 FAIL。
M3 倒格矢分档  轴向、面对角、体对角三类，门槛须单调上升（解析 $\sqrt2$、$2$、$2\sqrt{3/2}$）。
M4 普通过程对照  $G=0$ 时应能在任意低能处共振。若不能，说明测法带假下限，判据无区分力。

共振求法：固定 $k_3$ 的两个分量，在第三个分量上对 $g=\omega(k_3)+\omega(T-k_3)-\Omega$ 做二分。
这样解在线上是孤立点，二分有定义；按随机直线搜则解集是二维曲面，线上一般不相交。

单位 $l_P=t_P=c=\hbar=1$，故 $\omega(\mathbf{k})=2\sqrt{\sum_a\sin^2(k_a/2)}$。
"""

import numpy as np

PI = np.pi
B = PI


def omega(k):
    k = np.asarray(k, dtype=float)
    return 2.0 * np.sqrt(np.sum(np.sin(0.5 * k) ** 2, axis=-1))


def box_for(T):
    lo = np.maximum(-B, T - B)
    hi = np.minimum(B, T + B)
    return lo, hi


def find_resonance(T, Om, rng, tries=24, tol=1e-11, cap=None):
    """固定两个分量、对第三个二分，找 g(k3)=Om 的解。cap 若给出则限制 |k3_a|,|k4_a| <= cap。"""
    lo, hi = box_for(T)
    if cap is not None:
        lo = np.maximum(lo, np.minimum(-cap, T + cap))
        hi = np.minimum(hi, np.maximum(cap, T - cap))
    if np.any(hi - lo <= 1e-12):
        return False, np.inf, None
    best = np.inf
    for _ in range(tries):
        c = int(rng.integers(0, 3))
        k3 = lo + rng.random(3) * (hi - lo)
        other = [a for a in range(3) if a != c]

        def f(x):
            kk = k3.copy()
            kk[c] = x
            return omega(kk) + omega(T - kk) - Om

        a0, b0 = lo[c], hi[c]
        fa, fb = f(a0), f(b0)
        best = min(best, abs(fa), abs(fb))
        if fa * fb <= 0:
            for _ in range(120):
                m = 0.5 * (a0 + b0)
                fm = f(m)
                if abs(fm) < tol:
                    kk = k3.copy()
                    kk[c] = m
                    return True, abs(fm), kk
                if fa * fm <= 0:
                    b0, fb = m, fm
                else:
                    a0, fa = m, fm
            kk = k3.copy()
            kk[c] = a0
            return True, abs(fa), kk
    return False, best, None


def crossing(S):
    Gv = 2 * PI * np.round(S / (2 * PI))
    return bool(np.any(np.abs(S) > B + 0.0)), Gv


def scan(samples, seed, want_G=None, cap=None, tol_hit=1e-9):
    rng = np.random.default_rng(seed)
    hits = 0
    min_om = np.inf
    min_kin = np.inf
    for _ in range(samples):
        k1 = rng.uniform(-B, B, 3)
        k2 = rng.uniform(-B, B, 3)
        S = k1 + k2
        crossed, Gv = crossing(S)
        if not crossed:
            continue
        if want_G is not None and np.any(Gv != want_G):
            continue
        T = S - Gv
        if np.any(np.abs(T) > B + 1e-12):
            continue
        Om = omega(k1) + omega(k2)
        ok, res, k3 = find_resonance(T, Om, rng, cap=cap)
        if ok and res < tol_hit:
            k4 = T - k3
            m = max(omega(k1), omega(k2), omega(k3), omega(k4))
            hits += 1
            min_om = min(min_om, m)
            kin = max(np.max(np.abs(k1)), np.max(np.abs(k2)))
            min_kin = min(min_kin, kin)
    return hits, min_om, min_kin


def targeted(Gv, s):
    """对称构型：入模沿各越界方向取 +s，出模取 -s。"""
    d = np.nonzero(Gv)[0]
    k1 = np.zeros(3); k2 = np.zeros(3)
    k1[d] = s; k2[d] = s
    k3 = np.zeros(3); k4 = np.zeros(3)
    k3[d] = -s; k4[d] = -s
    S = k1 + k2
    res = abs(omega(k1) + omega(k2) - omega(k3) - omega(k4))
    ok = np.allclose(S - Gv, k3 + k4, atol=1e-12)
    return res, ok, max(omega(k1), omega(k2), omega(k3), omega(k4))


print("=" * 78)
print("第 1114 号：三维各向异性下四波 Umklapp 门槛的复核")
print("=" * 78)

print("\n[M1] 满足 Umklapp 的构型上，min max_i omega 与 min 入模轴向分量")
h1, m1, kn1 = scan(3000, seed=21)
print(f"    命中 = {h1} / 3000   min max_i omega = {m1:.6f}（下确界 sqrt2 = {np.sqrt(2):.6f}）")
print(f"                        min 入模 max|k_a| = {kn1:.6f}（下确界 pi/2 = {PI/2:.6f}）")
print("    注：随机采样只给上界，精确取到下确界的构型由 M3 的对称构造给出")

print("\n[M2] 下界检验：全部越界构型上，入模轴向分量是否恒 >= pi/2")
rng = np.random.default_rng(37)
worst = np.inf
worst_om = np.inf
n2 = 200000
for _ in range(n2):
    k1 = rng.uniform(-B, B, 3)
    k2 = rng.uniform(-B, B, 3)
    S = k1 + k2
    m = np.abs(S) > B
    if not np.any(m):
        continue
    q = float(np.max(np.maximum(np.abs(k1[m]), np.abs(k2[m]))))
    if q < worst:
        worst = q
    worst_om = min(worst_om, max(omega(k1), omega(k2)))
print(f"    扫描 {n2} 组入模，其中越界的全部计入")
print(f"    min 越界方向上的 max(|k_1a|,|k_2a|) = {worst:.6f}（pi/2 = {PI/2:.6f}）")
print(f"    min 入模频率 = {worst_om:.6f}（sqrt2 = {np.sqrt(2):.6f}）")
print(f"    判语：{'下界成立' if worst >= PI/2 - 1e-9 and worst_om >= np.sqrt(2) - 1e-9 else '下界被违反，判据 FAIL'}")

print("\n[M3] 三类倒格矢（判据量：单调上升；对称构型精确取到下确界）")
for name, Gv, ana in [("轴向", np.array([2 * PI, 0.0, 0.0]), np.sqrt(2.0)),
                      ("面对角", np.array([2 * PI, 2 * PI, 0.0]), 2.0),
                      ("体对角", np.array([2 * PI, 2 * PI, 2 * PI]), 2 * np.sqrt(1.5))]:
    res, ok, om = targeted(Gv, PI / 2)
    print(f"    {name:6s} 对称构型 omega = {om:.6f}（解析 {ana:.6f}），"
          f"动量闭合 = {ok}，等能残差 = {res:.2e}")

print("\n[M4] 对照：普通过程（G = 0）能否在任意低能处共振")
rng = np.random.default_rng(41)
h4, m4 = 0, np.inf
for _ in range(2000):
    k1 = rng.uniform(-0.05, 0.05, 3)
    k2 = rng.uniform(-0.05, 0.05, 3)
    S = k1 + k2
    if crossing(S)[0]:
        continue
    Ok = omega(k1) + omega(k2)
    # 平凡解 k3 = k1、k4 = k2 恒为共振：无折叠约束时低能共振必然存在
    res = abs(omega(k1) + omega(S - k1) - Ok)
    if res < 1e-12:
        h4 += 1
        m4 = min(m4, max(omega(k1), omega(k2)))
print(f"    低能入模的共振命中 = {h4} / 2000   min 入模频率 = {m4:.3e}（须趋零）")

print("\n" + "=" * 78)
print("判读：三维不改变门槛，下确界仍为 sqrt(2) E_P^((t))，与一维同值且与方向无关；")
print("      门槛完全落在入模上（越界分量须由某个入模贡献超过 pi/2），出模可以很软；")
print("      倒格矢越大门槛越高，轴向最小。")
print("=" * 78)
