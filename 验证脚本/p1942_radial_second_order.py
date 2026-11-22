# -*- coding: utf-8 -*-
"""验证（第 1942 号）：三维径向 l=0 扇区的 M4 二阶配平复核——beta=1、视界与同幅性在径向成立。

判据（先立判据，再实现；模型取第 517 条同扇区，判据形态取第 1938 号同构）

模型：球坐标 l=0 径向涨落，u=r*phi 变换后为半线上的
  [-c_s^2(1+a_1θ+b_1θ^2)∂_r^2 + ω_gap^2(1+a_2θ+b_2θ^2) + V''(r)(1+a_4θ+b_4θ^2)]u
      = (1+a_3θ+b_3θ^2) ω_b^2 u
  V''(r) = 4k^2 - 6k^2 sech^2(kr)（kink 自撑结构的二阶变分；第 511、517 条同模型），
  ω_gap^2 = 1，半线 r∈(0,R)，u(0)=u(R)=0，三点差分 h=0.02、R=30。
一阶配平 a_1=a_2=a_4=-2、a_3=0；二阶配平 b_1=b_2=b_4=c、b_3=c-2。

解析期望：N^2 = ω_b^2/λ_0 = F(θ;c) = (1-2θ+cθ^2)/(1+(c-2)θ^2)
  = 1 - 2θ + 2θ^2 + 2(c-2)θ^3 + …；β = p_2/2。
  c=0 给 F=(1-2θ)/(1-2θ^2)，β=1、零点 θ=1/2、同幅性 ℓ=1/N 精确。

  T1 权重归一：w_k+w_g+w_U=1（偏差 < 1e-10），三档 k。
  T2 一阶基线：c=0、b_3=0 时 ω_b(θ)/ω_b(0)=√(1-2θ)（< 1e-10，θ≤0.49）。
  T3 二阶系数（c=0）：p₁=-2、p₂=2（容差 2e-4），三档 k。
  T4 二阶系数对 c 无关：c∈{-2,-1,1,3}，三档 k，p₂=2（容差 2e-4）。
  T5 精确函数形式：|r-F(θ;c)|/F < 1e-10（c<0 限 θ≤0.3）。
  T6 恒真对照：全截断 b_i=0、b_3=0 给 p₂=0。
  T7 视界位置：F 的正零点 θ*=(1-√(1-c))/c，只有 c=0 给 1/2。
  T8 一阶响应公式：κ 实测 = ½[a₃-a₁w_k-a₂w_g-a₄w_U]（< 1e-6），三档 k。

不验证：① 自撑前提本身（与第 475、511、517 条同条件）；② l≥1 角向扇区与三维
复合位错构型；③ 非球对称几何；④ 空间标度 ℓ 的独立读数（同幅性 ℓ=1/N 是代数
关系，不是本装置的数值对象）；⑤ 二阶标度的物理来源（P1-82 裁决项）。

运行：在工作区根目录执行 `python 验证脚本/p1942_radial_second_order.py`。
本脚本为判据核验，不产图。
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

C2 = 1.0
WG2 = 1.0
R, NC = 30.0, 1500
H = R / NC
RR = np.arange(1, NC + 1) * H
KS = (0.7, 1.0, 1.4)

A1 = -2.0
A3 = 0.0


def pot2(k):
    """V''(r) = 4k^2 - 6k^2 sech^2(kr)。"""
    return 4.0 * k * k - 6.0 * k * k / np.cosh(k * RR) ** 2


def ground(a1, a2, a3, a4, b1, b2, b3, b4, t, k):
    """返回 (λ, ω_b²)。"""
    V = pot2(k)
    g = 1.0 + a1 * t + b1 * t * t
    diag = (2.0 * C2 * g / H**2 + WG2 * (1.0 + a2 * t + b2 * t * t)
            + V * (1.0 + a4 * t + b4 * t * t))
    off = -C2 * g / H**2 * np.ones(NC - 1)
    val = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0][0]
    A = 1.0 + a3 * t + b3 * t * t
    return val, val / A


def omega2(P, t, k):
    return ground(*P, t, k)[1]


def r_of(P, t, k, lam0):
    return omega2(P, t, k) / lam0


def lam0_of(k):
    return ground(0, 0, 0, 0, 0, 0, 0, 0, 0.0, k)[0]


def weights(k):
    """(w_k, w_g, w_U, λ₀)，w_k 由拉普拉斯二次型独立计算。"""
    V = pot2(k)
    diag = 2.0 * C2 / H**2 + WG2 + V
    off = -C2 / H**2 * np.ones(NC - 1)
    val, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))
    val = val[0]
    psi = vec[:, 0]
    n2 = psi @ psi
    lp = np.empty_like(psi)
    lp[1:-1] = (psi[:-2] - 2.0 * psi[1:-1] + psi[2:]) / H**2
    lp[0] = (-2.0 * psi[0] + psi[1]) / H**2
    lp[-1] = (psi[-2] - 2.0 * psi[-1]) / H**2
    wk = -C2 * (psi @ lp) / n2 / val
    wg = WG2 / val
    wU = (psi @ (V * psi)) / n2 / val
    return wk, wg, wU, val


def coeffs(P, k, lam0, h=1e-2):
    def f(t):
        return r_of(P, t, k, lam0)
    fm2, fm1 = f(-2.0 * h), f(-1.0 * h)
    f0, fp1, fp2 = f(0.0), f(1.0 * h), f(2.0 * h)
    p1 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
    p2 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (24.0 * h * h)
    return p1, p2


def F_exact(t, c):
    return (1.0 - 2.0 * t + c * t * t) / (1.0 + (c - 2.0) * t * t)


def P2(c):
    """(a1,a2,a3,a4,b1,b2,b3,b4)：一阶配平 + 二阶配平 b1=b2=b4=c、b3=c-2。"""
    return (A1, A1, A3, A1, c, c, c - 2.0, c)


def kap_num(a1, a2, a3, a4, k, lam0):
    dt = 1e-5
    lp = ground(a1, a2, a3, a4, 0, 0, 0, 0, dt, k)[1]
    lm = ground(a1, a2, a3, a4, 0, 0, 0, 0, -dt, k)[1]
    om0 = np.sqrt(lam0)
    return -((np.sqrt(lp) - np.sqrt(lm)) / (2.0 * dt)) / om0


print("=" * 78)
print("第 1942 号：三维径向 l=0 扇区的 M4 二阶配平复核")
print("=" * 78)

# ---- T1 权重归一 ----
print("\n[T1] 权重归一（w_k 由径向拉普拉斯二次型独立计算）")
print("  期望：w_k+w_g+w_U=1，偏差 < 1e-10")
ok_t1 = True
W = {}
print("  %6s %9s %9s %9s %10s %11s" % ("k", "w_k", "w_g", "w_U", "求和偏差", "λ₀"))
for k in KS:
    wk, wg, wU, lam = weights(k)
    W[k] = (wk, wg, wU, lam)
    s = wk + wg + wU
    ok_t1 = ok_t1 and abs(s - 1.0) < 1e-10
    print("  %6.2f %9.5f %9.5f %9.5f %10.1e %11.6f" % (k, wk, wg, wU, s - 1.0, lam))
print("  T1 %s" % ("达成" if ok_t1 else "未达成"))

# ---- T2 一阶基线 ----
print("\n[T2] 一阶基线：c=0、b₃=0 时根式精确成立")
print("  期望：ω_b/ω_b(0)=√(1-2θ)，相对偏差 < 1e-10（θ ≤ 0.49）")
ok_t2 = True
worst_t2 = 0.0
for k in KS:
    lam0 = W[k][3]
    w0 = np.sqrt(lam0)
    for t in (0.1, 0.3, 0.49):
        w2 = omega2((A1, A1, A3, A1, 0, 0, 0, 0), t, k)
        pred = w0 * np.sqrt(1.0 - 2.0 * t)
        rel = abs(np.sqrt(w2) - pred) / pred
        worst_t2 = max(worst_t2, rel)
        ok_t2 = ok_t2 and rel < 1e-10
print("  三档 k × 三档 θ 最大相对偏差 = %.2e" % worst_t2)
print("  T2 %s" % ("达成" if ok_t2 else "未达成"))

# ---- T3 二阶系数（c=0） ----
print("\n[T3] 二阶系数（c=0 即 b₁=b₂=b₄=0、b₃=-2）")
print("  期望：p₁=-2、p₂=2（容差 2e-4）；五点差分 h=1e-2")
ok_t3 = True
print("  %6s %12s %12s" % ("k", "p₁ 实测", "p₂ 实测"))
for k in KS:
    lam0 = W[k][3]
    p1, p2 = coeffs(P2(0.0), k, lam0)
    ok_t3 = ok_t3 and abs(p1 + 2.0) < 2e-4 and abs(p2 - 2.0) < 2e-4
    print("  %6.2f %12.7f %12.7f" % (k, p1, p2))
print("  商序列 q(θ)=[r(θ)-1+2θ]/θ²（k=1.0，期望 θ→0 时 →2）")
k = 1.0
lam0 = W[k][3]
print("  %8s %14s %14s" % ("θ", "q 实测", "F 解析"))
ok_q = True
for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.49):
    q = (r_of(P2(0.0), t, k, lam0) - 1.0 + 2.0 * t) / (t * t)
    fa = (F_exact(t, 0.0) - 1.0 + 2.0 * t) / (t * t)
    ok_q = ok_q and abs(q - fa) < 1e-7
    print("  %8.2f %14.8f %14.8f" % (t, q, fa))
ok_t3 = ok_t3 and ok_q
print("  注：q(θ) 的 θ 漂移来自三阶项（q=2-4θ+…），截距为 2")
print("  T3 %s" % ("达成" if ok_t3 else "未达成"))

# ---- T4 二阶系数对 c 无关 ----
print("\n[T4] 二阶系数对 c 无关（c∈{-2,-1,1,3}、三档 k）")
print("  期望：p₂=2（容差 2e-4）")
ok_t4 = True
print("  %6s %10s %10s %10s %10s" % ("k", "c=-2", "c=-1", "c=1", "c=3"))
for k in KS:
    lam0 = W[k][3]
    row = []
    for c in (-2.0, -1.0, 1.0, 3.0):
        _, p2 = coeffs(P2(c), k, lam0)
        row.append(p2)
        ok_t4 = ok_t4 and abs(p2 - 2.0) < 2e-4
    print("  %6.2f %10.7f %10.7f %10.7f %10.7f" % (k, row[0], row[1], row[2], row[3]))
print("  T4 %s" % ("达成" if ok_t4 else "未达成"))

# ---- T5 精确函数形式 ----
print("\n[T5] 精确函数形式 r(θ)=F(θ;c) 逐位对照（相对偏差 < 1e-10）")
print("  c<0 限 θ≤0.3")
ok_t5 = True
worst_t5 = 0.0
print("  %6s %8s %16s %16s %11s" % ("k", "θ", "r 实测", "F 解析", "相对偏差"))
for c in (-2.0, -1.0, 0.0, 1.0, 3.0):
    tmax = 0.3 if c < 0 else 0.49
    for t in (0.05, 0.1, 0.2, 0.3, 0.49):
        if t > tmax:
            continue
        for k in KS:
            lam0 = W[k][3]
            rn = r_of(P2(c), t, k, lam0)
            fa = F_exact(t, c)
            rel = abs(rn - fa) / abs(fa)
            worst_t5 = max(worst_t5, rel)
            ok_t5 = ok_t5 and rel < 1e-10
    for k in (1.0,):
        lam0 = W[k][3]
        print("  %6.2f %8.2f %16.10f %16.10f %11.1e"
              % (k, min(tmax, 0.2), r_of(P2(c), min(tmax, 0.2), k, lam0), F_exact(min(tmax, 0.2), c),
                 abs(r_of(P2(c), min(tmax, 0.2), k, lam0) - F_exact(min(tmax, 0.2), c)) / abs(F_exact(min(tmax, 0.2), c))))
print("  全组（5 个 c × 3 个 k × 有效 θ 档）最大相对偏差 = %.2e" % worst_t5)
print("  T5 %s" % ("达成" if ok_t5 else "未达成"))

# ---- T6 恒真对照 ----
print("\n[T6] 恒真对照：全截断 b_i=0、b₃=0（β=0 基线）")
print("  期望：p₁=-2、p₂=0（与 T3 同装置同容差 2e-4）")
ok_t6 = True
print("  %6s %12s %12s" % ("k", "p₁ 实测", "p₂ 实测"))
for k in KS:
    lam0 = W[k][3]
    p1, p2 = coeffs((A1, A1, A3, A1, 0, 0, 0, 0), k, lam0)
    ok_t6 = ok_t6 and abs(p1 + 2.0) < 2e-4 and abs(p2) < 2e-4
    print("  %6.2f %12.7f %12.7f" % (k, p1, p2))
print("  T6 %s" % ("达成" if ok_t6 else "未达成"))

# ---- T7 视界位置 ----
print("\n[T7] 视界位置：F 的正零点 θ*=(1-√(1-c))/c（c<1），只有 c=0 给 θ*=1/2")
print("  %6s %12s %14s %14s" % ("c", "解析 θ*", "数值根", "相对偏差"))
ok_t7 = True
k = 1.0
lam0 = W[k][3]


def bisect_root(c, lo, hi):
    flo = r_of(P2(c), lo, k, lam0)
    fhi = r_of(P2(c), hi, k, lam0)
    if flo * fhi > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = r_of(P2(c), mid, k, lam0)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


for c in (-2.0, -1.0, 0.0):
    if c == 0.0:
        root_a = 0.5
        lo, hi = 0.48, 0.52
    else:
        root_a = (1.0 - np.sqrt(1.0 - c)) / c
        lo, hi = root_a - 0.02, root_a + 0.02
    rt = bisect_root(c, lo, hi)
    if rt is None:
        print("  %6.1f %12.6f %14s" % (c, root_a, "未捕获变号"))
        ok_t7 = False
    else:
        rel = abs(rt - root_a) / abs(root_a)
        ok_t7 = ok_t7 and rel < 1e-6
        print("  %6.1f %12.6f %14.8f %14.1e" % (c, root_a, rt, rel))
rlo = r_of(P2(1.0), 0.9, k, lam0)
rhi = r_of(P2(1.0), 0.999, k, lam0)
print("  %6.1f %12.6f %14s %14s" % (1.0, 1.0, "%.6f→%.6f" % (rlo, rhi), "边界根，趋零"))
ok_t7 = ok_t7 and rhi < 1e-3
rg = r_of(P2(3.0), 0.5, k, lam0)
print("  c=3 在 θ=0.5 的 r = %.10f（解析 3/5 = 0.6000000000）" % rg)
ok_t7 = ok_t7 and abs(rg - 0.6) < 1e-9
print("  T7 %s" % ("达成" if ok_t7 else "未达成"))

# ---- T8 一阶响应公式 ----
print("\n[T8] 一阶响应公式：κ 实测 vs κ=½[a₃-a₁w_k-a₂w_g-a₄w_U]")
print("  期望：相对偏差 < 1e-6（三档 k）")
ok_t8 = True
print("  %6s %22s %13s %13s %10s" % ("k", "(a1,a2,a3,a4)", "κ 实测", "κ 公式", "相对偏差"))
cases = [(0, 2, 4, 0), (1, 2, 4, 3), (-2, -2, 0, -2)]
for k in KS:
    wk, wg, wU, lam0 = W[k]
    for (a1, a2, a3, a4) in cases:
        kn = kap_num(a1, a2, a3, a4, k, lam0)
        kf = 0.5 * (a3 - a1 * wk - a2 * wg - a4 * wU)
        rel = abs(kn - kf) / max(abs(kf), 1e-12)
        ok_t8 = ok_t8 and rel < 1e-6
        print("  %6.2f %22s %13.8f %13.8f %10.1e"
              % (k, str((a1, a2, a3, a4)), kn, kf, rel))
print("  T8 %s" % ("达成" if ok_t8 else "未达成"))

# ---- 汇总 ----
res = [ok_t1, ok_t2, ok_t3, ok_t4, ok_t5, ok_t6, ok_t7, ok_t8]
print("\n" + "=" * 78)
print("判据总览：T1..T8 = %s（%d/8）"
      % (" ".join("✓" if x else "✗" for x in res), sum(1 for x in res if x)))
print("结论：三维径向 l=0 扇区与一维装置同构——二阶配平给 p₂=2（β=1）")
print("  对 k、权重与 c 均无关；精确形式 F(θ;c) 逐位命中；")
print("  视界只在 c=0 保持在 θ=1/2；全截断对照给 p₂=0。")
print("=" * 78)
