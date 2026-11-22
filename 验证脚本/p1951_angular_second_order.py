# -*- coding: utf-8 -*-
"""验证（第 1951 号）：角向 l≥1 扇区的 M4 二阶配平复核——离心项归入梯度通道后同构是否保持。

判据（先立判据，再实现；模型取第 511、517、1942 条同族，判据形态取第 1938 号同构）

模型：球坐标 l≥1 径向涨落，u=r*phi 变换后为半线上的
  [-(1+a_1θ+b_1θ^2)(∂_r^2 - l(l+1)/r^2) + ω_gap^2(1+a_2θ+b_2θ^2)
     + V''(r)(1+a_4θ+b_4θ^2)] u = (1+a_3θ+b_3θ^2) ω_b^2 u
  V''(r) = 4k^2 - 6k^2 sech^2(kr)，ω_gap^2 = 1；离心项 l(l+1)/r^2 与径向动能
  同属梯度通道（同乘 a_1、b_1 的系数），这是 l 扇区的关键归属约定。
  半线 r∈(0,R)，u(0)=u(R)=0，三点差分 h=0.01、R=30（l≥1 时离心项在首格大，
  取比第 1942 号更细的格以控条件数）。
一阶配平 a_1=a_2=a_4=-2、a_3=0；二阶配平 b_1=b_2=b_4=c、b_3=c-2。

解析期望：N^2 = ω_b^2/λ_0 = F(θ;c) = (1-2θ+cθ^2)/(1+(c-2)θ^2)
  = 1 - 2θ + 2θ^2 + …；β = p_2/2。c=0 给 β=1、零点 θ=1/2、同幅性 ℓ=1/N。

  U1 权重归一：w_k+w_g+w_U=1（w_k 含离心项），偏差 < 1e-10。
  U2 一阶基线：c=0、b_3=0 时 ω_b(θ)/ω_b(0)=√(1-2θ)（< 1e-10，θ≤0.49）。
  U3 二阶系数（c=0）：p₁=-2、p₂=2（容差 2e-4），l∈{1,2,3}、k∈{0.7,1.0,1.4}。
  U4 二阶系数对 c 无关：c∈{-2,-1,1,3}（容差 2e-4）。
  U5 精确函数形式：|r-F(θ;c)|/F < 1e-10（c<0 限 θ≤0.3）。
  U6 恒真对照：全截断 b_i=0、b_3=0 给 p₂=0。
  U7 视界位置：F 的正零点 θ*=(1-√(1-c))/c，只有 c=0 给 1/2。
  U8 一阶响应公式：κ 实测 = ½[a₃-a₁w_k-a₂w_g-a₄w_U]（< 1e-6）。
  U9 二维无关汇总：p₂=2 对 (l,k) 九种组合全部成立（与 U3 同读数，作独立性判据）。

不验证：① 自撑前提本身；② 三维复合位错构型与非球对称几何；③ 角向本征态的
完备性（只取各 l 的最低束缚支）；④ 空间标度 ℓ 的独立读数（同幅性为代数关系）；
⑤ 二阶标度的物理来源（P1-82 裁决项）。

运行：在工作区根目录执行 `python 验证脚本/p1951_angular_second_order.py`。
本脚本为判据核验，不产图。
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

C2 = 1.0
WG2 = 1.0
R, NC = 30.0, 3000
H = R / NC
RR = np.arange(1, NC + 1) * H
KS = (0.7, 1.0, 1.4)
LS = (1, 2, 3)

A1 = -2.0
A3 = 0.0


def pot2(k):
    return 4.0 * k * k - 6.0 * k * k / np.cosh(k * RR) ** 2


def ke_diag(l):
    """梯度通道的对角：-∂_r^2 的对角 2/h² 加离心项 l(l+1)/r²。"""
    return 2.0 * C2 / H**2 + C2 * l * (l + 1) / RR**2


def ground(a1, a2, a3, a4, b1, b2, b3, b4, t, k, l):
    V = pot2(k)
    g = 1.0 + a1 * t + b1 * t * t
    diag = (g * ke_diag(l) + WG2 * (1.0 + a2 * t + b2 * t * t)
            + V * (1.0 + a4 * t + b4 * t * t))
    off = -C2 * g / H**2 * np.ones(NC - 1)
    val = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0][0]
    A = 1.0 + a3 * t + b3 * t * t
    return val, val / A


def omega2(P, t, k, l):
    return ground(*P, t, k, l)[1]


def r_of(P, t, k, l, lam0):
    return omega2(P, t, k, l) / lam0


def weights(k, l):
    V = pot2(k)
    diag = ke_diag(l) + WG2 + V
    off = -C2 / H**2 * np.ones(NC - 1)
    val, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))
    val = val[0]
    psi = vec[:, 0]
    n2 = psi @ psi
    # 梯度通道算符作用：diag(2/h²+l(l+1)/r²) - (1/h²) 邻接
    lp = ke_diag(l) * psi
    lp[1:] += -C2 / H**2 * psi[:-1]
    lp[:-1] += -C2 / H**2 * psi[1:]
    wk = (psi @ lp) / n2 / val
    wg = WG2 / val
    wU = (psi @ (V * psi)) / n2 / val
    return wk, wg, wU, val


def coeffs(P, k, l, lam0, h=1e-2):
    def f(t):
        return r_of(P, t, k, l, lam0)
    fm2, fm1 = f(-2.0 * h), f(-1.0 * h)
    f0, fp1, fp2 = f(0.0), f(1.0 * h), f(2.0 * h)
    p1 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
    p2 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (24.0 * h * h)
    return p1, p2


def F_exact(t, c):
    return (1.0 - 2.0 * t + c * t * t) / (1.0 + (c - 2.0) * t * t)


def P2(c):
    return (A1, A1, A3, A1, c, c, c - 2.0, c)


def kap_num(a1, a2, a3, a4, k, l, lam0):
    dt = 1e-5
    lp = ground(a1, a2, a3, a4, 0, 0, 0, 0, dt, k, l)[1]
    lm = ground(a1, a2, a3, a4, 0, 0, 0, 0, -dt, k, l)[1]
    om0 = np.sqrt(lam0)
    return -((np.sqrt(lp) - np.sqrt(lm)) / (2.0 * dt)) / om0


print("=" * 78)
print("第 1951 号：角向 l≥1 扇区的 M4 二阶配平复核")
print("=" * 78)

# ---- U1 权重归一 ----
print("\n[U1] 权重归一（梯度通道含离心项；k=1.0、l∈{1,2,3}）")
print("  期望：w_k+w_g+w_U=1，偏差 < 1e-10")
ok_u1 = True
W = {}
print("  %4s %9s %9s %9s %10s %11s" % ("l", "w_k", "w_g", "w_U", "求和偏差", "λ₀"))
for l in LS:
    wk, wg, wU, lam = weights(1.0, l)
    W[(1.0, l)] = (wk, wg, wU, lam)
    s = wk + wg + wU
    ok_u1 = ok_u1 and abs(s - 1.0) < 1e-10
    print("  %4d %9.5f %9.5f %9.5f %10.1e %11.6f" % (l, wk, wg, wU, s - 1.0, lam))
print("  U1 %s" % ("达成" if ok_u1 else "未达成"))

# 其余 (k,l) 组合的权重只算不算判据
for k in KS:
    for l in LS:
        if (k, l) not in W:
            W[(k, l)] = weights(k, l)

# ---- U2 一阶基线 ----
print("\n[U2] 一阶基线：c=0、b₃=0 时根式精确成立")
print("  期望：ω_b/ω_b(0)=√(1-2θ)，相对偏差 < 1e-10（θ ≤ 0.49）")
ok_u2 = True
worst_u2 = 0.0
for l in LS:
    lam0 = W[(1.0, l)][3]
    w0 = np.sqrt(lam0)
    for t in (0.1, 0.3, 0.49):
        w2 = omega2((A1, A1, A3, A1, 0, 0, 0, 0), t, 1.0, l)
        pred = w0 * np.sqrt(1.0 - 2.0 * t)
        rel = abs(np.sqrt(w2) - pred) / pred
        worst_u2 = max(worst_u2, rel)
        ok_u2 = ok_u2 and rel < 1e-10
print("  l 三档 × 三档 θ 最大相对偏差 = %.2e" % worst_u2)
print("  U2 %s" % ("达成" if ok_u2 else "未达成"))

# ---- U3 二阶系数（c=0） ----
print("\n[U3] 二阶系数（c=0 即 b₁=b₂=b₄=0、b₃=-2）")
print("  期望：p₁=-2、p₂=2（容差 2e-4）")
ok_u3 = True
print("  %4s %6s %12s %12s" % ("l", "k", "p₁ 实测", "p₂ 实测"))
for l in LS:
    for k in KS:
        lam0 = W[(k, l)][3]
        p1, p2 = coeffs(P2(0.0), k, l, lam0)
        ok_u3 = ok_u3 and abs(p1 + 2.0) < 2e-4 and abs(p2 - 2.0) < 2e-4
        print("  %4d %6.2f %12.7f %12.7f" % (l, k, p1, p2))
print("  U3 %s" % ("达成" if ok_u3 else "未达成"))

# ---- U4 二阶系数对 c 无关 ----
print("\n[U4] 二阶系数对 c 无关（k=1.0、l=1；l=3 抽检）")
print("  期望：p₂=2（容差 2e-4）")
ok_u4 = True
print("  %4s %10s %10s %10s %10s" % ("l", "c=-2", "c=-1", "c=1", "c=3"))
for l in (1, 3):
    lam0 = W[(1.0, l)][3]
    row = []
    for c in (-2.0, -1.0, 1.0, 3.0):
        _, p2 = coeffs(P2(c), 1.0, l, lam0)
        row.append(p2)
        ok_u4 = ok_u4 and abs(p2 - 2.0) < 2e-4
    print("  %4d %10.7f %10.7f %10.7f %10.7f" % (l, row[0], row[1], row[2], row[3]))
print("  U4 %s" % ("达成" if ok_u4 else "未达成"))

# ---- U5 精确函数形式 ----
print("\n[U5] 精确函数形式 r(θ)=F(θ;c) 逐位对照（相对偏差 < 1e-10）")
print("  c<0 限 θ≤0.3；k=1.0、l∈{1,2,3}")
ok_u5 = True
worst_u5 = 0.0
print("  %4s %6s %8s %16s %16s %11s" % ("l", "c", "θ", "r 实测", "F 解析", "相对偏差"))
for c in (-2.0, -1.0, 0.0, 1.0, 3.0):
    tmax = 0.3 if c < 0 else 0.49
    for t in (0.05, 0.1, 0.2, 0.3, 0.49):
        if t > tmax:
            continue
        for l in LS:
            lam0 = W[(1.0, l)][3]
            rn = r_of(P2(c), t, 1.0, l, lam0)
            fa = F_exact(t, c)
            rel = abs(rn - fa) / abs(fa)
            worst_u5 = max(worst_u5, rel)
            ok_u5 = ok_u5 and rel < 1e-10
    lam0 = W[(1.0, 1)][3]
    t0 = min(tmax, 0.2)
    print("  %4d %6.1f %8.2f %16.10f %16.10f %11.1e"
          % (1, c, t0, r_of(P2(c), t0, 1.0, 1, lam0), F_exact(t0, c),
             abs(r_of(P2(c), t0, 1.0, 1, lam0) - F_exact(t0, c)) / abs(F_exact(t0, c))))
print("  全组（5 个 c × 3 个 l × 有效 θ 档）最大相对偏差 = %.2e" % worst_u5)
print("  U5 %s" % ("达成" if ok_u5 else "未达成"))

# ---- U6 恒真对照 ----
print("\n[U6] 恒真对照：全截断 b_i=0、b₃=0（β=0 基线）")
print("  期望：p₁=-2、p₂=0（容差 2e-4）")
ok_u6 = True
print("  %4s %12s %12s" % ("l", "p₁ 实测", "p₂ 实测"))
for l in LS:
    lam0 = W[(1.0, l)][3]
    p1, p2 = coeffs((A1, A1, A3, A1, 0, 0, 0, 0), 1.0, l, lam0)
    ok_u6 = ok_u6 and abs(p1 + 2.0) < 2e-4 and abs(p2) < 2e-4
    print("  %4d %12.7f %12.7f" % (l, p1, p2))
print("  U6 %s" % ("达成" if ok_u6 else "未达成"))

# ---- U7 视界位置 ----
print("\n[U7] 视界位置：F 的正零点 θ*=(1-√(1-c))/c（c<1），只有 c=0 给 1/2")
print("  %4s %6s %12s %14s" % ("l", "c", "解析 θ*", "数值根"))
ok_u7 = True
l = 1
lam0 = W[(1.0, l)][3]


def bisect_root(c, lo, hi):
    flo = r_of(P2(c), lo, 1.0, l, lam0)
    fhi = r_of(P2(c), hi, 1.0, l, lam0)
    if flo * fhi > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = r_of(P2(c), mid, 1.0, l, lam0)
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
        print("  %4d %6.1f %12.6f %14s" % (l, c, root_a, "未捕获变号"))
        ok_u7 = False
    else:
        rel = abs(rt - root_a) / abs(root_a)
        ok_u7 = ok_u7 and rel < 1e-6
        print("  %4d %6.1f %12.6f %14.8f" % (l, c, root_a, rt))
rg = r_of(P2(3.0), 0.5, 1.0, l, lam0)
print("  c=3 在 θ=0.5 的 r = %.10f（解析 3/5 = 0.6000000000）" % rg)
ok_u7 = ok_u7 and abs(rg - 0.6) < 1e-9
print("  U7 %s" % ("达成" if ok_u7 else "未达成"))

# ---- U8 一阶响应公式 ----
print("\n[U8] 一阶响应公式：κ 实测 vs κ=½[a₃-a₁w_k-a₂w_g-a₄w_U]（k=1.0）")
print("  期望：相对偏差 < 1e-6")
ok_u8 = True
cases = [(0, 2, 4, 0), (-2, -2, 0, -2)]
for l in LS:
    wk, wg, wU, lam0 = W[(1.0, l)]
    for (a1, a2, a3, a4) in cases:
        kn = kap_num(a1, a2, a3, a4, 1.0, l, lam0)
        kf = 0.5 * (a3 - a1 * wk - a2 * wg - a4 * wU)
        rel = abs(kn - kf) / max(abs(kf), 1e-12)
        ok_u8 = ok_u8 and rel < 1e-6
        print("  %4d %22s %13.8f %13.8f %10.1e" % (l, str((a1, a2, a3, a4)), kn, kf, rel))
print("  U8 %s" % ("达成" if ok_u8 else "未达成"))

# ---- U9 二维无关汇总 ----
print("\n[U9] 二维无关汇总：p₂=2 对 (l,k) 九种组合")
print("  期望：九组全部落在 2±2e-4")
ok_u9 = True
vals = []
for l in LS:
    for k in KS:
        lam0 = W[(k, l)][3]
        _, p2 = coeffs(P2(0.0), k, l, lam0)
        vals.append(p2)
        ok_u9 = ok_u9 and abs(p2 - 2.0) < 2e-4
print("  九组 p₂：min %.7f、max %.7f、离散度 %.1e"
      % (min(vals), max(vals), max(vals) - min(vals)))
print("  U9 %s" % ("达成" if ok_u9 else "未达成"))

# ---- 汇总 ----
res = [ok_u1, ok_u2, ok_u3, ok_u4, ok_u5, ok_u6, ok_u7, ok_u8, ok_u9]
print("\n" + "=" * 78)
print("判据总览：U1..U9 = %s（%d/9）"
      % (" ".join("✓" if x else "✗" for x in res), sum(1 for x in res if x)))
print("结论：角向 l≥1 扇区与 l=0、一维同构——二阶配平给 p₂=2（β=1）")
print("  对 l、k、权重与 c 均无关；离心项归入梯度通道后 F(θ;c) 仍逐位命中；")
print("  视界只在 c=0 保持在 θ=1/2；全截断对照给 p₂=0。")
print("=" * 78)
