# -*- coding: utf-8 -*-
"""验证（第 1938 号）：M4 二阶配平的数值复核——beta=1 与权重无关，c=0 是唯一保视界的配平点。

判据（先立判据，再实现；取自《注记-M4的二阶配平：均匀标度延续到二阶给beta=1，
截断在一阶给beta=0（2026-11-23）》，本脚本独立复现其数值结论）

模型：一维正谱阱有效算符，各响应系数带二阶项
  [-c_s^2(1+a_1θ+b_1θ²)∂ₓ² + ω_gap²(1+a_2θ+b_2θ²) + (1+a_4θ+b_4θ²)U]ψ
      = (1+a_3θ+b_3θ²) ω_b² ψ
一阶配平取 a_1=a_2=a_4=-2、a_3=0（θ=1/2 视界钉定 a=-2，见 R8）；
二阶配平取 b_1=b_2=b_4=c、b_3=c-2。

解析期望（独立复现）：H(θ)=(1-2θ+cθ²)H_0、A(θ)=1+(c-2)θ²，故
  ω_b²(θ)/λ₀ = (1-2θ+cθ²)/(1+(c-2)θ²) ≡ F(θ;c)
  F = 1 - 2θ + 2θ² + 2(c-2)θ³ + c(c-2)²θ⁴ + …
  PPN：g₀₀=-N²，N²=ω_b²/λ₀，故 β = p₂/2；配平给 p₂=2 即 β=1，且对一切 c 成立。

  R1 权重归一：w_k+w_g+w_U=1（偏差 < 1e-10），五种阱形。
  R2 一阶基线：c=0、b₃=0 时 ω_b(θ)/ω_b(0)=√(1-2θ) 逐位命中（< 1e-10，θ≤0.49）。
  R3 二阶系数（c=0）：五阱实测 p₁=-2、p₂=2（容差 2e-4），并扫 θ 的商序列。
  R4 二阶系数对 c 无关：c∈{-2,-1,1,3}、五阱，p₂=2（容差 2e-4）。
  R5 精确函数形式：|r-F(θ;c)|/F < 1e-10（多 c、多阱、多 θ，c<0 限 θ≤0.3）。
  R6 三阶系数依赖 c：q₃(θ) 线性外推截距 = 2(c-2)（容差 0.05）。
  R7 恒真对照：全截断 b_i=0、b₃=0 时 p₂=0（β=0），与 R3 同装置同容差。
  R8 一阶分摊交叉：a=-1、a₃=1（仍 κ=1）给 p₂=2，但 N² 零点移到 θ=1；
     a=-2、a₃=0 给 p₂=0、零点 θ=1/2。β 与视界在一阶参数化里绑定。
  R9 视界位置：F 的正零点为 θ*=(1-√(1-c))/c（c<1），c=0 给 1/2；c≠0 移位或消失。

不验证：① 三维（本装置一维，第 517 条同型推广未做）；② 负谱阱；③ 「均匀标度
延续到二阶」这一模型假设本身（判据只核该假设的系数后果，不证假设）；
④ θ≥0.5 强场区（弱场射程边界）；⑤ 二阶标度的物理来源（P1-82 裁决项）。

运行时注意：阱边界势值决定算符动态范围。θ 接近 0.5 时 g=1-2θ 变号，算符不定，
c<0 的分式形式在 g 零点外无意义，故 c<0 的精确形式对照限 θ≤0.3。

更正记录（2026-11-23）：M4 二阶配平注记第二节写 H_1=a(H_0-λ₀)、H_2=c(H_0-λ₀)，
该写法使一阶修正 ⟨H_1⟩=a(λ₀-λ₀)=0，与 κ=1 矛盾；正确关系为 H_1=aH_0、H_2=cH_0
（λ₀ 平移不改本征态但改本征值）。注记的最终式子与本脚本一致，仅该中间表述需订正。

运行：在工作区根目录执行 `python 验证脚本/p1938_m4_second_order.py`。
本脚本为判据核验，不产图。
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

C2 = 1.0
WG2 = 1.0
L, N = 30.0, 4000
H = 2.0 * L / N
X = np.linspace(-L + H, L - H, N)

WELLS = {
    "harmonic  U=x^2/2": 0.5 * X**2,
    "quartic   U=x^4/4": X**4 / 4.0,
    "harmonic  0.3x^2":  0.3 * X**2,
    "x^2/2+x^4/8":       0.5 * X**2 + X**4 / 8.0,
    "x^2/2+0.02x^4":     0.5 * X**2 + 0.02 * X**4,
}


def ground(a1, a2, a3, a4, b1, b2, b3, b4, t, U):
    """返回 (λ, ω_b²)：算符最低本征值与除以本征侧因子后的读数。"""
    g = 1.0 + a1 * t + b1 * t * t
    diag = (2.0 * C2 * g / H**2 + WG2 * (1.0 + a2 * t + b2 * t * t)
            + (1.0 + a4 * t + b4 * t * t) * U)
    off = -C2 * g / H**2 * np.ones(N - 1)
    val = eigh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0][0]
    A = 1.0 + a3 * t + b3 * t * t
    return val, val / A


def omega2(P, t, U):
    return ground(*P, t, U)[1]


def r_of(P, t, U, lam0):
    return omega2(P, t, U) / lam0


def lam0_of(U):
    return ground(0, 0, 0, 0, 0, 0, 0, 0, 0.0, U)[0]


def weights(U):
    """独立计算 w_k：拉普拉斯二次型（不用归一恒等式反推）。"""
    diag = 2.0 * C2 / H**2 + WG2 + U
    off = -C2 / H**2 * np.ones(N - 1)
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
    wU = (psi @ (U * psi)) / n2 / val
    return wk, wg, wU, val


def coeffs(P, U, lam0, h=1e-2):
    """五点中心差分：p₁ = r'(0)、p₂ = r''(0)/2。"""
    def f(t):
        return r_of(P, t, U, lam0)
    fm2, fm1 = f(-2.0 * h), f(-1.0 * h)
    f0, fp1, fp2 = f(0.0), f(1.0 * h), f(2.0 * h)
    p1 = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
    p2 = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (24.0 * h * h)
    return p1, p2


def F_exact(t, c):
    return (1.0 - 2.0 * t + c * t * t) / (1.0 + (c - 2.0) * t * t)


def p2_of(t, c):
    """F 的二阶展开系数（解析，用作 R3/R4/R8 的期望值）。"""
    return 2.0


print("=" * 78)
print("第 1938 号：M4 二阶配平的数值复核")
print("=" * 78)

A1 = -2.0          # 一阶配平（视界钉定）
A3 = 0.0


def P2(c):
    """(a1,a2,a3,a4,b1,b2,b3,b4)：一阶配平 + 二阶配平 b1=b2=b4=c、b3=c-2。"""
    return (A1, A1, A3, A1, c, c, c - 2.0, c)


# ---- R1 权重归一 ----
print("\n[R1] 权重归一（w_k 由离散拉普拉斯二次型独立计算）")
print("  期望：w_k+w_g+w_U=1，偏差 < 1e-10")
ok_r1 = True
W = {}
print("  %-22s %9s %9s %9s %10s %11s" % ("阱形", "w_k", "w_g", "w_U", "求和偏差", "λ₀"))
for name, U in WELLS.items():
    wk, wg, wU, lam = weights(U)
    W[name] = (wk, wg, wU, lam)
    s = wk + wg + wU
    ok_r1 = ok_r1 and abs(s - 1.0) < 1e-10
    print("  %-22s %9.5f %9.5f %9.5f %10.1e %11.6f" % (name, wk, wg, wU, s - 1.0, lam))
print("  R1 %s" % ("达成" if ok_r1 else "未达成"))

# ---- R2 一阶基线 ----
print("\n[R2] 一阶基线：c=0、b₃=0 时根式精确成立")
print("  期望：ω_b/ω_b(0) = √(1-2θ)，相对偏差 < 1e-10（θ ≤ 0.49）")
ok_r2 = True
worst_r2 = 0.0
for name, U in WELLS.items():
    lam0 = W[name][3]
    w0 = np.sqrt(lam0)
    for t in (0.1, 0.3, 0.49):
        w2 = omega2((A1, A1, A3, A1, 0, 0, 0, 0), t, U)
        pred = w0 * np.sqrt(1.0 - 2.0 * t)
        rel = abs(np.sqrt(w2) - pred) / pred
        worst_r2 = max(worst_r2, rel)
        ok_r2 = ok_r2 and rel < 1e-10
print("  五阱 × 三档（θ=0.1、0.3、0.49）最大相对偏差 = %.2e" % worst_r2)
print("  R2 %s" % ("达成" if ok_r2 else "未达成"))

# ---- R3 二阶系数（c=0） ----
print("\n[R3] 二阶系数（c=0 即 b₁=b₂=b₄=0、b₃=-2）")
print("  期望：p₁=-2、p₂=2（容差 2e-4）；五点差分 h=1e-2")
ok_r3 = True
print("  %-22s %12s %12s" % ("阱形", "p₁ 实测", "p₂ 实测"))
for name, U in WELLS.items():
    lam0 = W[name][3]
    p1, p2 = coeffs(P2(0.0), U, lam0)
    ok_r3 = ok_r3 and abs(p1 + 2.0) < 2e-4 and abs(p2 - 2.0) < 2e-4
    print("  %-22s %12.7f %12.7f" % (name, p1, p2))
print("  商序列 q(θ)=[r(θ)-1+2θ]/θ²（谐振阱，期望 θ→0 时 →2）")
U = WELLS["harmonic  U=x^2/2"]
lam0 = W["harmonic  U=x^2/2"][3]
print("  %8s %14s %14s" % ("θ", "q 实测", "F 解析"))
ok_q = True
for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.45):
    q = (r_of(P2(0.0), t, U, lam0) - 1.0 + 2.0 * t) / (t * t)
    fa = (F_exact(t, 0.0) - 1.0 + 2.0 * t) / (t * t)
    ok_q = ok_q and abs(q - fa) < 1e-7
    print("  %8.2f %14.8f %14.8f" % (t, q, fa))
ok_r3 = ok_r3 and ok_q
print("  注：q(θ) 的 θ 漂移来自三阶项（q=2-4θ+…），截距为 2；未截断期望收在 2")
print("  R3 %s" % ("达成" if ok_r3 else "未达成"))

# ---- R4 二阶系数对 c 无关 ----
print("\n[R4] 二阶系数对 c 无关（c∈{-2,-1,1,3}、五阱）")
print("  期望：p₂=2（容差 2e-4）")
ok_r4 = True
print("  %-22s %10s %10s %10s %10s" % ("阱形", "c=-2", "c=-1", "c=1", "c=3"))
for name, U in WELLS.items():
    lam0 = W[name][3]
    row = []
    for c in (-2.0, -1.0, 1.0, 3.0):
        _, p2 = coeffs(P2(c), U, lam0)
        row.append(p2)
        ok_r4 = ok_r4 and abs(p2 - 2.0) < 2e-4
    print("  %-22s %10.7f %10.7f %10.7f %10.7f" % (name, row[0], row[1], row[2], row[3]))
print("  R4 %s" % ("达成" if ok_r4 else "未达成"))

# ---- R5 精确函数形式 ----
print("\n[R5] 精确函数形式 r(θ)=F(θ;c) 逐位对照（相对偏差 < 1e-10）")
print("  c<0 限 θ≤0.3（g=1-2θ+cθ² 的零点外算符不定）")
ok_r5 = True
worst = 0.0
print("  %-22s %8s %16s %16s %11s" % ("阱形", "θ", "r 实测", "F 解析", "相对偏差"))
for c in (-2.0, -1.0, 0.0, 1.0, 3.0):
    tmax = 0.3 if c < 0 else 0.45
    for t in (0.05, 0.1, 0.2, 0.3, 0.45):
        if t > tmax:
            continue
        for name, U in WELLS.items():
            lam0 = W[name][3]
            rn = r_of(P2(c), t, U, lam0)
            fa = F_exact(t, c)
            rel = abs(rn - fa) / abs(fa)
            worst = max(worst, rel)
            ok_r5 = ok_r5 and rel < 1e-10
        if t in (0.2, 0.45):
            print("  %-22s %8.2f %16.10f %16.10f %11.1e"
                  % ("harmonic", t, r_of(P2(c), t, WELLS["harmonic  U=x^2/2"], W["harmonic  U=x^2/2"][3]), F_exact(t, c),
                     abs(r_of(P2(c), t, WELLS["harmonic  U=x^2/2"], W["harmonic  U=x^2/2"][3]) - F_exact(t, c)) / abs(F_exact(t, c))))
print("  全组（5 个 c × 5 阱 × 有效 θ 档）最大相对偏差 = %.2e" % worst)
print("  R5 %s" % ("达成" if ok_r5 else "未达成"))

# ---- R6 三阶系数依赖 c ----
print("\n[R6] 三阶系数：q₃(θ)=[r-1-p₁θ-p₂θ²]/θ³ 的二次外推截距 = 2(c-2)")
print("  期望容差 0.05；p₁、p₂ 取 c 无关的解析值 -2、2")
ok_r6 = True
print("  %6s %10s %10s %12s" % ("c", "期望 p₃", "外推截距", "偏差"))
tg = np.array([0.005, 0.008, 0.012, 0.02, 0.03])
for c in (-2.0, 0.0, 1.0, 3.0):
    U = WELLS["harmonic  U=x^2/2"]
    lam0 = W["harmonic  U=x^2/2"][3]
    q3 = np.array([(r_of(P2(c), t, U, lam0) - 1.0 + 2.0 * t - 2.0 * t * t) / t**3 for t in tg])
    co = np.polyfit(tg, q3, 2)
    p3 = co[2]
    exp3 = 2.0 * (c - 2.0)
    ok_r6 = ok_r6 and abs(p3 - exp3) < 0.05
    print("  %6.1f %10.4f %10.4f %12.2e" % (c, exp3, p3, p3 - exp3))
print("  R6 %s" % ("达成" if ok_r6 else "未达成"))

# ---- R7 恒真对照 ----
print("\n[R7] 恒真对照：全截断 b_i=0、b₃=0（β=0 基线）")
print("  期望：p₁=-2、p₂=0（与 R3 同装置同容差 2e-4，改掉二阶配平就给出 0）")
ok_r7 = True
print("  %-22s %12s %12s" % ("阱形", "p₁ 实测", "p₂ 实测"))
for name, U in WELLS.items():
    lam0 = W[name][3]
    p1, p2 = coeffs((A1, A1, A3, A1, 0, 0, 0, 0), U, lam0)
    ok_r7 = ok_r7 and abs(p1 + 2.0) < 2e-4 and abs(p2) < 2e-4
    print("  %-22s %12.7f %12.7f" % (name, p1, p2))
print("  R7 %s（β=0 与 β=1 在同一装置上可分辨）" % ("达成" if ok_r7 else "未达成"))

# ---- R8 一阶分摊交叉 ----
print("\n[R8] 一阶分摊交叉：a=-1、a₃=1（κ=1 的另一族）")
print("  期望：p₂=2（β=1），但 N² 零点从 θ=1/2 移到 θ=1；a=-2 给 p₂=0、零点 1/2")
ok_r8 = True
U = WELLS["harmonic  U=x^2/2"]
lam0 = W["harmonic  U=x^2/2"][3]
for a, a3 in ((-2.0, 0.0), (-1.0, 1.0)):
    P = (a, a, a3, a, 0, 0, 0, 0)
    p1, p2 = coeffs(P, U, lam0)
    root = -1.0 / a if a < 0 else None
    print("  a=%4.1f  a₃=%4.1f  p₁=%9.6f  p₂=%9.6f  零点 θ=%.3f"
          % (a, a3, p1, p2, root))
# 显式核对两族
p1a, p2a = coeffs((A1, A1, A3, A1, 0, 0, 0, 0), U, lam0)
p1b, p2b = coeffs((-1.0, -1.0, 1.0, -1.0, 0, 0, 0, 0), U, lam0)
ok_r8 = abs(p2a) < 2e-4 and abs(p2b - 2.0) < 2e-4 and abs(p1a + 2.0) < 2e-4 and abs(p1b + 2.0) < 2e-4
# a=-1 的 r 在 θ→1 趋零（不归零于 1/2）
r_mid = r_of((-1.0, -1.0, 1.0, -1.0, 0, 0, 0, 0), 0.5, U, lam0)
ok_r8 = ok_r8 and abs(r_mid - 1.0 / 3.0) < 1e-6
print("  a=-1 在 θ=0.5 的 r = %.10f（解析 (1-0.5)/(1+0.5) = 0.3333…）" % r_mid)
print("  R8 %s" % ("达成" if ok_r8 else "未达成"))

# ---- R9 视界位置 ----
print("\n[R9] 视界位置：F 的正零点 θ*=(1-√(1-c))/c（c<1），只有 c=0 给 θ*=1/2")
print("  %6s %12s %14s %14s" % ("c", "解析 θ*", "数值根", "相对偏差"))
ok_r9 = True
U = WELLS["harmonic  U=x^2/2"]
lam0 = W["harmonic  U=x^2/2"][3]

def bisect_root(c, lo, hi):
    flo = r_of(P2(c), lo, U, lam0)
    fhi = r_of(P2(c), hi, U, lam0)
    if flo * fhi > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = r_of(P2(c), mid, U, lam0)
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
        ok_r9 = False
    else:
        rel = abs(rt - root_a) / abs(root_a)
        ok_r9 = ok_r9 and rel < 1e-6
        print("  %6.1f %12.6f %14.8f %14.1e" % (c, root_a, rt, rel))
# c=1：根在边界 θ=1（重根），r 单调趋零但不在 (0,1) 内变号
rlo = r_of(P2(1.0), 0.9, U, lam0)
rhi = r_of(P2(1.0), 0.999, U, lam0)
print("  %6.1f %12.6f %14s %14s" % (1.0, 1.0, "%.6f→%.6f" % (rlo, rhi), "边界根，趋零"))
ok_r9 = ok_r9 and abs(rlo - 0.1 / 1.9) < 1e-6 and rhi < 1e-3
print("  c=3：g=3θ²-2θ+1 判别式 -8<0，无实零点，N² 不归零")
rg = r_of(P2(3.0), 0.5, U, lam0)
print("  c=3 在 θ=0.5 的 r = %.10f（解析 3/5 = 0.6000000000）" % rg)
ok_r9 = ok_r9 and abs(rg - 0.6) < 1e-9
print("  R9 %s" % ("达成" if ok_r9 else "未达成"))

# ---- 汇总 ----
res = [ok_r1, ok_r2, ok_r3, ok_r4, ok_r5, ok_r6, ok_r7, ok_r8, ok_r9]
print("\n" + "=" * 78)
print("判据总览：R1..R9 = %s（%d/9）"
      % (" ".join("✓" if x else "✗" for x in res), sum(1 for x in res if x)))
print("结论：")
print("  其一，二阶配平 b₁=b₂=b₄=c、b₃=c-2 在五阱、四档 c 上给 p₂=2，")
print("        即 PPN β=1，与权重、与 c 均无关；全截断对照给 p₂=0（β=0）。")
print("  其二，精确形式 r=F(θ;c) 逐位命中，c 只改三阶起的高阶项（p₃=2(c-2)）。")
print("  其三，视界位置把 c 钉在 0：只有 c=0 的零点仍在 θ=1/2，")
print("        c<0 移近（-1→0.414、-2→0.366），c=1 移到 θ=1，c=3 无零点。")
print("  其四，一阶分摊 a 在二阶显形（p₂=2(a+2)）：a=-1 也给 β=1 但视界到 θ=1。")
print("=" * 78)
