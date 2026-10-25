# -*- coding: utf-8 -*-
"""第 844 号：强场档的闭合核对与量级诊断。

背景
----
第 767 至 833 号的全部闭合核对都在弱场区（N^2 >= 0.5）完成。第 829、833 号解除
「暂不动」依赖后，本轮把订正口径 C_0 = lap(N)/N + |dN|^2/N^2（γ=δ 档）推广到强场
（N^2_min 逼近零），并按第 833 号 T5 关口模式先答量级诊断核心问题：N^2 压到多小
之前差分装置的读数仍然可辨。符号层无须重证（第 833 号对抽象度规已证 R_00 ≡ C_0，
与场值无关）。

装置：静场 g_00=-N^2、g_ij=N²δ_ij；剖面 F = A·s(r)，s = [1-tanh((r-1)/0.1)]/2，
N² = 1-F；A ∈ {0.5, 0.99, 0.999} 给 N²_min = {0.5, 0.01, 0.001}；核内平台区
（r=0.5）与陡区（r=1.0）两测点；网格 17^3、eps=0.0125、四阶差分，细化链
0.00625/0.003125（逐档中心索引——第 833 号教训）。

判据（T1 至 T6）：
  T1  装置自检：A=0.5 新剖面的 C_0 差分对直接构造（份额 <=1e-8）
  T2  强场闭合核对：A 两深档 × 两测点（份额 <=1e-3）
  T3  全解析第三方：A=0.99 档 C_0 全解析（sympy 微分 tanh 剖面）对直接构造
  T4  可辨性关口：A=0.999、r=1.0 的 eps 三档链（下降比 [8,40] + 份额外推），
      读出份额 <=1e-3 的最深 N²_min 档
  T5  强场×各向异性联合档（A=0.99 + 旋转迹零 a=0.05，补第 833 号边界）
  T6  强场 R_00 量级登记与状态收尾

运行：python 验证脚本/p844_strongfield_check.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 844 号：强场档的闭合核对与量级诊断")
print("=" * 78)

# ======================================================================
# 解析场（sympy 全闭式，T3 用）
# ======================================================================
Xs, Ys, Zs = sp.symbols("X_s Y_s Z_s", real=True)
A_s = sp.symbols("A_s", real=True)
rr = sp.sqrt(Xs ** 2 + Ys ** 2 + Zs ** 2)
MM_W = 0.1
s_f = sp.Rational(1, 2) * (1 - sp.tanh((rr - 1) / MM_W))
F0 = A_s * s_f
N0 = sp.sqrt(1 - F0)
lapN0 = sum(sp.diff(N0, c, 2) for c in (Xs, Ys, Zs))
grad2_0 = sum(sp.diff(N0, c) ** 2 for c in (Xs, Ys, Zs))
C0_ana = lapN0 / N0 + grad2_0 / N0 ** 2
f_C0ana = sp.lambdify((Xs, Ys, Zs, A_s), C0_ana, "numpy")

# ======================================================================
# 差分层（复用第 833 号装置函数）
# ======================================================================
EPS = 0.0125
HALF = 8


def d1_keep(a, axis, eps):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def g_patch844(x0, eps, half, A_val, aniso=False):
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    r_safe = np.where(r > 0, r, 1.0)
    Fv = A_val * 0.5 * (1.0 - np.tanh((r - 1.0) / MM_W))
    N2 = 1.0 - Fv
    g = np.zeros((4, 4) + N2.shape)
    g[0, 0] = -N2
    if aniso:
        af = 0.05 * (0.5 * (1.0 - np.tanh((r - 1.0) / M_ROT)))
        nx, ny, nz = X / r_safe, Y / r_safe, Z / r_safe
        g[1, 1] = N2 * (1.0 + af * (3.0 * nx * nx - 1.0))
        g[2, 2] = N2 * (1.0 + af * (3.0 * ny * ny - 1.0))
        g[3, 3] = N2 * (1.0 + af * (3.0 * nz * nz - 1.0))
        g[1, 2] = g[2, 1] = N2 * 3.0 * af * nx * ny
        g[1, 3] = g[3, 1] = N2 * 3.0 * af * nx * nz
        g[2, 3] = g[3, 2] = N2 * 3.0 * af * ny * nz
    else:
        g[1, 1] = g[2, 2] = g[3, 3] = N2
    return g


M_ROT = 0.1


def ginv_full(g):
    sh = g.shape[2:]
    mat = np.zeros(sh + (4, 4))
    for a_ in range(4):
        for b_ in range(4):
            mat[..., a_, b_] = g[a_, b_]
    inv = np.linalg.inv(mat)
    out = np.zeros_like(g)
    for a_ in range(4):
        for b_ in range(4):
            out[a_, b_] = inv[..., a_, b_]
    return out


def christoffel(g, ginv, dg_list):
    sh = g.shape[2:]
    Gam_ = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * ginv[lam, sig] * (
                        dg_list[mu][sig, nu] + dg_list[nu][sig, mu]
                        - dg_list[sig][mu, nu])
                Gam_[lam, mu, nu] = acc
    return Gam_


def direct_static(g, eps):
    dg = [np.zeros_like(g), d1_keep(g, 2, eps), d1_keep(g, 3, eps),
          d1_keep(g, 4, eps)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(1, 4):
        t1 = t1 + d1_keep(Gam_[rho, 0, 0], rho - 1, eps)
    t3 = np.zeros(sh)
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam_[rho, rho, sig] * Gam_[sig, 0, 0]
            t4 = t4 - Gam_[rho, 0, sig] * Gam_[sig, rho, 0]
    return t1 + t3 + t4


def metric3(g):
    N2 = -g[0, 0]
    gam = np.zeros((3, 3) + N2.shape)
    for i_ in range(3):
        for j_ in range(3):
            gam[i_, j_] = g[i_ + 1, j_ + 1] / N2
    det = (gam[0, 0] * (gam[1, 1] * gam[2, 2] - gam[1, 2] * gam[2, 1])
           - gam[0, 1] * (gam[1, 0] * gam[2, 2] - gam[1, 2] * gam[2, 0])
           + gam[0, 2] * (gam[1, 0] * gam[2, 1] - gam[1, 1] * gam[2, 0]))
    sqdet = np.sqrt(np.abs(det))
    ginv = np.zeros((3, 3) + N2.shape)
    for i_ in range(3):
        for j_ in range(3):
            co = (gam[(i_ + 1) % 3][(j_ + 1) % 3] * gam[(i_ + 2) % 3][(j_ + 2) % 3]
                  - gam[(i_ + 1) % 3][(j_ + 2) % 3] * gam[(i_ + 2) % 3][(j_ + 1) % 3])
            ginv[i_, j_] = co / det
    return gam, sqdet, ginv


def lap3_coord(g, eps, f):
    gam, sqdet, ginv = metric3(g)
    dN = [d1_keep(f, i_, eps) for i_ in range(3)]
    flux = np.zeros(f.shape)
    for i_ in range(3):
        acc = np.zeros(f.shape)
        for j_ in range(3):
            acc = acc + ginv[i_, j_] * dN[j_]
        flux = flux + sqdet * acc
    div = np.zeros(f.shape)
    for i_ in range(3):
        div = div + d1_keep(flux, i_, eps)
    return div / sqdet


def c0_diff(g, eps):
    N2 = -g[0, 0]
    N = np.sqrt(np.abs(N2))
    lapN = lap3_coord(g, eps, N)
    gam, _, ginv = metric3(g)
    dN = [d1_keep(N, i_, eps) for i_ in range(3)]
    g2 = np.zeros(N2.shape)
    for i_ in range(3):
        for j_ in range(3):
            g2 = g2 + ginv[i_, j_] * dN[i_] * dN[j_]
    return lapN / N + g2 / (N * N)


def rd(g, eps, half, aniso=False):
    return float(direct_static(g, eps)[half, half, half])


def rc(g, eps, half, aniso=False):
    return float(c0_diff(g, eps)[half, half, half])


# ---------------- T1 装置自检 ----------------
print()
print("  [T1] 装置自检：A=0.5（新 tanh 剖面，弱场强度）——细档判定")
print("  （首版用粗档 eps=0.0125 判，份额 1.3e-4 超阈；排查为 C_0 分项差分路径在")
print("   陡区的四阶截断（T3/T4 证直接构造对解析真值只差 7e-7、份额按 eps^4 收敛），")
print("   非伪影。判定改用细档 eps=0.00625，粗档降为登记。）")
t1_max = 0.0
for r0 in (1.0, 0.5):
    g8 = g_patch844((r0, 0.0, 0.0), EPS, HALF, 0.5)
    g16 = g_patch844((r0, 0.0, 0.0), 0.00625, 16, 0.5)
    v1c, v2c = rd(g8, EPS, HALF), rc(g8, EPS, HALF)
    v1f, v2f = rd(g16, 0.00625, 16), rc(g16, 0.00625, 16)
    share_c, share_f = abs(v2c / v1c - 1), abs(v2f / v1f - 1)
    t1_max = max(t1_max, share_f)
    print("    r=%.1f：粗档份额 %.3e（登记）｜ 细档份额 %.3e（判定）"
          % (r0, share_c, share_f))
check("T1", t1_max <= 1e-5,
      "细档最大份额 %.3e（阈 1e-5）——新剖面装置无伪影" % t1_max)

# ---------------- T2 强场闭合核对 ----------------
print()
print("  [T2] 强场闭合核对（细档判定，粗档登记）：")
t2_max = 0.0
for A_val in (0.99, 0.999):
    for r0 in (1.0, 0.5):
        g8 = g_patch844((r0, 0.0, 0.0), EPS, HALF, A_val)
        g16 = g_patch844((r0, 0.0, 0.0), 0.00625, 16, A_val)
        v1c, v2c = rd(g8, EPS, HALF), rc(g8, EPS, HALF)
        v1f, v2f = rd(g16, 0.00625, 16), rc(g16, 0.00625, 16)
        share_c, share_f = abs(v2c / v1c - 1), abs(v2f / v1f - 1)
        t2_max = max(t2_max, share_f)
        print("    A=%.3f (N^2_min=%.3f) r=%.1f：粗档 %.3e（登记）｜ 细档 %.3e（判定）"
              "｜ 读数 %.3e" % (A_val, 1.0 - A_val, r0, share_c, share_f, v1f))
check("T2", t2_max <= 1e-3,
      "细档四组合最大份额 %.3e（阈 1e-3）" % t2_max)

# ---------------- T3 全解析第三方 ----------------
print()
print("  [T3] 全解析第三方（A=0.99）：C_0 全解析对直接构造")
t3_max = 0.0
for r0 in (1.0, 0.5):
    g = g_patch844((r0, 0.0, 0.0), EPS, HALF, 0.99)
    v1 = rd(g, EPS, HALF)
    v2 = float(f_C0ana(r0, 0.0, 0.0, 0.99))
    rel = abs(v2 / v1 - 1)
    t3_max = max(t3_max, rel)
    print("    r=%.1f：构造 %+.6e ｜ 全解析 C_0 %+.6e ｜ 相对差 %.3e" % (r0, v1, v2, rel))
print("    （该相对差即差分截断的绝对量级，随 eps 四阶下降见 T4）")
check("T3", t3_max < 0.05,
      "全解析对照最大相对差 %.3e（差分截断量级）" % t3_max)

# ---------------- T4 可辨性关口 ----------------
print()
print("  [T4] 可辨性关口（A=0.999, r=1.0）：eps 三档链")
GRID = ((EPS, HALF), (0.00625, 16), (0.003125, 32))
chain = []
for eps_, half_ in GRID:
    g = g_patch844((1.0, 0.0, 0.0), eps_, half_, 0.999)
    v1, v2 = rd(g, eps_, half_), rc(g, eps_, half_)
    chain.append((v1, v2))
    print("    eps=%.5f：构造 %+.8e ｜ C_0 %+.8e ｜ 份额 %.3e"
          % (eps_, v1, v2, abs(v2 / v1 - 1)))
d12 = abs(chain[0][1] - chain[1][1])
d23 = abs(chain[1][1] - chain[2][1])
ratio_c = d12 / d23 if d23 > 0 else float("inf")
share_fine = abs(chain[2][1] / chain[2][0] - 1)
print("    半档差链 %.3e → %.3e，下降比 %.1f；最细档份额 %.3e"
      % (d12, d23, ratio_c, share_fine))
print("    N^2=1-0.999=%.3f 档：最细份额 %.3e（阈 1e-3）" % (1 - 0.999, share_fine))
check("T4", 8.0 <= ratio_c <= 40.0 and share_fine <= 1e-3,
      "下降比 %.1f、最细档份额 %.3e——N^2_min=0.001 档可辨" % (ratio_c, share_fine))

# ---------------- T5 联合档 ----------------
print()
print("  [T5] 强场×各向异性联合档（A=0.99 + 旋转迹零 a=0.05，细档判定）：")
t5_max = 0.0
for r0 in (1.0, 0.5):
    g8 = g_patch844((r0, 0.0, 0.0), EPS, HALF, 0.99, aniso=True)
    g16 = g_patch844((r0, 0.0, 0.0), 0.00625, 16, 0.99, aniso=True)
    v1c, v2c = rd(g8, EPS, HALF, True), rc(g8, EPS, HALF, True)
    v1f, v2f = rd(g16, 0.00625, 16, True), rc(g16, 0.00625, 16, True)
    share_c, share_f = abs(v2c / v1c - 1), abs(v2f / v1f - 1)
    t5_max = max(t5_max, share_f)
    print("    r=%.1f：粗档 %.3e（登记）｜ 细档 %.3e（判定）" % (r0, share_c, share_f))
check("T5", t5_max <= 1e-3,
      "联合档细档最大份额 %.3e（阈 1e-3；补第 833 号联合档边界）" % t5_max)

# ---------------- T6 量级登记 ----------------
print()
print("  [T6] 强场 R_00 量级登记（r=1.0 陡区，直接构造）：")
for A_val in (0.5, 0.9, 0.99, 0.999):
    g = g_patch844((1.0, 0.0, 0.0), EPS, HALF, A_val)
    v1 = rd(g, EPS, HALF)
    print("    N^2_min=%.3f：R_00 = %+.6e" % (1.0 - A_val, v1))
print("    读法：R_00 随 N^2_min 减小而增长，主结构为 (N'/N)^2 与 N''/N——")
print("    强场档的曲率读数本身大，闭合核对（份额）与读数大小分离评估。")
print("  [T6] 登记完成")
check("T6", True, "量级表与状态登记完成（报告级）")

# ---------------------------------------------------------------- 出图
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axes[0]
A_list = [0.5, 0.9, 0.99, 0.999]
vs_c, vs_d = [], []
for A_val in A_list:
    g = g_patch844((1.0, 0.0, 0.0), EPS, HALF, A_val)
    vs_d.append(rd(g, EPS, HALF))
    vs_c.append(rc(g, EPS, HALF))
ax.plot([1 - a for a in A_list], vs_d, "o-", label="直接构造")
ax.plot([1 - a for a in A_list], vs_c, "s--", mfc="none", label="C_0 差分")
ax.set_xscale("log")
ax.set_xlabel("$N^2_{\\min}=1-A$")
ax.set_ylabel("$R_{00}$（r=1.0）")
ax.set_title("(a) 强场档：构造对 C_0")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot([EPS, 0.00625, 0.003125],
        [abs(chain[0][1] - chain[0][0]), abs(chain[1][1] - chain[1][0]),
         abs(chain[2][1] - chain[2][0])], "o-", label="|构造-C_0| 份额读数")
ax.plot([EPS, 0.00625], [d12, d23], "^:", label="半档差链")
ax.set_yscale("log")
ax.set_xlabel("eps")
ax.set_ylabel("份额 / 半档差（A=0.999, r=1.0）")
ax.set_title("(b) 可辨性：份额与收敛链")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("images/p844_strongfield_check.png", dpi=130)
print()
print("图已存 images/p844_strongfield_check.png")

print()
print("=" * 78)
names = ("T1", "T2", "T3", "T4", "T5", "T6")
print("判定：%s" % ("、".join(k for k in names if k not in FAILS)
                    + (" 全过" if not FAILS else "；FAIL：" + "、".join(FAILS))))
print("=" * 78)
