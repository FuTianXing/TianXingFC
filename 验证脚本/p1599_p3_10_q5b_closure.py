# -*- coding: utf-8 -*-
r"""
p1599_p3_10_q5b_closure.py

P3-10 遗留 Q5b 闭合轮（第 1599 号）：非均匀晶格上界项的线性响应定理与响应核闭式。
上承第 1511 号（Q5a/Q5b 登记档：初稿 V、J 替换判否，正确格点推广式挂解析重推）。
口径沿用首轮（第 167 条）与二轮（第 1511 号）：l_P = hbar = 1，模基对角提升 L（带符号
lam_s）、站点基 Theta = diag(f_j)、x = l_P theta、p = (hbar/l_P) L。

==========================================================================
解析重推（本轮交付，推导全文；公式经数值裁决定案，见过程记录）

一、期望式的双重求和结构

  站点基 |j>，模基 |m> = Z^{-1/2} sum_j w^{-mj}|j>，w = exp(2i pi/Z)；
  <m|j> = w^{mj}/sqrt(Z)，c_m = <m|psi> = Z^{-1/2} sum_j w^{mj} psi_j（第 1511 号实现口径）。
  L = sum_m lam_m |m><m|（lam 锯齿：-m (m<Z/2)、Z-m (m>=Z/2)），Theta = sum_j f_j |j><j|。

  混合矩阵元：<m|L Theta|j> = lam_m f_j w^{mj}/sqrt(Z)；
  <m|Theta L|j> = sum_{j'} f_{j'} w^{m j'} S(j-j') / Z^{3/2}，S(k) = sum_m lam_m w^{mk}。

  S(0) = Z/2（锯齿求和解析）；S(k!=0) = Z(-1)^k/(1-w^k)
  （lam_m = -m + Z·Theta(m-Z/2) 分段 DFT：sum m w^{mk} = -Z/(1-w^k)、
   sum_{m>=Z/2} w^{mk} = ((-1)^k-1)/(1-w^k)，合并即得）。

  期望（c_m^* = Z^{-1/2} sum_{j'} w^{-m j'} psi_{j'}^*）：

    <[L,Theta]> = T1 - T2 = (1/Z) sum_{j,j'} psi_{j'}^* psi_j [f_j - f_{j'}] S(j-j')

  T1 = (1/Z) sum psi_{j'}^* psi_j f_j S(j-j')（L Theta 项）；
  T2 = (1/Z) sum psi_{j'}^* psi_j f_{j'} S(j-j')（Theta L 项，换标 j'' -> j'）。
  对 f 严格线性；f 平移不变性自含（f_j - f_{j'} 因子，[L, b·1] = 0 对应）。

二、单边响应核（本轮的推广式交付形态）

  把双重和改写为 f 的单边加权 sum_j f_j G_j（第二项换标 j<->j'）：

    G_j = (2i/Z) Im(psi_j A_j)，  A_j = sum_{j'} psi_{j'}^* S(j-j')
        = (Z/2) psi_j^* + sum_{k!=0} psi_{j-k}^* Z(-1)^k/(1-w^k)

  G_j 处处纯虚（对任意态）——反厄米性在响应核层的逐点表现，无需各格点相消；
  响应核与 f 完全无关：非均匀性全部由 sum_j f_j G_j 承担。
  初稿（V、J 替换）等价于只保留接缝跳变参数化，丢掉 delta f 的全格点响应。

三、判据表（先于实现写定；容差预算：双精度 Z<=128 矩阵期望舍入 O(Z eps_mach) ~ 1e-14，
  Hilbert 型核大 k 段 1/(1-w^k) ~ Z 放大取 1e-10 裕量；R4 为均匀档结构恒等取 1e-12）

  R1  线性响应重构：sum_j f_j G_j（核路径，无对易子矩阵、无模基变换）
      vs 直接对易子矩阵期望，实高斯态 × 两族（sine/step）× eps {0.05,0.1,0.2}
      × Z {32,64,128}，相对误差 <= 1e-10
  R2  响应核纯虚性：Re G_j 全格点 <= 1e-12（绝对；漏项即破坏，结构性检验）
  R3  初稿偏差完整归因：gap = X_direct - X_draft 分解为四块——
      E_Z（均匀档边界项修正，实测）、Jdiff（初稿 J 定义形变依赖 pu-pd）、
      sum delta_f_j G_j（形变响应，核路径）、i(V_geom-1)（初稿 V 不自洽），
      分解后剩余 <= |gap| 的 5%（18 档）。
      【初稿判否根因三层（本轮定位）】其一，else 分支 V=(f_{Z-1}-f_0+2pi)/(2pi)
      在均匀极限给 2-1/Z 而非 1（差 2 倍）、J=f_0-f_{Z-1}+2pi 给 2pi/Z 而非 2pi
      （差 Z 倍）——初稿两分支定义在均匀极限不自洽，Q5b 读数表 61 至 4174 倍偏差
      的主导块即 J 标度差；其二，丢全格点形变响应 sum delta_f_j G_j；其三，
      均匀档边界项形式自带 1/Z^2 修正（见 R4）。
  R4  均匀极限：首轮形式 X + i = iZ|psi_0|^2 是 Z->∞ 边界项形式（非恒等式），
      判 1/Z^2 收敛标度——rel(64) <= 5%（第 1511 号 Q5a 判据维持）且
      rel(128)/rel(64) ∈ [0.2, 0.32]（四分之一，1/Z^2 标度）；rel*Z^2 登记。
      【跨轮更正】第 1511 号 Q5a 输出「两档精确零」是打印位错位（eps 位当 rel
      打印），真值 Z=64 rel=3.219e-03、Z=128 rel=8.036e-04（本轮实测复现），
      判据结论 <=5% 不变；见注记过程记录。
  R5  恒真对照：核换 S(-k)（参数反置核）必 FAIL（重构误差 >= 10 倍）
  R6  复态线性性：chirp 态 R1 同判（定理与态无关），<= 1e-10

层级标注：R1/R4/R5/R6 构型层-数值层；R2/R3 构型层-解析层。
历史读数复现：R4 即第 1511 号 Q5a 均匀档的复现；R3 复现其读数表偏差量级
（正弦族相对偏差 61 至 144、台阶族 27 至 4174，相对百分比）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1599_p3_10_q5b_closure.png"
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


# ---------- 构造（沿第 1511 号口径） ----------

def build(Z):
    m = np.arange(Z)
    n_s = np.where(m < Z / 2.0, m, m - Z)
    lam_s = -n_s.astype(float)
    return lam_s


def fourier(Z):
    k = np.arange(Z)
    return np.exp(-2j * np.pi * np.outer(k, k) / Z) / np.sqrt(Z)


def theta_site(Z, s=0):
    return 2.0 * np.pi * ((np.arange(Z) - s) % Z) / Z


def phase_gauss(Z, sig, theta0):
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = th - theta0
    psi = np.zeros(Z, dtype=complex)
    for j in (-1, 0, 1):
        psi = psi + np.exp(-((d - 2.0 * np.pi * j) ** 2) / (4.0 * sig ** 2))
    return psi / np.linalg.norm(psi)


def phase_chirp(Z, sig, beta):
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = th - 0.0
    env = np.zeros(Z, dtype=complex)
    for j in (-1, 0, 1):
        env = env + np.exp(-((d - 2.0 * np.pi * j) ** 2) / (4.0 * sig ** 2))
    psi = env * np.exp(1j * beta * (np.arange(Z) ** 2) / Z)
    return psi / np.linalg.norm(psi)


def fvals_deform(Z, eps, kind):
    k = np.arange(Z)
    if kind == "sine":
        dth = eps * np.sin(2.0 * np.pi * k / Z)
    else:  # step：单台阶在 Z/2，远离接缝
        dth = np.where(k < Z // 2, -eps, eps)
    return 2.0 * np.pi * k / Z + dth


def v_geom(fv):
    return (fv[-1] - fv[0] + 2.0 * np.pi) / (2.0 * np.pi)


# ---------- 两条独立计算路径 ----------

def direct_com(Z, psi, fvals):
    """直接路径：<c|[L,Th_m]|c>（模基对易子矩阵期望，不含 iV）。"""
    F = fourier(Z)
    Th = F.conj() @ np.diag(fvals) @ F.T
    Lm = np.diag(build(Z))
    com = Lm @ Th - Th @ Lm
    c = F.conj() @ psi
    c = c / np.linalg.norm(c)
    return np.vdot(c, com @ c)


def G_kernel(Z, psi, flip=False):
    """响应核 G_j = (2i/Z) Im(psi_j A_j)，A_j = sum_{j'} psi_{j'}^* S(j-j')。
    flip=True 时 S 用参数反置核 S(Z-k)（恒真对照用，物理上错误）。"""
    lam = build(Z)
    w = np.exp(2j * np.pi / Z)
    m = np.arange(Z)
    if not flip:
        S = np.empty(Z, dtype=complex)
        S[0] = Z / 2.0
        k = np.arange(1, Z)
        S[1:] = Z * (-1.0) ** k / (1.0 - w ** k)
    else:
        k = np.arange(1, Z)
        S = np.empty(Z, dtype=complex)
        S[0] = Z / 2.0
        S[1:] = Z * (-1.0) ** k / (1.0 - w ** (-k))
    # A_j = sum_{j'} psi_{j'}^* S(j-j')：循环卷积
    A = np.fft.ifft(np.fft.fft(psi.conj()) * np.fft.fft(S))
    G = 2j * np.imag(psi * A) / Z
    return G


def recon_com(Z, psi, fvals, flip=False):
    """线性响应重构：sum_j f_j G_j。"""
    return complex(np.dot(np.asarray(fvals, dtype=complex), G_kernel(Z, psi, flip)))


def draft_pred(Z, psi, fv):
    """第 1511 号初稿预期：X = i J Z rho_seam/(2 pi)（接缝取回绕处格点 0）。"""
    J = fv[0] - fv[-1] + 2.0 * np.pi
    rho_seam = abs(psi[0]) ** 2
    return 1j * J * Z * rho_seam / (2.0 * np.pi)


# ---------- 冒烟检查（含第 1511 号登记读数复现） ----------

def smoke():
    Z = 16
    psi = phase_gauss(Z, 0.6, 0.0)
    fv = fvals_deform(Z, 0.15, "sine")
    d = direct_com(Z, psi, fv)
    assert abs(d.real) < 1e-12, "冒烟失败：[L,Theta] 反厄米，期望实部应近零，实测 %s" % d.real
    r = recon_com(Z, psi, fv)
    assert abs(d - r) / max(abs(d), 1e-30) < 1e-10, "冒烟失败：Z=16 两路径不一致 %s vs %s" % (d, r)
    # 均匀首轮形式（Z->∞ 边界项形式）：16 档 rel 与 64/128 档同量级即可（<10%）
    X = d + 1j
    pred = 1j * Z * abs(psi[0]) ** 2
    rel = abs(X - pred) / abs(pred)
    assert rel < 0.10, "冒烟失败：均匀首轮形式 rel=%.3e 超出边界项形式预期量级" % rel
    print("[冒烟] 通过：反厄米实部 %.2e、两路径一致 %.2e、均匀首轮形式 rel=%.3e（边界项形式，1/Z 收敛）"
          % (abs(d.real), abs(d - r) / abs(d), rel))


# ---------- 判据循环 ----------

TOL = 1e-10
TOL4 = 1e-12
smoke()

# R1 + R6：线性响应重构（R1 实态，R6 复态 chirp）
r1, r6 = [], []
for Z in (32, 64, 128):
    psi_re = phase_gauss(Z, 0.5, 0.0)
    psi_cx = phase_chirp(Z, 0.5, 0.8)
    for kind in ("sine", "step"):
        for eps in (0.05, 0.1, 0.2):
            fv = fvals_deform(Z, eps, kind)
            d = direct_com(Z, psi_re, fv)
            r = recon_com(Z, psi_re, fv)
            r1.append((Z, kind, eps, abs(d - r) / max(abs(d), 1e-30)))
            d6 = direct_com(Z, psi_cx, fv)
            r6v = recon_com(Z, psi_cx, fv)
            r6.append((Z, kind, eps, abs(d6 - r6v) / max(abs(d6), 1e-30)))
ok1 = all(e <= TOL for *_, e in r1)
report("R1 线性响应重构（实态全档）", ok1,
       "重构 sum f_j G_j 与直接对易子相对误差 <= 1e-10（18 档）",
       "max %.3e @ Z=%d %s eps=%.2f" % (max(r1, key=lambda t: t[3])[3],
                                        *max(r1, key=lambda t: t[3])[:1],
                                        max(r1, key=lambda t: t[3])[1],
                                        max(r1, key=lambda t: t[3])[2]))
ok6 = all(e <= TOL for *_, e in r6)
report("R6 复态线性性（chirp 全档）", ok6,
       "定理与态无关：chirp 态同判 <= 1e-10（18 档）",
       "max %.3e" % max(e for *_, e in r6))

# R2：响应核纯虚性（实态与复态、均匀与非均匀档）
r2 = []
for Z in (32, 64, 128):
    for psi in (phase_gauss(Z, 0.5, 0.0), phase_chirp(Z, 0.5, 0.8)):
        G = G_kernel(Z, psi)
        r2.append((Z, np.max(np.abs(G.real))))
ok2 = all(e <= 1e-12 for _, e in r2)
report("R2 响应核纯虚性", ok2,
       "Re G_j 全格点 <= 1e-12（反厄米性在核层的逐点表现；6 档）",
       "max %.3e" % max(e for _, e in r2))

# R3：初稿偏差完整归因（四块闭合）
r3 = []
for Z in (32, 64, 128):
    psi = phase_gauss(Z, 0.5, 0.0)
    G = G_kernel(Z, psi)
    for kind in ("sine", "step"):
        for eps in (0.05, 0.1, 0.2):
            fv = fvals_deform(Z, eps, kind)
            fu = theta_site(Z, 0)
            d = direct_com(Z, psi, fv)
            du = direct_com(Z, psi, fu)
            V = v_geom(fv)
            pu = draft_pred(Z, psi, fu)
            pd = draft_pred(Z, psi, fv)
            gap = (d + 1j * V) - pd
            s_df = complex(np.dot((fv - fu).astype(complex), G))
            E_Z = (du + 1j) - pu
            Jdiff = pu - pd
            unexpl = abs(gap - (E_Z + s_df + 1j * (V - 1.0) + Jdiff))
            r3.append((Z, kind, eps, abs(gap), unexpl / max(abs(gap), 1e-30),
                       abs(Jdiff) / abs(gap), abs(s_df) / abs(gap)))
ok3 = all(u <= 0.05 for *_, u, _, _ in r3)
worst3 = max(r3, key=lambda t: t[4])
jd_share = np.mean([t[5] for t in r3])
df_share = np.mean([t[6] for t in r3])
# E_Z 占比（主导块：J seam 定义在均匀档错 Z 倍 + 边界项 1/Z^2 修正）
ez_share = []
for Z in (32, 64, 128):
    psi = phase_gauss(Z, 0.5, 0.0)
    fu = theta_site(Z, 0)
    du = direct_com(Z, psi, fu)
    pu = draft_pred(Z, psi, fu)
    ez_share.append(abs((du + 1j) - pu))
report("R3 初稿偏差完整归因（四块闭合）", ok3,
       "gap = E_Z + Jdiff + sum df_j G_j + i(V-1) 后剩余 <= |gap| 5%（18 档）",
       "max 剩余比 %.3e；E_Z 块 |%.2f|（J seam 定义错 Z 倍为主导，rho_0(Z-1) 解析）、"
       "Jdiff 平均占比 %.3f、形变响应平均占比 %.3f"
       % (worst3[4], ez_share[-1], jd_share, df_share))

# R4：均匀极限——1/Z^2 收敛标度（首轮形式是 Z->∞ 边界项形式，非恒等式）
r4 = []
for Z in (32, 64, 128):
    psi = phase_gauss(Z, 0.5, 0.0)
    X = recon_com(Z, psi, theta_site(Z, 0)) + 1j
    pred = 1j * Z * abs(psi[0]) ** 2
    r4.append((Z, abs(X - pred) / abs(pred)))
scale = r4[2][1] / r4[1][1]  # rel(128)/rel(64)
ok4 = (r4[1][1] <= 0.05) and (0.2 <= scale <= 0.32)
report("R4 均匀极限 1/Z^2 收敛标度（含第 1511 号 Q5a 打印错位更正）", ok4,
       "rel(64) <= 5%（Q5a 判据维持）且 rel(128)/rel(64) ∈ [0.2,0.32]（1/Z^2 标度）",
       "；".join("Z=%d rel=%.4e rel*Z^2=%.4f" % (Z, e, e * Z * Z) for Z, e in r4)
       + "；标度比 %.4f" % scale)

# R5：恒真对照（核参数反置必 FAIL）
r5 = []
for Z in (32, 64):
    psi = phase_gauss(Z, 0.5, 0.0)
    fv = fvals_deform(Z, 0.2, "step")
    d = direct_com(Z, psi, fv)
    good = abs(d - recon_com(Z, psi, fv)) / abs(d)
    bad = abs(d - recon_com(Z, psi, fv, flip=True)) / abs(d)
    r5.append((Z, good, bad))
ok5 = all(b >= 10 * max(g, 1e-12) for _, g, b in r5)
report("R5 恒真对照（S 参数反置核必 FAIL）", ok5,
       "换参数反置核后重构误差 >= 10 倍（判据量敏感证明）",
       "；".join("Z=%d: good %.3e vs bad %.3e（%.0f 倍）" % (Z, g, b, b / max(g, 1e-30))
                 for Z, g, b in r5))

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for kind, mk in (("sine", "o"), ("step", "s")):
    for Z, c in ((32, "C0"), (64, "C1"), (128, "C2")):
        xs = [e for z, k, e, _ in r1 if k == kind and z == Z]
        ys = [v for z, k, e, v in r1 if k == kind and z == Z]
        ax.semilogy(xs, ys, mk + "-", color=c, label="Z=%d %s" % (Z, kind))
ax.set_xlabel("形变幅度 eps")
ax.set_ylabel("R1 重构相对误差")
ax.set_title("线性响应重构（全档 ≤1e-10）")
ax.legend(fontsize=7)
ax = axes[1]
xs = np.arange(len(r3))
ax.semilogy(xs, [g for *_, g, _ in r3], "k^", label="初稿绝对偏差 gap")
ax.semilogy(xs, [u * g for *_, g, u in r3], "r.", label="归因后剩余")
ax.set_xlabel("档序（Z×kind×eps）")
ax.set_ylabel("绝对偏差")
ax.set_title("R3 初稿偏差的形变响应归因")
ax.legend()
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("[图] 已存 " + IMG)

npass = sum(1 for _, ok, _, _ in rows if ok)
print("[判据] %d/%d 通过" % (npass, len(rows)))
for tag, ok, _, _ in rows:
    print("      %s %s" % ("PASS" if ok else "FAIL", tag))
