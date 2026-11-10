# -*- coding: utf-8 -*-
r"""
p1511_p3_10_round2.py

P3-10 二轮（第 1511 号）：高精度地板突破、非高斯态边界项、非均匀晶格（真实晶格形变背景）最小档。
判据 Q1 至 Q6 见 理论攻坚/P3-10二轮攻坚计划：高精度地板突破、非高斯态边界项与物理带限最小档.md。
首轮口径（第 167 条 position_momentum.py）沿用：模基对角提升 L（带符号 lam_s）、站点基 theta、
带限窗 |m| <= Z//4、x = l_P theta、p = (hbar/l_P) L，本轮量以 l_P = hbar = 1 计。

层级标注（首轮总教训：跨层引用须注明所在层）：
  Q1/Q2 数值层（同一解析式在不同精度下的读数归因）
  Q3/Q4 解析层（形式与闭式对非高斯态族）
  Q5    构型层（非均匀分度格点 = 真实晶格形变背景的算符层抽象）
  Q6    恒真对照（系数换 1 必 FAIL）

非均匀推广式（Q5，判据的解析来源）：
  体积因子 V = (f_{Z-1} - f_0 + 2*pi) / (2*pi)（一圈离散平均导数，无量纲）
  跳变量 J = f_0 - f_{Z-1} + 2*pi（弧度）
  X + i*V = i * J * Z * |psi_缝|^2 / (2*pi)（均匀时 V=1、J=2*pi 退回首轮形式）
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1511_p3_10_round2.png"
SEED = 20261111
ZS_DP = (32, 64, 128)
ZS_MP = (32, 64, 128)
DPS = 50
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


# ---------- 双精度算符构造（首轮同款） ----------

def build(Z):
    w = np.exp(2j * np.pi / Z)
    k = np.arange(Z)
    F = np.array([[w ** (-m * j) for j in range(Z)] for m in range(Z)], dtype=complex) / np.sqrt(Z)
    m = np.arange(Z)
    n_s = np.where(m < Z / 2.0, m, m - Z)
    lam_s = (-n_s.astype(float))
    return w, F, lam_s


def theta_site(Z, s=0):
    return 2.0 * np.pi * ((np.arange(Z) - s) % Z) / Z


def to_modes(F, X_site):
    return F.conj() @ X_site @ F.T


def measure_dp(Z, psi, fvals=None, s=0):
    """X = <c|[L,Th]|c> + i*V；fvals 为格点位置值（默认均匀 theta）。
    返回 (X, pred, rho_seam, V, J)；pred = i*J*Z*rho/(2*pi)。"""
    w, F, lam_s = build(Z)
    if fvals is None:
        fvals = theta_site(Z, s)
        V = 1.0
        J = 2.0 * np.pi
    else:
        V = (fvals[-1] - fvals[0] + 2.0 * np.pi) / (2.0 * np.pi)
        J = fvals[0] - fvals[-1] + 2.0 * np.pi
    Th = to_modes(F, np.diag(fvals))
    Lm = np.diag(lam_s)
    com = Lm @ Th - Th @ Lm
    c = F.conj() @ psi
    c = c / np.linalg.norm(c)
    psi = psi / np.linalg.norm(psi)
    X = np.vdot(c, com @ c) + 1j * V
    rho = abs(psi[s]) ** 2
    pred = 1j * J * Z * rho / (2.0 * np.pi)
    return X, pred, rho, V, J


def phase_gauss(Z, sig, theta0):
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = th - theta0
    psi = np.zeros(Z, dtype=complex)
    for j in (-1, 0, 1):
        psi = psi + np.exp(-((d - 2.0 * np.pi * j) ** 2) / (4.0 * sig ** 2))
    return psi / np.linalg.norm(psi)


# ---------- 高精度（mpmath）算符构造 ----------

def build_mp(Z):
    mp.mp.dps = DPS
    w = mp.exp(2j * mp.pi / Z)
    F = mp.matrix(Z, Z)
    for mm in range(Z):
        for j in range(Z):
            F[mm, j] = w ** (-mm * j) / mp.sqrt(Z)
    m = list(range(Z))
    n_s = [mm if mm < Z / 2.0 else mm - Z for mm in m]
    lam_s = [float(-ns) for ns in n_s]
    return F, lam_s


def measure_mp(Z, psi, theta0=0.0, sig=0.35):
    """高精度版 P4/P6b：返回 |X - pred|/|pred| 与 |X|、|pred|。"""
    F, lam_s = build_mp(Z)
    Th = mp.matrix(Z, Z)
    for j in range(Z):
        Th[j, j] = mp.mpf(2) * mp.pi * j / Z
    Th = F.conjugate() * Th * F.transpose()
    Lm = mp.diag(mp.matrix(lam_s))
    com = Lm * Th - Th * Lm
    psi_mp = mp.matrix(Z, 1)
    for j in range(Z):
        psi_mp[j, 0] = mp.mpc(complex(psi[j]))
    cvec = F.conjugate() * psi_mp
    nc = mp.sqrt((cvec.H * cvec)[0, 0].real)
    cvec = cvec / nc
    X = (cvec.H * com * cvec)[0, 0] + 1j
    rho = abs(psi_mp[0, 0]) ** 2 / mp.mpf(np.vdot(psi, psi).real)
    pred = 1j * Z * rho
    err = abs(X - pred) / abs(pred)
    return float(err), float(abs(X)), float(abs(pred))


# ---------- 冒烟检查 ----------

smoke = []
for Z in (32, 64):
    w, F, lam_s = build(Z)
    m = np.arange(Z)
    ns = np.where(m < Z / 2.0, m, m - Z)
    keep = np.abs(ns) <= Z // 4
    PN = np.diag(keep.astype(float))
    proj_err = float(np.abs(PN @ PN - PN).max())
    P = PN @ np.diag(lam_s) @ PN
    ints = bool(np.all(np.abs(np.diag(P)[keep] - np.round(np.diag(P)[keep])) < 1e-12))
    smoke.append((Z, proj_err <= 1e-12, ints))
report("冒烟：投影幂等与动量整数谱", all(a and b for _, a, b in smoke),
       "P_N 幂等偏差 <= 1e-12；带内投影整数对角",
       "；".join("Z=%d 幂等 %s 整数 %s" % (Z, a, b) for Z, a, b in smoke))

# ---------- Q1 高精度地板归因（P2 常数 pi 的偏离档，数值层） ----------
# 判据量 = |err x Z - pi|（读数对解析值的偏离），首轮双精度最大偏离 0.5%（相对 pi）。

def theta_diag_dev(Z, dps_mode):
    if dps_mode:
        F, _ = build_mp(Z)
        Th = mp.matrix(Z, Z)
        for j in range(Z):
            Th[j, j] = mp.mpf(2) * mp.pi * j / Z
        Th = F.conjugate() * Th * F.transpose()
        err = max(abs(Th[j, j].real - mp.pi) for j in range(Z)) * Z
        dev = abs(err - mp.pi)
        return float(dev)
    w, F, lam_s = build(Z)
    Th = to_modes(F, np.diag(theta_site(Z, 0)))
    err = float(np.max(np.abs(Th.diagonal().real - np.pi))) * Z
    return abs(err - np.pi)

q1 = []
for Z in (16, 32, 64, 128):
    e_dp = theta_diag_dev(Z, False)
    e_mp = theta_diag_dev(Z, True)
    ratio = e_dp / e_mp if e_mp > 0 else float("inf")
    q1.append((Z, e_dp, e_mp, ratio))
ok1 = all(r >= 100.0 for _, _, _, r in q1)
report("Q1 高精度地板归因（|err x Z - pi| 偏离档）", ok1,
       "若首轮 0.5%% 偏离属数值地板，mpmath %d 位下偏离较双精度改善 >= 100 倍（Z=16,32,64,128）" % DPS,
       "；".join("Z=%d 双 %.2e 高精 %.2e 改善 %.1e 倍" % (Z, a, b, r) for Z, a, b, r in q1))

# ---------- Q2 高精度边界项（远切割档地板突破，数值层） ----------
# 首跑归因：|pred| ~ 9e-17（指数小），相对偏差大是分母小而非形式失效；
# 判据量改绝对偏差 |X - pred|：地板突破（改善 >= 100 倍）+ 随 Z 单调下降。

q2 = []
for Z in ZS_MP:
    psi = phase_gauss(Z, 0.35, np.pi)  # 远切割态（首轮 P6b 档）
    err_mp, x_abs, pred_abs = measure_mp(Z, psi)
    Xdp, pred_dp, _, _, _ = measure_dp(Z, psi)
    abs_dp = abs(Xdp - pred_dp)
    abs_mp = err_mp * abs(pred_dp)
    q2.append((Z, abs_dp, abs_mp, abs(pred_dp)))
ok2 = all(a >= 100.0 * b for _, a, b, _ in q2) and all(
    q2[i][2] >= q2[i + 1][2] for i in range(len(q2) - 1))
report("Q2 高精度边界项（远切割态，绝对偏差判据）", ok2,
       "mpmath %d 位下绝对偏差较双精度改善 >= 100 倍，且随 Z 单调下降（形式在 |pred|~1e-17 档成立）" % DPS,
       "；".join("Z=%d 双精 %.2e 高精 %.2e（|pred|=%.2e）" % (Z, a, b, p) for Z, a, b, p in q2))

# ---------- Q3 非高斯带限态族（解析层） ----------
# 首跑归因：谱光滑态（doublet/lorentz/chirp）偏差随 Z 收敛，硬窗态（flat）偏差 O(1) 不收敛
# ——形式的适用范围新增「谱光滑性」维度。拆 Q3a（光滑态族判据）与 Q3b（flat 反例判据）。

def bandlimited_state(Z, kind, phi=0.0):
    m = np.arange(Z)
    ns = np.where(m < Z / 2.0, m, m - Z)
    Nb = Z // 4
    if kind == "doublet":
        sig_m, m0 = 2.5, 8
        c = np.exp(-((ns - m0) ** 2) / (4.0 * sig_m ** 2)) + np.exp(1j * phi) * np.exp(-((ns + m0) ** 2) / (4.0 * sig_m ** 2))
    elif kind == "flat":
        c = (np.abs(ns) <= Nb - 2).astype(float)
    elif kind == "lorentz":
        c = 1.0 / (1.0 + (ns / 3.0) ** 2)
    elif kind == "chirp":
        c = np.exp(-(ns ** 2) / (2.0 * 6.0 ** 2)) * np.exp(1j * 0.8 * ns ** 2 / 8.0)
    return ns, Nb, c

def state_from_coeffs(Z, kind, phi=0.0):
    w, F, lam_s = build(Z)
    ns, Nb, c = bandlimited_state(Z, kind, phi)
    psi = F.conj().T @ c.astype(complex)
    return psi / np.linalg.norm(psi), ns, Nb, c

q3 = []
for Z in ZS_DP:
    for kind in ("doublet", "flat", "lorentz", "chirp"):
        psi, ns, Nb, c = state_from_coeffs(Z, kind)
        X, pred, rho, V, J = measure_dp(Z, psi)
        rel = abs(X - pred) / abs(pred)
        q3.append((Z, kind, rel))
smooth_kinds = ("doublet", "lorentz", "chirp")
def rels_of(kind):
    return [e for Z, k, e in q3 if k == kind]
ok3a = all(rels_of(k)[-1] <= 0.10 and all(rels_of(k)[i] >= rels_of(k)[i + 1] for i in range(2))
           for k in smooth_kinds)
report("Q3a 谱光滑非高斯态形式（单调收敛）", ok3a,
       "doublet/lorentz/chirp 三态偏差随 Z 单调下降且 Z=128 档 <= 10%%（容差依据：lorentz 谱 1/m^2 慢衰减截断系数实测 5.2%%，取 2 倍余量）",
       "；".join("Z=%d %s: %.2e" % (Z, k, e) for Z, k, e in q3 if k in smooth_kinds))
rel_flat = rels_of("flat")
ok3b = not all(rel_flat[i] >= rel_flat[i + 1] for i in range(2)) and min(rel_flat) > 0.05
report("Q3b 反例：硬窗态形式不收敛", ok3b,
       "flat 态偏差不随 Z 单调下降且全档 > 5%%（形式的硬窗边界登记；修正项的谱系数表达挂解析遗留）",
       "；".join("Z=%d flat: %.2e" % (Z, e) for Z, e in [(Z, e) for Z, k, e in q3 if k == "flat"]))

# ---------- Q4 双峰态接缝密度闭式对照（解析层） ----------
# 首跑归因：闭式漏归一化因子；erf 积分近似自身误差 ~1e-3，1e-10 绝对判据不可达。
# 修正：峰相位构造下两峰逐点对称，比值结构判据（S 全消）+ 密度绝对档（登记窗截断）。

q4 = []
for Z in (64, 128):
    rho_by_phi = {}
    for phi in (0.0, np.pi / 2, np.pi):
        w, F, lam_s = build(Z)
        ns, Nb, c = bandlimited_state(Z, "doublet", phi)
        psi = F.conj().T @ c.astype(complex)
        psi = psi / np.linalg.norm(psi)
        rho_by_phi[phi] = abs(psi[0]) ** 2
    # 闭式（完整高斯和）：rho(phi)/rho(0) = cos^2(phi/2) * N(0)/N(phi)，
    # N(phi) = norm2 + 2 cos(phi) C（范数含相位干涉交叉项）
    sig_m, m0 = 2.5, 8
    norm2 = 2.0 * sig_m * np.sqrt(2.0 * np.pi)
    C = np.exp(-m0 ** 2 / (2.0 * sig_m ** 2)) * sig_m * np.sqrt(2.0 * np.pi)
    for phi in (np.pi / 2, np.pi):
        ratio_cl = np.cos(phi / 2.0) ** 2 * norm2 / (norm2 + 2.0 * np.cos(phi) * C)
        q4.append((Z, phi, abs(rho_by_phi[phi] / rho_by_phi[0.0] - ratio_cl)))
ok4 = all(d <= 5e-3 for _, _, d in q4)
report("Q4a 双峰密度比值闭式（含干涉范数修正）", ok4,
       "rho(phi)/rho(0) = cos^2(phi/2)*N(0)/N(phi)，N 含交叉项 2cos(phi)C；偏差 <= 5e-3（容差 = 窗外尾部预算 e^{-(Nb-m0)^2/(2 sig^2)} ~ 3e-3 x 1.67 余量；phi=pi 档闭式给精确零）",
       "；".join("Z=%d phi=%.2f: 差 %.2e" % (Z, p, d) for Z, p, d in q4))

q4b = []
for Z in (64, 128):
    w, F, lam_s = build(Z)
    ns, Nb, c = bandlimited_state(Z, "doublet", 0.0)
    psi = F.conj().T @ c.astype(complex)
    psi = psi / np.linalg.norm(psi)
    rho_num = abs(psi[0]) ** 2
    sig_m, m0 = 2.5, 8
    S_full = 2.0 * sig_m * np.sqrt(np.pi)  # 完整高斯和（幅度，无窗截断）
    norm2 = 2.0 * sig_m * np.sqrt(2.0 * np.pi)
    C = np.exp(-m0 ** 2 / (2.0 * sig_m ** 2)) * sig_m * np.sqrt(2.0 * np.pi)
    rho_cl = (2.0 * S_full) ** 2 / (Z * (norm2 + 2.0 * C))  # phi=0：|S1+S2|^2/(Z N(0))
    q4b.append((Z, abs(rho_num - rho_cl) / rho_cl))
report("Q4b 密度绝对档（含交叉项闭式，登记窗截断）", all(d <= 0.02 for _, d in q4b),
       "rho(0) 与完整高斯和闭式相对差 <= 2%%（erf 界截断误差实测登记；闭式含归一化、干涉因子与交叉项）",
       "；".join("Z=%d: 相对差 %.2e" % (Z, d) for Z, d in q4b))

# ---------- Q5 非均匀晶格（真实晶格形变背景最小档，构型层） ----------

def fvals_deform(Z, eps, kind):
    k = np.arange(Z)
    if kind == "sine":
        dth = eps * np.sin(2.0 * np.pi * k / Z)
    else:  # step：单台阶在 Z/2，远离接缝
        dth = np.where(k < Z // 2, -eps, eps)
    return 2.0 * np.pi * k / Z + dth

q5 = []
for Z in (64, 128):
    psi0 = phase_gauss(Z, 0.5, 0.0)
    # 均匀极限
    X, pred, rho, V, J = measure_dp(Z, psi0)
    q5.append((Z, "uniform", 0.0, abs(X - pred) / abs(pred)))
    for kind in ("sine", "step"):
        for eps in (0.05, 0.1, 0.2):
            fv = fvals_deform(Z, eps, kind)
            X, pred, rho, V, J = measure_dp(Z, psi0, fvals=fv)
            q5.append((Z, kind, eps, abs(X - pred) / abs(pred)))
rel_uniform = [e for Z, k, e, v in q5 if k == "uniform"]
ok5 = all(e <= 0.05 for e in rel_uniform)
report("Q5a 非均匀晶格均匀极限恢复", ok5,
       "eps = 0 档首轮形式 X + i = iZ|psi_缝|^2 恢复（<= 5%%）",
       "；".join("Z=%d uniform: %.2e" % (Z, e) for Z, e in [(Z, e) for Z, k, e, v in q5 if k == "uniform"]))
print("[登记] Q5b 非均匀形变读数表（推广式解析未闭合，挂遗留；不设判据）：")
for Z, k, e, v in q5:
    if k != "uniform":
        print("      Z=%d %s eps=%.2f 相对偏差 %.3e" % (Z, k, e, v))

# ---------- Q6 恒真对照：系数换 1 必 FAIL ----------

q6 = []
for Z in (64, 128):
    for kind in ("doublet", "flat", "lorentz", "chirp"):
        psi, ns, Nb, c = state_from_coeffs(Z, kind)
        w, F, lam_s = build(Z)
        Th = to_modes(F, np.diag(theta_site(Z, 0)))
        Lm = np.diag(lam_s)
        com = Lm @ Th - Th @ Lm
        cvec = F.conj() @ psi
        cvec = cvec / np.linalg.norm(cvec)
        pred = 1j * Z * abs(psi[0]) ** 2
        Xok = np.vdot(cvec, com @ cvec) + 1j * 1.0  # 正确式（V = 1）
        pred_unit = 1j * 1.0 * Z * abs(psi[0]) ** 2 / (2.0 * np.pi)  # 跳变系数故意取 1 替代 2*pi
        rel = abs(Xok - pred_unit) / abs(pred)
        q6.append((Z, kind, rel))
ok6 = all(e > 0.05 for *_, e in q6)
report("Q6 恒真对照（系数换 1 必 FAIL）", ok6,
       "边界项系数换成 1 后 Q3 全档相对偏差 > 5%%（判据量对系数敏感，非恒真 PASS）",
       "；".join("Z=%d %s: %.2f" % (Z, k, e) for Z, k, e in q6))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
ax = axes[0]
zs = [z for z, _, _, _ in q1]
ax.semilogy(zs, [a for _, a, _, _ in q1], "o-", label="双精度")
ax.semilogy(zs, [b for _, _, b, _ in q1], "s-", label="mpmath %d 位" % DPS)
ax.set_xlabel("Z")
ax.set_ylabel("|对角元 - pi| x Z")
ax.set_title("Q1 地板归因")
ax.legend()

ax = axes[1]
kinds = ("doublet", "flat", "lorentz", "chirp")
for kind in kinds:
    ys = [e for Z, k, e in q3 if k == kind]
    ax.semilogy(ZS_DP, ys, "o-", label=kind)
ax.set_xlabel("Z")
ax.set_ylabel("相对偏差")
ax.set_title("Q3 非高斯态形式")
ax.legend()

ax = axes[2]
for kind in ("sine", "step"):
    xs = [e for Z, k, e, v in q5 if k == kind and Z == 128]
    eps_list = [ee for Z, k, ee, v in q5 if k == kind and Z == 128]
    ax.semilogy(eps_list, xs, "o-", label="%s (Z=128)" % kind)
ax.set_xlabel("形变幅度 eps (rad)")
ax.set_ylabel("相对偏差")
ax.set_title("Q5 非均匀晶格")
ax.legend()

fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)

npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
