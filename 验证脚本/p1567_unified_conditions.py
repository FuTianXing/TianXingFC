# -*- coding: utf-8 -*-
r"""
p1567_unified_conditions.py

选档权重三条件统一表述（第 1567 号）：折叠份额与谱尾衰减的两组机制。
判据 U1 至 U4 见 理论攻坚/选档权重三条件统一表述攻坚计划：折叠份额与谱尾衰减的两组机制.md。

假设检验：
  机制甲（折叠）：环上谱须周期化和；不周期化时残差由折叠份额 eta 刻画。
      接缝零档 p00 ~ eta^2；折叠分布差 L1 ~ eta^1。
  机制乙（谱尾衰减）：边界项形式的修正项收敛速率由谱尾衰减率定，与折叠无关。
  分离实验：构型 X（内部硬窗，eta=0 而边界项不收敛）对 构型 Y（边界高斯，eta>0 而边界项收敛）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1567_unified_conditions.png"
ZS = (32, 64, 128)
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def build(Z):
    w = np.exp(2j * np.pi / Z)
    F = np.array([[w ** (-m * j) for j in range(Z)] for m in range(Z)], dtype=complex) / np.sqrt(Z)
    M = np.rint(np.fft.fftfreq(Z) * Z)
    return F, M


def psi_of(F, c):
    psi = F.conj().T @ c.astype(complex)
    return psi / np.linalg.norm(psi)


def gauss_pair(Z, m0, s, phi=np.pi):
    _, M = build(Z)
    A = np.exp(-((M - m0) ** 2) / (4.0 * s ** 2))
    B = np.exp(-((M + m0) ** 2) / (4.0 * s ** 2))
    return A + np.exp(1j * phi) * B


def periodic(c_func, Z, n_rep=4):
    """周期化和：c_per(m) = sum_n c(m + nZ)。c_func 接受带符号动量数组。"""
    M = np.rint(np.fft.fftfreq(Z) * Z)
    out = np.zeros(Z, dtype=complex)
    for n in range(-n_rep, n_rep + 1):
        out += c_func(M + n * Z)
    return out


def eta_of(Z, m0, s):
    """折叠份额：边界单元素差 / 环内总质量。"""
    _, M = build(Z)
    A = np.exp(-((M - m0) ** 2) / (4.0 * s ** 2))
    d = abs(A[np.argmax(M)] - A[np.argmin(M)])
    tot = np.sum(A)
    return float(d / tot)


def boundary_resid(Z, c):
    """边界项形式残差：|X - pred| / |pred|，承第 1511 号 measure 口径。
    注：Th 必须变换到模空间（to_modes = F^H diag F^T），首跑漏此步致残差全档 ~0.95 的归因。"""
    F, M = build(Z)
    th = 2.0 * np.pi * np.arange(Z) / Z
    Th = F.conj() @ np.diag(th) @ F.T
    Lm = np.diag((-M).astype(float))  # 带符号提升 lam = -n_s（承第 1511 号 build 口径）
    com = Lm @ Th - Th @ Lm
    cvec = c / np.linalg.norm(c)
    psi = psi_of(F, c)
    X = np.vdot(cvec, com @ cvec) + 1j
    pred = 1j * Z * abs(psi[0]) ** 2
    return float(abs(X - pred) / abs(pred))


def phase_gauss(Z, sig, theta0=0.0):
    """站点相位高斯（承第 1511 号）：站点侧光滑、谱单峰；物理固定 sigma_theta。"""
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = th - theta0
    psi = np.zeros(Z, dtype=complex)
    for j in (-1, 0, 1):
        psi = psi + np.exp(-((d - 2.0 * np.pi * j) ** 2) / (4.0 * sig ** 2))
    return psi / np.linalg.norm(psi)


def eta_site_gauss(Z, sig):
    """相位高斯的折叠份额：谱在 Z/2 处与峰值比（谱宽 sigma_m = Z/(4 pi sig)）。"""
    sm_ = Z / (4.0 * np.pi * sig)
    return float(np.exp(-(Z / 2.0) ** 2 / (4.0 * sm_ ** 2)))


# ---------- 冒烟：周期化恒等式 ----------

sm = []
for Z in ZS:
    cb = lambda mm, z=Z: gauss_pair(z, z // 8, 2.5 * z / 64.0, np.pi)(mm) if False else None
    # 直接构造周期化和版（φ=π，双峰）
    M = np.rint(np.fft.fftfreq(Z) * Z)
    m0 = Z // 8
    s = 2.5 * Z / 64.0
    def cfun(mm):
        A = np.exp(-((mm - m0) ** 2) / (4.0 * s ** 2))
        B = np.exp(-((mm + m0) ** 2) / (4.0 * s ** 2))
        return A - B
    cp = periodic(cfun, Z)
    F, _ = build(Z)
    psi_p = psi_of(F, cp)
    sm.append((Z, float(abs(psi_p[0]) ** 2)))
oksm = all(v <= 1e-30 for _, v in sm)
report("冒烟：周期化和后接缝零档恒为零", oksm,
       "三档 Z 上周期化和实现的 p00 <= 1e-30（反对称全环求和恒等）",
       "；".join("Z=%d p00=%.1e" % (Z, v) for Z, v in sm))

# ---------- U1 标度律：p00 ~ eta^2 ----------

u1 = []
for Z, m0, s in ((32, 12, 2.5), (32, 10, 2.0), (32, 8, 2.5), (32, 6, 2.0)):
    F, M = build(Z)
    c = gauss_pair(Z, m0, s, np.pi)
    psi = psi_of(F, c)
    p00 = float(abs(psi[0]) ** 2)
    eta = eta_of(Z, m0, s)
    u1.append((Z, m0, s, eta, p00))
xs = np.log([e for *_, e, _ in u1])
ys = np.log([p for *_, p in u1])
slope1 = float(np.polyfit(xs, ys, 1)[0])
ratios = [p / e ** 2 for *_, e, p in u1]
ok1 = 1.5 <= slope1 <= 3.0 and all(5e-3 <= r <= 0.3 for r in ratios)
report("U1 接缝零档 p00 ~ eta^2（机制甲）", ok1,
       "四档高斯谱（eta in [1e-3, 0.2]）：log-log 斜率 in [1.5,3]（期望 2）；p00/eta^2 in [5e-3,0.3]",
       "斜率 %.2f；比值 %s" % (slope1, "、".join("%.3f" % r for r in ratios)))

# ---------- U2 折叠分布差 L1 ~ eta ----------

u2 = []
for Z, m0, s in ((32, 12, 2.5), (32, 10, 2.0), (32, 8, 2.5), (32, 6, 2.0)):
    F, M = build(Z)
    c_raw = gauss_pair(Z, m0, s, np.pi)
    def cfun(mm, _m0=m0, _s=s):
        A = np.exp(-((mm - _m0) ** 2) / (4.0 * _s ** 2))
        B = np.exp(-((mm + _m0) ** 2) / (4.0 * _s ** 2))
        return A - B
    c_per = periodic(cfun, Z)
    p_raw = np.abs(psi_of(F, c_raw)) ** 2
    p_per = np.abs(psi_of(F, c_per)) ** 2
    l1 = float(np.sum(np.abs(p_raw - p_per)))
    eta = eta_of(Z, m0, s)
    u2.append((Z, m0, s, eta, l1))
xs2 = np.log([e for *_, e, _ in u2])
ys2 = np.log([l for *_, l in u2])
slope2 = float(np.polyfit(xs2, ys2, 1)[0])
ok2 = 0.5 <= slope2 <= 1.5
report("U2 折叠分布差 L1 ~ eta（机制甲，第二量）", ok2,
       "同四档：log L1 vs log eta 斜率 in [0.5,1.5]（期望 1）",
       "斜率 %.2f；读数 %s" % (slope2, "、".join("eta=%.1e L1=%.1e" % (e, l) for *_, e, l in u2)))

# ---------- U3 机制分离（核心） ----------

# 构型 X：内部硬窗（物理固定：窗宽 Z/4-2，不触边界），eta = 0
# 构型 Y：站点相位高斯（物理固定 sigma_theta = 0.5，承第 1511 号 Q3a），eta 为常数小量
X, Y = [], []
for Z in ZS:
    M = np.rint(np.fft.fftfreq(Z) * Z)
    Mw = Z // 4 - 2
    cX = (np.abs(M) <= Mw).astype(float)
    etaX = float(abs(cX[np.argmax(M)] - cX[np.argmin(M)]) / np.sum(np.abs(cX)))
    rX = boundary_resid(Z, cX)
    X.append((Z, etaX, rX))
    psiY = phase_gauss(Z, 0.5, 0.0)
    cY = F_conv(Z, psiY) if False else None
    # 站点 -> 模系数
    F, _ = build(Z)
    cY = F.conj() @ psiY
    etaY = eta_site_gauss(Z, 0.5)
    rY = boundary_resid(Z, cY)
    Y.append((Z, etaY, rY))

ratioX = X[0][2] / X[-1][2]
ratioY = Y[0][2] / Y[-1][2]
ok3 = (all(e <= 1e-30 for _, e, _ in X)
       and ratioX < 0.8
       and all(e > 0 for _, e, _ in Y)
       and ratioY >= 3.0)
report("U3 机制分离：折叠与谱尾衰减独立", ok3,
       "构型 X（内部硬窗）：eta = 0（<=1e-30）而残差比 < 0.8（不收敛，第 1511 号 Q3b 方向）；构型 Y（站点相位高斯，sigma=0.5 物理固定）：eta > 0（常数小量）而残差比 >= 3（收敛，Q3a 方向）——eta 大小不预测收敛性",
       "X：" + "；".join("Z=%d eta=%.0e 残差=%.2e" % (Z, e, r) for Z, e, r in X) + "，比 %.2f" % ratioX
       + "；Y：" + "；".join("Z=%d eta=%.1e 残差=%.2e" % (Z, e, r) for Z, e, r in Y) + "，比 %.2f" % ratioY)

# ---------- U4 正对照与恒真 ----------

# (a) 周期化和实现 p00 恒为零（已由冒烟承载）；(b) 折叠实现 p00 与 eta 同向变（U1 已示）
# 此处补：把 eta 换成常数（忽略折叠）的预测必 FAIL
eta_const = float(np.mean([e for *_, e, _ in u1]))
pred_const = [eta_const ** 2 * 1.0] * len(u1)
l1_bad = float(np.mean([abs(p - pc) / max(p, 1e-30) for (*_, p), pc in zip(u1, pred_const)]))
ok4 = l1_bad > 0.5
report("U4 恒真对照（忽略折叠的常数预测必 FAIL）", ok4,
       "以 eta 均值平方作常数预测，对四档 p00 的平均相对偏差 > 0.5",
       "平均相对偏差 %.1f" % l1_bad)

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

ax = axes[0]
ax.loglog([e for *_, e, _ in u1], [p for *_, p in u1], "o-", label="p00 实测")
ee = np.array([e for *_, e, _ in u1])
ax.loglog(ee, ee ** 2 * 0.05, "--", label="eta^2 x 0.05（斜率 2 参考）")
ax.set_xlabel("eta")
ax.set_ylabel("p00")
ax.set_title("U1 接缝零档 ~ eta^2")
ax.legend(fontsize=8)

ax = axes[1]
ax.loglog([e for *_, e, _ in u2], [l for *_, l in u2], "s-", label="L1 实测")
ee2 = np.array([e for *_, e, _ in u2])
ax.loglog(ee2, ee2 * 1.0, "--", label="eta（斜率 1 参考）")
ax.set_xlabel("eta")
ax.set_ylabel("L1(raw, per)")
ax.set_title("U2 折叠分布差 ~ eta")
ax.legend(fontsize=8)

ax = axes[2]
zs = [Z for Z, _, _ in X]
ax.loglog(zs, [r for _, _, r in X], "o-", label="X 内部硬窗（eta=0，不收敛）")
ax.loglog(zs, [r for _, _, r in Y], "s-", label="Y 相位高斯（eta 常数小量）")
ax.set_xlabel("Z")
ax.set_ylabel("边界项残差")
ax.set_title("U3 机制分离")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
