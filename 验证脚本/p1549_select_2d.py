# -*- coding: utf-8 -*-
r"""
p1549_select_2d.py

选档权重二维推广（第 1549 号）：环面标定-预测、可分离闭式与响应分离。
判据 D1 至 D4 见 理论攻坚/选档权重二维推广攻坚计划：环面标定-预测与可分离闭式.md。

对象类型前置：判据量 = 二维环面上的投影选档分布 p_ij = |<ij|Psi>|^2（Z x Z 格点基）。

装置：二维环面 Z x Z；二维傅里叶基 Psi = fft_1(ifft_0(C))（承一维约定），
动量谱 Lambda = fftfreq(Z)*Z（整数），演化 C -> C * exp(-i(Lam_m+Lam_n) t)。
双峰态沿 x：C_mn = exp(-[(m-m0)^2/(4 sx^2) + n^2/(4 sy^2)]) + e^{i phi} exp(-[(m+m0)^2/(4 sx^2) + n^2/(4 sy^2)])。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1549_select_2d.png"
ZS = (32, 64)
M0 = 8
SX = 2.5
SY = 3.0
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def mom(Z):
    return np.rint(np.fft.fftfreq(Z) * Z).astype(float)


def coeffs_2d(Z, phi, m0=M0, sx=SX):
    M = mom(Z)
    mx = M[:, None]
    my = M[None, :]
    A = np.exp(-((mx - m0) ** 2) / (4.0 * sx ** 2) - (my ** 2) / (4.0 * SY ** 2))
    B = np.exp(-((mx + m0) ** 2) / (4.0 * sx ** 2) - (my ** 2) / (4.0 * SY ** 2))
    return A + np.exp(1j * phi) * B


def psi_2d(C):
    """Psi = fft_1(ifft_0(C))（承一维约定，无额外归一因子）。"""
    return np.fft.fft(np.fft.ifft(C, axis=0), axis=1)


def evolve_2d(C, t):
    M = mom(C.shape[0])
    lam = M[:, None] + M[None, :]
    return C * np.exp(-1j * lam * t)


def prob(psi):
    p = np.abs(psi) ** 2
    return p / np.sum(p)


# ---------- 冒烟 ----------

sm = []
for Z in ZS:
    C = coeffs_2d(Z, 0.0)
    psi = psi_2d(C)
    p = prob(psi)
    sm.append((Z, abs(np.sum(p) - 1.0), abs(np.sum(np.abs(C) ** 2) - np.sum(np.abs(psi) ** 2))))
# 反相态（phi=pi）在接缝 (0,0) 处应近零、phi=0 处应最大
Z0 = 64
p0 = prob(psi_2d(coeffs_2d(Z0, 0.0)))
ppi = prob(psi_2d(coeffs_2d(Z0, np.pi)))
seam_ratio = float(ppi[0, 0] / p0[0, 0])
oksm = all(a <= 1e-12 and b <= 1e-10 for _, a, b in sm) and seam_ratio < 1e-3
report("冒烟：归一、酉性、反相态接缝相消", oksm,
       "两档 Z 归一与范数守恒（<=1e-12 / <=1e-10）；反相态接缝 (0,0) 密度比 phi=0 档 < 1e-3",
       "；".join("Z=%d 归一 %.1e 范数 %.1e" % (Z, a, b) for Z, a, b in sm)
       + "；接缝密度比 %.2e" % seam_ratio)

# ---------- D1 二维标定-预测（维度无关性，分离度分层） ----------
# 首跑归因：Z=32/m0=8/sx=2.5 时动量瓣与环 Z/2 边界分离仅 3.2 sigma（瓣尾跨边界回绕），
# 接缝零档退到 7e-6——这是结构的适用条件而非数值误差（分离度标尺由 D1b 立）。

def calib_predict_2d(Z, m0, sx, gtest=np.pi / 3):
    p_by = {}
    for g in (0.0, np.pi / 2, np.pi):
        p_by[g] = prob(psi_2d(coeffs_2d(Z, g, m0, sx)))
    u = (p_by[0.0] + p_by[np.pi]) / 2.0
    wc = (p_by[0.0] - p_by[np.pi]) / 2.0
    ws = u - p_by[np.pi / 2]
    pred = u + wc * np.cos(gtest) - ws * np.sin(gtest)
    tgt = prob(psi_2d(coeffs_2d(Z, gtest, m0, sx)))
    return float(np.sum(np.abs(pred - tgt))), float(p_by[np.pi][0, 0])

CASES = ((64, 8, 2.5, 1e-20, 2e-3), (32, 5, 1.5, 1e-12, 2e-3))  # (Z, m0, sx, 接缝容差, L1 容差)
d1 = []
for Z, m0, sx, tol_seam, tol_l1 in CASES:
    l1, seam = calib_predict_2d(Z, m0, sx)
    d1.append((Z, m0, sx, l1, seam, l1 <= tol_l1 and seam <= tol_seam))
ok1 = all(ok for *_, ok in d1)
report("D1a 二维标定-预测（分离充分档）", ok1,
       "档 A（Z=64,m0=8,sx=2.5，分离 9.6 sigma）接缝 <=1e-20 且 L1 <=2e-3；档 B（Z=32,m0=5,sx=1.5，7.3 sigma）接缝 <=1e-12 且 L1 <=2e-3",
       "；".join("Z=%d m0=%d L1=%.2e 接缝=%.1e" % (Z, m0, l, sm) for Z, m0, sx, l, sm, _ in d1))

# D1b 分离度标尺判据（本轮新维度）：p00 随分离度指数下降
scale = []
for Z, m0, sx in ((32, 8, 2.5), (32, 5, 1.5), (32, 4, 1.2), (64, 8, 2.5)):
    p00 = float(prob(psi_2d(coeffs_2d(Z, np.pi, m0, sx)))[0, 0])
    sep = (Z / 2.0 - m0) / sx
    scale.append((Z, m0, sx, sep, p00))
mono = all(scale[i][4] >= scale[i + 1][4] for i in range(len(scale) - 2) if True)  # 前四档单调用
# 显式单调：按分离度排序检验
by_sep = sorted(scale, key=lambda x: x[3])
mono = all(by_sep[i][4] >= by_sep[i + 1][4] for i in range(len(by_sep) - 1))
ok1b = mono and by_sep[-1][4] <= 1e-24 and by_sep[0][4] > 1e-8
report("D1b 分离度标尺（新适用维度）", ok1b,
       "接缝零档 p00 随「动量瓣与环 Z/2 边界分离度」单调下降（指数依赖）；10 sigma 档 <= 1e-24、3.2 sigma 档 > 1e-8（边界回绕的可判形态）",
       "；".join("Z=%d m0=%d sx=%.1f 分离%.1f sigma p00=%.2e" % (Z, m0, sx, sp, v) for Z, m0, sx, sp, v in by_sep))

# ---------- D2 二维可分离闭式（分离度分层） ----------

def closed_2d(Z, phi, m0, sx):
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = np.minimum(th, 2.0 * np.pi - th)
    ex = np.exp(-2.0 * sx ** 2 * d ** 2) * (1.0 + np.cos(2.0 * m0 * th - phi))
    ey = np.exp(-2.0 * SY ** 2 * d ** 2)
    p = ex[:, None] * ey[None, :]
    return p / np.sum(p)


d2 = []
for Z, m0, sx, tox in ((64, 8, 2.5, 3e-3), (32, 5, 1.5, 1e-2)):
    for phi in (0.0, np.pi / 3, np.pi):
        p_num = prob(psi_2d(coeffs_2d(Z, phi, m0, sx)))
        p_cl = closed_2d(Z, phi, m0, sx)
        d2.append((Z, phi, float(np.max(np.abs(p_num - p_cl))), tox))
ok2 = all(mx <= tox for _, _, mx, tox in d2)
report("D2 二维可分离闭式", ok2,
       "p_ij ∝ e^(-2sx^2 d_i^2)[1+cos(2 m0 th_i - phi)] * e^(-2sy^2 d_j^2)：档 A 判 max <=3e-3；档 B 判 <=1e-2（粗格点离散化预算：sx=1.5 时 x 包络 std ~1.3 格点）",
       "；".join("Z=%d phi=%.2f max=%.2e（容差 %.0e）" % (Z, p, a, t) for Z, p, a, t in d2))

# ---------- D3 响应分离（二维） ----------

d3a, d3b = [], []
for Z in ZS:
    C0 = coeffs_2d(Z, 0.4)
    p0 = prob(psi_2d(C0))
    # 全局相位：零响应
    err_g = 0.0
    for alpha in (0.7, 2.1):
        pg = prob(psi_2d(C0 * np.exp(1j * alpha)))
        err_g = max(err_g, float(np.max(np.abs(pg - p0))))
    d3a.append((Z, err_g))
    # 各向异性啁啾：只沿 y 动量打卷 / 只沿 x 打卷
    M = mom(Z)
    my = M[None, :]
    mx = M[:, None]
    for tag, ph in (("y", 0.8 * my ** 2 / 8.0), ("x", 0.8 * mx ** 2 / 8.0)):
        Cc = C0 * np.exp(1j * ph)
        fam_err = float(np.max(np.abs(np.abs(Cc) - np.abs(C0))))
        pc = prob(psi_2d(Cc))
        l1 = float(np.sum(np.abs(pc - p0)))
        d3b.append((Z, tag, fam_err, l1))
ok3 = all(e <= 1e-12 for _, e in d3a) and all(fe <= 1e-12 and l1 > 0.1 for _, _, fe, l1 in d3b)
report("D3 响应分离（二维，各向异性啁啾）", ok3,
       "全局相位零响应 <= 1e-12；两向各向异性啁啾谱模长不变（<=1e-12）而分布变（L1 > 0.1）",
       "全局：" + "；".join("Z=%d %.1e" % (Z, e) for Z, e in d3a)
       + "；啁啾：" + "；".join("Z=%d %s向 模长%.1e L1 %.3f" % (Z, t, f, l) for Z, t, f, l in d3b))

# ---------- D4 恒真对照（双件） ----------

Z = 64
C = coeffs_2d(Z, np.pi / 3)
p_t = prob(psi_2d(C))
# (a) 无干涉预测
p_by = {g: prob(psi_2d(coeffs_2d(Z, g))) for g in (0.0, np.pi)}
u = (p_by[0.0] + p_by[np.pi]) / 2.0
l1_bad = float(np.sum(np.abs(u - p_t)))
# (b) 忽略 y 结构的错误实现：x 边缘乘 1/Z（y 均匀）
px_edge = p_t.sum(axis=1) / np.sum(p_t.sum(axis=1))
p_bad2 = px_edge[:, None] * np.ones((1, Z)) / Z
l1_bad2 = float(np.sum(np.abs(p_bad2 - p_t)))
ok4 = l1_bad > 0.1 and l1_bad2 > 0.1
report("D4 恒真对照（双件）", ok4,
       "(a) 无干涉预测 L1 > 0.1；(b) 忽略 y 结构的错误实现（x 边缘乘 y 均匀）L1 > 0.1",
       "(a) L1=%.3f；(b) L1=%.3f" % (l1_bad, l1_bad2))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
Z = 64
p0 = prob(psi_2d(coeffs_2d(Z, 0.0)))
ppi = prob(psi_2d(coeffs_2d(Z, np.pi)))
im = axes[0].imshow(p0, origin="lower", aspect="auto")
axes[0].set_title("phi=0 分布（条纹峰在接缝）")
axes[0].set_xlabel("j (y)")
axes[0].set_ylabel("i (x)")
fig.colorbar(im, ax=axes[0], fraction=0.046)

im = axes[1].imshow(ppi, origin="lower", aspect="auto")
axes[1].set_title("phi=pi 分布（接缝相消）")
axes[1].set_xlabel("j (y)")
axes[1].set_ylabel("i (x)")
fig.colorbar(im, ax=axes[1], fraction=0.046)

ax = axes[2]
ax.plot(p0[:, Z // 2], label="phi=0 剖面 (j=Z/2)")
ax.plot(ppi[:, Z // 2], label="phi=pi 剖面 (j=Z/2)")
ax.set_xlabel("i (x)")
ax.set_ylabel("p")
ax.set_title("D2 沿 x 的条纹结构")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
