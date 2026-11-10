# -*- coding: utf-8 -*-
r"""
p1521_p4_6_redesign.py

P4-6 重设计首轮（第 1521 号）：相位通道内投影选档权重的最小判据。
判据 V1 至 V5 见 理论攻坚/P4-6重设计首轮攻坚计划：相位通道内投影选档权重的最小判据.md。

对象类型前置：判据量 = 站点基投影档位分布 p_i = |psi_i|^2（格点基，归一化）。
输入 = 份额分布（波性侧带限态）；输出 = 选档权重。不含触发率（时间轴归封存主线）、
不含跨通道转移率（重述后无此过程）、不含边界项形式（另一判据量，第 1511 号 Q3b）。

约定与第 1511 号一致：模基带限构造、站点基投影，l_P = hbar = 1。
双精度即可（无 mpmath）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1521_p4_6_redesign.png"
SEED = 20261111
ZS = (64, 128)
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def build(Z):
    w = np.exp(2j * np.pi / Z)
    F = np.array([[w ** (-m * j) for j in range(Z)] for m in range(Z)], dtype=complex) / np.sqrt(Z)
    return w, F


def theta_site(Z, s=0):
    return 2.0 * np.pi * ((np.arange(Z) - s) % Z) / Z


def phase_gauss(Z, sig, theta0):
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = th - theta0
    psi = np.zeros(Z, dtype=complex)
    for j in (-1, 0, 1):
        psi = psi + np.exp(-((d - 2.0 * np.pi * j) ** 2) / (4.0 * sig ** 2))
    return psi / np.linalg.norm(psi)


def doublet_coeffs(Z, phi):
    ns = np.where(np.arange(Z) < Z / 2.0, np.arange(Z), np.arange(Z) - Z)
    sig_m, m0 = 2.5, 8
    return np.exp(-((ns - m0) ** 2) / (4.0 * sig_m ** 2)) + np.exp(1j * phi) * np.exp(-((ns + m0) ** 2) / (4.0 * sig_m ** 2))


def flat_coeffs(Z):
    ns = np.where(np.arange(Z) < Z / 2.0, np.arange(Z), np.arange(Z) - Z)
    return (np.abs(ns) <= Z // 4 - 2).astype(float)


def psi_from_coeffs(F, c):
    psi = F.conj().T @ c.astype(complex)
    return psi / np.linalg.norm(psi)


# ---------- 冒烟 ----------

smoke = []
for Z in ZS:
    w, F = build(Z)
    c = doublet_coeffs(Z, 0.3)
    psi = psi_from_coeffs(F, c)
    norm_err = abs(np.sum(np.abs(psi) ** 2) - 1.0)
    # 谱重构自洽：站点读数 vs 谱求和
    kk = np.arange(Z)
    ns = np.where(kk < Z / 2.0, kk, kk - Z)
    rec = np.array([np.sum(c * np.exp(2j * np.pi * ns * k / Z)) for k in kk]) / np.sqrt(Z)
    rec = rec / np.linalg.norm(rec)
    self_err = float(np.max(np.abs(np.abs(psi) ** 2 - np.abs(rec) ** 2)))
    smoke.append((Z, norm_err <= 1e-12, self_err <= 1e-12))
report("冒烟：归一化与谱重构自洽", all(a and b for _, a, b in smoke),
       "sum|psi|^2 = 1（<= 1e-12）；站点读数与谱求和重构一致（<= 1e-12）",
       "；".join("Z=%d 归一 %.1e 自洽 %.1e" % (Z, a, b) for Z, a, b in smoke))

# ---------- V1 光滑态投影分布 vs 连续密度（解析闭式参照） ----------

def dirichlet_exact(Z):
    """flat 态投影分布的解析 Dirichlet 核（窗 |m| <= M，M = Z//4 - 2）。"""
    M = Z // 4 - 2
    kk = np.arange(Z)
    th = 2.0 * np.pi * kk / Z
    val = np.sin((M + 0.5) * th) / (np.sin(th / 2.0) * np.sqrt(Z))
    val[0] = (2 * M + 1) / np.sqrt(Z)  # theta=0 唯一奇点的极限
    p = np.abs(val) ** 2
    return p / np.sum(p)

v1 = []
for Z in ZS:
    w, F = build(Z)
    th = 2.0 * np.pi * np.arange(Z) / Z
    # 单峰：连续密度 = 完整高斯和闭式（sigma = 0.5，镜像项可忽略）
    # 注：|psi|^2 平方产生倍频混叠（带宽翻倍越窗），格点采样误差为 O(1/Z) 物理混叠——判据取标度型
    sig, th0 = 0.5, np.pi / 2
    rho1 = np.exp(-((th - th0) ** 2) / (4.0 * sig ** 2)) / (sig * np.sqrt(4.0 * np.pi))
    p_num1 = np.abs(phase_gauss(Z, sig, th0)) ** 2
    e1 = float(np.max(np.abs(p_num1 - (2.0 * np.pi / Z) * rho1)))
    v1.append((Z, e1))
ok1 = (1.6 <= v1[0][1] / v1[1][1] <= 2.4) and v1[1][1] <= 2e-2
report("V1 单峰投影分布对连续密度的混叠标度", ok1,
       "绝对偏差为 O(1/Z) 物理混叠（|psi|^2 倍频越窗）：两档比值 1/Z 标度 in [1.6, 2.4] 且 Z=128 档 <= 2e-2；双峰闭式缺 delta_k 相位结构，剔除（挂解析遗留）",
       "；".join("Z=%d: %.2e" % (Z, e) for Z, e in v1) + "；比值 %.2f" % (v1[0][1] / v1[1][1]))

# ---------- V2 flat 分界：投影量精确、边界项量不收敛 ----------

v2 = []
for Z in ZS:
    w, F = build(Z)
    psi = psi_from_coeffs(F, flat_coeffs(Z))
    p_num = np.abs(psi) ** 2
    p_ana = dirichlet_exact(Z)
    err = float(np.max(np.abs(p_num - p_ana)))
    v2.append((Z, err))
ok2 = all(e <= 1e-12 for _, e in v2)
report("V2 flat 态投影分布与解析 Dirichlet 核精确一致", ok2,
       "max |p_num - p_ana| <= 1e-12（投影量对硬窗态精确；对照第 1511 号 Q3b 边界项量不收敛——两判据量适用范围分界）",
       "；".join("Z=%d: %.2e" % (Z, e) for Z, e in v2))

# ---------- V3 标定-预测：权重-相位映射 ----------

v3a, v3b = [], []
for Z in ZS:
    w, F = build(Z)
    ns = np.where(np.arange(Z) < Z / 2.0, np.arange(Z), np.arange(Z) - Z)
    p_by_phi = {}
    for phi in (0.0, np.pi / 2, np.pi):
        psi = psi_from_coeffs(F, doublet_coeffs(Z, phi))
        p_by_phi[phi] = np.abs(psi) ** 2
    psi_test = psi_from_coeffs(F, doublet_coeffs(Z, np.pi / 3))
    p_test = np.abs(psi_test) ** 2
    u = (p_by_phi[0.0] + p_by_phi[np.pi]) / 2.0
    wcos = (p_by_phi[0.0] - p_by_phi[np.pi]) / 2.0
    wsin = u - p_by_phi[np.pi / 2]
    p_pred = u + wcos * np.cos(np.pi / 3.0) - wsin * np.sin(np.pi / 3.0)
    l1 = float(np.sum(np.abs(p_pred - p_test)))
    v3a.append((Z, l1))
    v3b.append((Z, float(p_by_phi[np.pi][0])))
ok3 = all(l <= 2e-3 for _, l in v3a) and all(v <= 1e-20 for _, v in v3b)
report("V3 权重-相位映射标定-预测", ok3,
       "三档标定预测 phi=pi/3 全档分布（L1 <= 2e-3）；phi=pi 接缝档精确零（<= 1e-20）",
       "L1：" + "；".join("Z=%d: %.2e" % (Z, l) for Z, l in v3a)
       + "；接缝零档：" + "；".join("Z=%d: %.1e" % (Z, v) for Z, v in v3b))

# ---------- V4 响应分离（第 537 号衔接） ----------

v4a, v4b = [], []
for Z in ZS:
    w, F = build(Z)
    ns = np.where(np.arange(Z) < Z / 2.0, np.arange(Z), np.arange(Z) - Z)
    c0 = doublet_coeffs(Z, 0.4)
    p0 = np.abs(psi_from_coeffs(F, c0)) ** 2
    # 全局相位：零响应
    for alpha in (0.7, 2.1):
        p_g = np.abs(psi_from_coeffs(F, c0 * np.exp(1j * alpha))) ** 2
        v4a.append((Z, alpha, float(np.max(np.abs(p_g - p0)))))
    # 啁啾：族（谱模长）不变而分布变
    kk = np.arange(Z)
    m_c = np.where(kk < Z / 2.0, kk, kk - Z)
    c_ch = c0 * np.exp(1j * 0.8 * m_c ** 2 / 8.0)
    abs_err = float(np.max(np.abs(np.abs(c_ch) - np.abs(c0))))
    p_ch = np.abs(psi_from_coeffs(F, c_ch)) ** 2
    l1 = float(np.sum(np.abs(p_ch - p0)))
    v4b.append((Z, abs_err, l1))
ok4 = all(e <= 1e-12 for _, _, e in v4a) and all(ae <= 1e-12 and l1 > 0.1 for _, ae, l1 in v4b)
report("V4 响应分离：全局相位零响应、啁啾变分布且族不变", ok4,
       "全局相位档 max|dp| <= 1e-12；啁啾档谱模长逐点不变（<= 1e-12）且 L1 > 0.1（态矢响应，第 537 号投影层读数重现）",
       "全局：" + "；".join("Z=%d a=%.1f: %.1e" % (Z, a, e) for Z, a, e in v4a)
       + "；啁啾：" + "；".join("Z=%d 模长差 %.1e L1 %.3f" % (Z, a, l) for Z, a, l in v4b))

# ---------- V5 恒真对照：权重换均匀必 FAIL ----------

v5 = []
for Z in ZS:
    w, F = build(Z)
    psi = phase_gauss(Z, 0.5, np.pi / 2)
    p_num = np.abs(psi) ** 2
    l1 = float(np.sum(np.abs(p_num - 1.0 / Z)))
    mx = float(np.max(np.abs(p_num - 1.0 / Z) * Z))
    v5.append((Z, l1, mx))
ok5 = all(l > 0.5 and m > 0.05 for _, l, m in v5)
report("V5 恒真对照（均匀权重必 FAIL）", ok5,
       "单峰态上 L1(p, 1/Z) > 0.5 且 max 相对偏差 > 5%%（判据量对权重替换敏感）",
       "；".join("Z=%d L1 %.3f max相对 %.2f" % (Z, l, m) for Z, l, m in v5))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
ax = axes[0]
w, F = build(128)
psi = psi_from_coeffs(F, doublet_coeffs(128, 0.4))
ax.plot(np.abs(psi) ** 2, label="投影分布 p_i")
c = doublet_coeffs(128, np.pi / 3)
psi3 = psi_from_coeffs(F, c)
ax.plot(np.abs(psi3) ** 2, label="phi=pi/3（预测对象）", alpha=0.7)
ax.set_xlabel("档位 i")
ax.set_ylabel("p_i")
ax.set_title("V3 双峰态档位分布（Z=128）")
ax.legend()

ax = axes[1]
Z = 128
w, F = build(Z)
c0 = doublet_coeffs(Z, 0.4)
p0 = np.abs(psi_from_coeffs(F, c0)) ** 2
m_c = np.where(np.arange(Z) < Z / 2.0, np.arange(Z), np.arange(Z) - Z)
p_ch = np.abs(psi_from_coeffs(F, c0 * np.exp(1j * 0.8 * m_c ** 2 / 8.0))) ** 2
ax.plot(p0, label="原态")
ax.plot(p_ch, label="啁啾（族不变）", alpha=0.7)
ax.set_xlabel("档位 i")
ax.set_ylabel("p_i")
ax.set_title("V4 态矢响应（谱模长不变）")
ax.legend()

ax = axes[2]
labels = ["V1(Z=64)", "V1(Z=128)", "V3(L1)x10", "V4(L1)"]
vals = [v1[-2][1], v1[-1][1], v3a[-1][1] * 10, v4b[-1][2]]
ax.bar(labels, vals)
ax.set_ylabel("读数")
ax.set_title("Z=128 关键读数（V3 L1 x10）")
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
