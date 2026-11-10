# -*- coding: utf-8 -*-
r"""
p1529_input_side_coupling.py

P4-6 输入侧对接轮（第 1529 号）：s0(D) 剖面族进标定-预测 + 双峰全档密度闭式补全。
判据 W1 至 W4 见 理论攻坚/P4-6输入侧对接攻坚计划：s0(D)剖面族进标定-预测与双峰闭式补全.md。

对象类型前置：判据量 = 两瓣叠加像态的投影选档分布 p_i（相位通道内，第 1521 号同款对象）。

模型内代表换算（计划 §一声明）：第 529 号份额剖面 sigma_x = 0.3 格距按比值等比放大取
sigma_x = 3 格距为模型内代表（形状族只依赖比值 D_sep/sigma_x，第 529 号 W1-3 支持），
五档比值 {0.5, 1, 2, 4, 8} 保持。两瓣态：c_m = env(m)*(e^{i D_th m/2} + e^{i gamma} e^{-i D_th m/2})/2。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1529_input_side_coupling.png"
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


def twolobe_coeffs(Z, sigma_x_grid, D_sep, gamma):
    """两瓣叠加像谱系数：env * 条纹调制。sigma_x_grid 格点、D_sep 格点、gamma 相对相位。"""
    kk = np.arange(Z)
    ns = np.where(kk < Z / 2.0, kk, kk - Z)
    sigma_m = Z / (4.0 * np.pi * sigma_x_grid)
    D_th = D_sep * 2.0 * np.pi / Z
    env = np.exp(-(ns ** 2) / (4.0 * sigma_m ** 2))
    return env * (np.exp(1j * D_th * ns / 2.0) + np.exp(1j * gamma) * np.exp(-1j * D_th * ns / 2.0)) / 2.0


def doublet_coeffs(Z, phi, sig_m=2.5, m0=8):
    kk = np.arange(Z)
    ns = np.where(kk < Z / 2.0, kk, kk - Z)
    return np.exp(-((ns - m0) ** 2) / (4.0 * sig_m ** 2)) + np.exp(1j * phi) * np.exp(-((ns + m0) ** 2) / (4.0 * sig_m ** 2))


def psi_from_coeffs(F, c):
    psi = F.conj().T @ c.astype(complex)
    return psi / np.linalg.norm(psi)


# ---------- 冒烟：两瓣态双峰与峰位 ----------

smoke = []
SIG_X = 3.0
for Z in ZS:
    w, F = build(Z)
    # 分层冒烟（对齐第 529 号 s_0 分层逻辑；峰位随干涉移动是形状族物理，不判峰位错）
    # 重叠档 r=0.5：gamma=0 单峰居中（argmax 距 0 <= 1 格点）
    psi0 = psi_from_coeffs(F, twolobe_coeffs(Z, SIG_X, 0.5 * SIG_X, 0.0))
    kmax0 = int(np.argmax(np.abs(psi0) ** 2))
    ok_overlap = min(kmax0, Z - kmax0) <= 1
    # 中间档 r=2.0：反相态两瓣心区密度 > 0.3 max（双瓣可见）
    psim = psi_from_coeffs(F, twolobe_coeffs(Z, SIG_X, 2.0 * SIG_X, np.pi))
    pm = np.abs(psim) ** 2
    c1, c2 = int(round(SIG_X)) % Z, int(round(Z - SIG_X)) % Z
    ok_mid = pm[c1] > 0.3 * pm.max() and pm[c2] > 0.3 * pm.max()
    # 分离档 r=8.0：反相态 argmax 距瓣心 <= 1 格点
    psis = psi_from_coeffs(F, twolobe_coeffs(Z, SIG_X, 8.0 * SIG_X, np.pi))
    ps = np.abs(psis) ** 2
    kmax8 = int(np.argmax(ps))
    c8 = int(round(4.0 * SIG_X)) % Z
    ok_sep = min(abs(kmax8 - c8), Z - abs(kmax8 - c8)) <= 1
    smoke.append((Z, ok_overlap and ok_mid and ok_sep))
oksm = all(a for _, a in smoke)
report("冒烟：分层峰位与可见性（对齐第 529 号形状族分层）", oksm,
       "重叠档 r=0.5：gamma=0 单峰居中（<= 1 格点）；中间档 r=2.0：反相态两瓣心区密度 > 0.3 max；分离档 r=8.0：反相态 argmax 距瓣心 <= 1 格点——峰位随干涉移动是形状族物理（首跑两次冒烟误判的归因）",
       "；".join("Z=%d: %s" % (Z, a) for Z, a in smoke))

# ---------- W1 两瓣态标定-预测 ----------

def calib_predict(F, cmaker, gammas=(0.0, np.pi / 2, np.pi), gtest=np.pi / 3):
    Z = len(next(iter({0}))) if False else None
    return None

w, F = build(128)

def cnorm(F, c):
    return float(np.sum(np.abs(c) ** 2))

def calib_predict(F, cmaker, gtest=np.pi / 3):
    """v = q*||c(gamma)||^2 反推未归一化密度；三档标定解 u/w；范数解析直算；预测 gtest。"""
    gam_c = (0.0, np.pi / 2, np.pi)
    v_by = {}
    for g in gam_c:
        c = cmaker(g)
        q = np.abs(psi_from_coeffs(F, c)) ** 2
        v_by[g] = q * cnorm(F, c)
    u = v_by[np.pi / 2].copy()          # gamma=pi/2 交叉项为零
    w = (v_by[0.0] - v_by[np.pi]) / 2.0  # A、B 实，delta 吸收进 w 符号
    v_pred = u + w * np.cos(gtest)
    c_t = cmaker(gtest)
    q_pred = v_pred / np.sum(v_pred)
    q_num = np.abs(psi_from_coeffs(F, c_t)) ** 2
    return float(np.sum(np.abs(q_pred - q_num)))

l1_w1 = calib_predict(F, lambda g: twolobe_coeffs(128, SIG_X, 1.5, g))
report("W1 两瓣态标定-预测（gamma=pi/3，含范数修正）", l1_w1 <= 2e-3,
       "v = q*||c||^2 反推未归一化密度，三档标定解 u/w，预测 gamma=pi/3（L1 <= 2e-3）；范数干涉修正为第 1511 号 Q4 教训的站点版",
       "L1 = %.2e" % l1_w1)

# ---------- W2 五档 D/sigma 射程表 ----------

w2 = []
for ratio in (0.5, 1.0, 2.0, 4.0, 8.0):
    D_sep = ratio * SIG_X
    l1 = calib_predict(F, lambda g, d=D_sep: twolobe_coeffs(128, SIG_X, d, g))
    s0 = float(np.exp(-D_sep ** 2 / (8.0 * SIG_X ** 2)))
    w2.append((ratio, s0, l1))
ok2 = all(l <= 2e-3 for _, _, l in w2)
report("W2 五档 D/sigma_x 射程表", ok2,
       "五档逐一标定-预测全过（每档 L1 <= 2e-3）；s0 按第 529 号解析式并列",
       "；".join("比值 %.1f s0 %.4f L1 %.2e" % (r, s, l) for r, s, l in w2))

# ---------- W3 双峰谱态全档密度闭式（第 1521 号遗留） ----------

def doublet_closed(Z, sig_m, m0, phi):
    """周期化全档闭式：包络取环面距离 d = min(theta, 2pi - theta)（首跑归因：单镜像丢回折侧瓣）。"""
    th = 2.0 * np.pi * np.arange(Z) / Z
    d = np.minimum(th, 2.0 * np.pi - th)
    p = np.exp(-2.0 * sig_m ** 2 * d ** 2) * (1.0 + np.cos(2.0 * m0 * th - phi))
    return p / np.sum(p)

w3 = []
for Z in ZS:
    w2_, F2 = build(Z)
    for phi in (0.0, np.pi / 3, np.pi / 2, np.pi):
        psi = psi_from_coeffs(F2, doublet_coeffs(Z, phi))
        p_num = np.abs(psi) ** 2
        p_cl = doublet_closed(Z, 2.5, 8, phi)
        w3.append((Z, phi, float(np.max(np.abs(p_num - p_cl)))))
ok3 = all(d <= 2e-3 for _, _, d in w3)
report("W3 双峰全档密度闭式（含 delta_k 相位结构）", ok3,
       "p_k ∝ e^(-2 sig_m^2 theta^2)[1+cos(2 m0 theta - phi)]（单镜像近似），绝对差 <= 2e-3；phi=pi 接缝档含于对照",
       "；".join("Z=%d phi=%.2f: %.2e" % (Z, p, d) for Z, p, d in w3))

# ---------- W4 恒真对照：无干涉预测必 FAIL ----------

D_sep = 0.5 * SIG_X
p_by = {}
for g in (0.0, np.pi / 2, np.pi):
    psi = psi_from_coeffs(F, twolobe_coeffs(128, SIG_X, D_sep, g))
    p_by[g] = np.abs(psi) ** 2
psi_t = psi_from_coeffs(F, twolobe_coeffs(128, SIG_X, D_sep, np.pi / 3))
p_t = np.abs(psi_t) ** 2
u = (p_by[0.0] + p_by[np.pi]) / 2.0
l1_bad = float(np.sum(np.abs(u - p_t)))
report("W4 恒真对照（无干涉预测必 FAIL）", l1_bad > 0.1,
       "交叉项置零的预测在重叠最大档（D/sigma=0.5）L1 > 0.1（判据量对干涉结构敏感）",
       "L1 = %.3f" % l1_bad)

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
ax = axes[0]
psi = psi_from_coeffs(F, twolobe_coeffs(128, SIG_X, 3.0, 0.0))
ax.plot(np.abs(psi) ** 2, label="gamma=0")
psi3 = psi_from_coeffs(F, twolobe_coeffs(128, SIG_X, 3.0, np.pi / 3))
ax.plot(np.abs(psi3) ** 2, label="gamma=pi/3", alpha=0.7)
ax.set_xlabel("档位 i")
ax.set_ylabel("p_i")
ax.set_title("两瓣态档位分布（D=3, sigma_x=3）")
ax.legend()

ax = axes[1]
ax.semilogy([r for r, _, _ in w2], [l for _, _, l in w2], "o-")
ax.set_xlabel("D_sep / sigma_x")
ax.set_ylabel("预测 L1")
ax.set_title("W2 五档射程")
ax.axhline(2e-3, color="r", ls="--", label="容差 2e-3")
ax.legend()

ax = axes[2]
w2_, F2 = build(128)
psi = psi_from_coeffs(F2, doublet_coeffs(128, np.pi / 3))
ax.plot(np.abs(psi) ** 2, label="数值")
ax.plot(doublet_closed(128, 2.5, 8, np.pi / 3), label="闭式", ls="--")
ax.set_xlabel("档位 i")
ax.set_ylabel("p_i")
ax.set_title("W3 双峰闭式对照（phi=pi/3）")
ax.legend()
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
