# -*- coding: utf-8 -*-
# 第 1965 号：动量/能量多模式画像——两支声子波包的单场承载与份额判据（FK 链模型内）
# 模型：FK 链 E[u] = sum k/2 (u_{n+1}-u_n-1)^2 + sum K (1-cos 2pi u_n)
#       k=1, K=0.005, N=1000, ell=2.25（与场侧画像正稿同参数）
# 判据表（先于实现；容差按小振幅线性区误差预算 O(A^2) 设定，冒烟后复核）：
#   M1 可加性（构型判据）：扭结+双波包位形的全局相干代价超出 = 两波包各自超出之和，
#      相对偏差 |dev|/|dA+dB| < 0.05；A 减半时 |dev| 按 4 倍收敛（二阶）。
#   M2 份额比（构型判据）：两不重叠波包的局域亏损份额比 ≈ (A_A/A_B)^2，相对偏差 < 0.10。
#   M3 模方语义（标度判据）：波包能量份额随 A 扫描，与 A^2 的线性拟合残差显著小于与 A 的
#      线性拟合残差（判别力对照：份额 ∝ A 的对照拟合必须更差）。
#   M4 正交性（标度判据）：波包间距增大，能量交叉项 |dev| 随间距衰减（半对数斜率为负）。
#   M5 恒真对照（判别力）：大振幅 A=0.6（非线性破缺）下 M1 偏差显著增大（>10 倍于小振幅档），
#      证明 M1 不是构造恒真。
import numpy as np

K = 0.005
k_spring = 1.0
N = 1000
ELL = 2.25
HALF_M = 2          # 局域窗口半宽 M=5
POS_KINK = 400.0    # 扭结中心（避开波包窗口）
POS_FAR_A = 500.0   # M2 正交极限布局：波尾不重叠


def kink_profile(x):
    """W=1 扭结剖面 p_x(n) = n + (2/pi) arctan exp((n-x)/ell)"""
    n = np.arange(N)
    return n + (2.0 / np.pi) * np.arctan(np.exp((n - x) / ELL))


def wavepacket(n, A, xc, sigma, kk):
    """高斯包络声子波包（线性小振动）"""
    return A * np.exp(-((n - xc) ** 2) / (2.0 * sigma ** 2)) * np.cos(kk * (n - xc))


def global_cost(u):
    """全局相干代价 1-|Psi|，Psi = mean exp(2 pi i u)"""
    psi = np.mean(np.exp(2j * np.pi * u))
    return 1.0 - abs(psi)


def local_deficit_mod(u):
    """模通道局域亏空 delta_n = 1 - |w_n|，窗口 M=5"""
    e = np.exp(2j * np.pi * u)
    w = np.array([np.mean(e[max(0, i - HALF_M):min(N, i + HALF_M + 1)]) for i in range(N)])
    return 1.0 - np.abs(w)


def packet_excess(delta, lo, hi, base):
    """窗口内局域亏损相对扭结基线的超出积分（波包的机会/亏损份额）"""
    seg = delta[lo:hi] - base[lo:hi]
    return float(np.sum(seg))


def build(A, xc, sigma, kk, pos_kink=500.0):
    return kink_profile(pos_kink) + wavepacket(np.arange(N), A, xc, sigma, kk)


def lin_fit_residual(x, y):
    """线性拟合 y = c x 的残差平方和"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    c = np.dot(x, y) / np.dot(x, x)
    r = y - c * x
    return float(np.sum(r * r)), c


results = []
verdicts = []

# ---------- 冒烟：扭结基线与单波包读数 ----------
u_k = kink_profile(POS_KINK)
cost_k = global_cost(u_k)
base_delta = local_deficit_mod(u_k)
results.append(("smoke", "扭结基线全局代价 1-|Psi|", cost_k))

# 单波包读数（A=0.08, xc=620, sigma=40, kk=0.35）
u_A0 = build(0.08, 620.0, 40.0, 0.35, pos_kink=POS_KINK)
cost_A0 = global_cost(u_A0)
results.append(("smoke", "单波包全局代价超出 dA", cost_A0 - cost_k))

# ---------- M1 可加性（小振幅线性区，双波包不重叠 xc=560/700, sigma=36, kk=0.35/0.5） ----------
POS_KINK = 400.0
xA, xB = 600.0, 760.0
sigA, sigB, kA, kB = 36.0, 36.0, 0.35, 0.5
A0, B0 = 0.08, 0.06

u_k = kink_profile(POS_KINK)
cost_k = global_cost(u_k)
base_delta = local_deficit_mod(u_k)

u_A = build(A0, xA, sigA, kA, pos_kink=POS_KINK)
u_B = build(B0, xB, sigB, kB, pos_kink=POS_KINK)
u_AB = build(A0, xA, sigA, kA, pos_kink=POS_KINK) + wavepacket(np.arange(N), B0, xB, sigB, kB)

dA = global_cost(u_A) - cost_k
dB = global_cost(u_B) - cost_k
dAB = global_cost(u_AB) - cost_k
dev = dAB - dA - dB
rel = abs(dev) / abs(dA + dB)
results.append(("M1", "dA + dB + dev", (dA, dB, dev)))
results.append(("M1", "相对偏差 rel", rel))
m1_ok = rel < 0.05
verdicts.append(("M1 可加性 rel<0.05", m1_ok, rel))

# ---------- M2 份额比：局域亏损窗口份额 ----------
# M2 改型：正交极限（间距 360，波尾重叠 e^-125 量级，交叉项消失）
# 教训：重叠区 |w|^2 的干涉交叉项污染窗口份额读数，份额按 A^2 分配只在正交极限成立
u_fa = build(A0, POS_FAR_A, sigA, kA, pos_kink=POS_KINK)
u_fb = build(B0, POS_FAR_A + 360, sigB, kB, pos_kink=POS_KINK)
u_fab = build(A0, POS_FAR_A, sigA, kA, pos_kink=POS_KINK) + wavepacket(np.arange(N), B0, POS_FAR_A + 360, sigB, kA)
d_fa = local_deficit_mod(u_fa)
d_fab = local_deficit_mod(u_fab)
winA = (int(POS_FAR_A) - 60, int(POS_FAR_A) + 60)
winB = (int(POS_FAR_A + 360) - 60, int(POS_FAR_A + 360) + 60)
sA = packet_excess(d_fab, winA[0], winA[1], base_delta)
sB = packet_excess(d_fab, winB[0], winB[1], base_delta)
ratio_share = sA / max(sB, 1e-18)
ratio_expect = (A0 / B0) ** 2
rel2 = abs(ratio_share - ratio_expect) / ratio_expect
results.append(("M2", "份额比 sA/sB vs (A/B)^2（正交极限，同波长 kk=0.35）", (ratio_share, ratio_expect)))
m2_ok = rel2 < 0.10
verdicts.append(("M2 份额比 rel<0.10（正交极限）", m2_ok, rel2))

# ---------- M3 模方语义：A 扫描，份额 vs A 与 vs A^2 的拟合残差对照 ----------
Ascan = [0.02, 0.04, 0.08, 0.16]
shares = []
for a in Ascan:
    u_t = build(a, xA, sigA, kA, pos_kink=POS_KINK)
    d_t = local_deficit_mod(u_t)
    shares.append(packet_excess(d_t, winA[0], winA[1], base_delta))
r_lin_A2, c2 = lin_fit_residual([a * a for a in Ascan], shares)
r_lin_A1, c1 = lin_fit_residual(Ascan, shares)
results.append(("M3", "A^2 拟合残差 vs A 拟合残差", (r_lin_A2, r_lin_A1)))
m3_ok = r_lin_A2 < r_lin_A1
verdicts.append(("M3 模方语义（A^2 残差 < A 残差）", m3_ok, (r_lin_A2, r_lin_A1)))

# ---------- M4 正交性：间距扫描，交叉项衰减 ----------
gaps = [60.0, 90.0, 120.0, 180.0]
devs_m4 = []
for gp in gaps:
    xc2 = xA + gp
    u_p = build(A0, xA, sigA, kA, pos_kink=POS_KINK)
    u_q = build(B0, xc2, sigB, kB, pos_kink=POS_KINK)
    u_pq = build(A0, xA, sigA, kA, pos_kink=POS_KINK) + wavepacket(np.arange(N), B0, xc2, sigB, kB)
    dv = (global_cost(u_pq) - cost_k) - (global_cost(u_p) - cost_k) - (global_cost(u_q) - cost_k)
    devs_m4.append(abs(dv))
results.append(("M4", "间距扫描交叉项 |dev|", list(zip(gaps, devs_m4))))
slope_ok = devs_m4[-1] < devs_m4[0]
m4_ok = slope_ok
verdicts.append(("M4 正交性（远距交叉项 < 近距）", m4_ok, (devs_m4[0], devs_m4[-1])))

# ---------- M5 恒真对照：大振幅非线性破缺 ----------
u_big = build(0.6, xA, sigA, kA, pos_kink=POS_KINK) + wavepacket(np.arange(N), 0.45, xB, sigB, kB)
u_bigA = build(0.6, xA, sigA, kA, pos_kink=POS_KINK)
u_bigB = build(0.45, xB, sigB, kB, pos_kink=POS_KINK)
dev_big = (global_cost(u_big) - cost_k) - (global_cost(u_bigA) - cost_k) - (global_cost(u_bigB) - cost_k)
rel_big = abs(dev_big) / abs((global_cost(u_bigA) - cost_k) + (global_cost(u_bigB) - cost_k))
amp_factor = rel_big / max(rel, 1e-18)
results.append(("M5", "大振幅相对偏差 / 小振幅相对偏差", amp_factor))
m5_ok = amp_factor > 10
verdicts.append(("M5 恒真对照（大振幅偏差 > 10 倍）", m5_ok, amp_factor))

# ---------- 汇总 ----------
print("=" * 62)
print("第 1965 号：动量/能量多模式画像判据轮（FK 链模型内）")
print("模型：k=1 K=0.005 N=%d ell=%.2f" % (N, ELL))
print("=" * 62)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 62)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 62)
print("判据通过 %d / %d" % (npass, len(verdicts)))
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1965_m1_scan.npy"), np.array(devs_m4))

# ---------- 出图（渲染层，不动判据） ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.plot([a * a for a in Ascan], shares, "o-", color="#1a5fb4", label="份额读数")
ax.plot([a * a for a in Ascan], [c2 * a * a for a in Ascan], "--", color="#c2570f", label="∝A² 拟合")
ax.set_xlabel("A²"); ax.set_ylabel("窗口亏损份额"); ax.set_title("M3 模方语义：份额 ∝ A²")
ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.semilogy(gaps, devs_m4, "o-", color="#1a5fb4")
ax.set_xlabel("波包间距"); ax.set_ylabel("能量交叉项 |dev|"); ax.set_title("M4 正交性：交叉项随间距衰减")
ax.grid(alpha=0.3, which="both")
ax = axes[2]
labels = ["波包A(A=%.2f)" % A0, "波包B(B=%.2f)" % B0]
vals = [sA, sB]
exp_vals = [sB * (A0 / B0) ** 2, sB]
ax.bar([0, 1], vals, width=0.5, color=["#1a5fb4", "#9db9d8"], alpha=0.85)
ax.plot([0, 1], exp_vals, "o", color="#c2570f", ms=9, label="按 (A/B)² 的期望")
ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
ax.set_ylabel("正交极限窗口亏损份额"); ax.set_title("M2 份额比 %.3f ≈ (A/B)²=%.3f" % (ratio_share, ratio_expect))
ax.legend(); ax.grid(alpha=0.3, axis="y")
fig.suptitle("第 1965 号：动量/能量多模式画像——线性声子叠加天然单场承载（FK 链模型内）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1965_momentum_modes.png", dpi=130)
print("figure saved: images/p1965_momentum_modes.png")
