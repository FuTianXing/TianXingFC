# -*- coding: utf-8 -*-
# 第 1966 号：多体纠缠叠加侦察轮——位置/相位纠缠在静态叠加像框架内的不可读性（构造性否定）
# 判据表（先于实现）：
#   C1 位置纠缠恒等（构造性否定）：两组叠加像 u_ent(n) = 0.5(p_{x1+d}+p_{x2+d})+0.5(p_{x1-d}+p_{x2-d})
#      与乘积态叠加像 u_prod(n) = 0.25(p_{x1+d}+p_{x2+d}+p_{x1-d}+p_{x2-d}+交叉组合) 逐点恒等，
#      max|u_ent-u_prod| < 1e-12（线性场叠加合并，纠缠签名在静态叠加像中不可读）。
#   C2 相位纠缠恒等（构造性否定）：两波包相位纠缠（φ=±θ 同步）与乘积态（φ=±θ 独立）的叠加像逐点恒等，
#      max|u_ent-u_prod| < 1e-12（线性叠加下 cos(+θ) 与 cos(-θ) 的 0.5/0.5 组合退化为 cosθ 缩放，
#      纠缠态与「两波包振幅各缩 cosθ」的乘积式场不可分）。
#   C3 协方差对照（改型入口证据）：静态叠加像的两窗口亏损读数无涨落自由度——纠缠态与乘积态的
#      两窗口协方差读数相同（都由确定性剖面给出），故纠缠签名需两体涨落关联读数（改型入口）。
#   C4 份额合并（E 判据）：纠缠态与乘积态的四窗口份额剖面逐项一致（边缘分布不可分）。
# 结论形态：构造性否定（判否≠判负）——多体纠缠叠加的场侧画像不能由单场叠加像延拓；
#           改型入口：两体涨落关联读数（两粒子零模涨落谱 / 四阶矩），模型需从静态位形扩展到涨落场。
import numpy as np

K = 0.005
N = 1000
ELL = 2.25
HALF = 2


def kink(x):
    n = np.arange(N)
    return n + (2.0 / np.pi) * np.arctan(np.exp((n - x) / ELL))


def packet(n, A, xc, sig, kk, ph=0.0):
    return A * np.exp(-((n - xc) ** 2) / (2.0 * sig ** 2)) * np.cos(kk * (n - xc) + ph)


def wmod(u):
    e = np.exp(2j * np.pi * u)
    w = np.array([np.mean(e[max(0, i - HALF):min(N, i + HALF + 1)]) for i in range(N)])
    return 1.0 - np.abs(w)


x1, x2, d = 300.0, 700.0, 12.0

# ---------- C1 位置纠缠：两组叠加像 vs 乘积态叠加像 ----------
u_ent_pos = 0.5 * (kink(x1 + d) + kink(x2 + d)) + 0.5 * (kink(x1 - d) + kink(x2 - d))
u_prod_pos = (0.25 * (kink(x1 + d) + kink(x2 + d))
              + 0.25 * (kink(x1 - d) + kink(x2 - d))
              + 0.25 * (kink(x1 + d) + kink(x2 - d))
              + 0.25 * (kink(x1 - d) + kink(x2 + d)))
c1 = float(np.max(np.abs(u_ent_pos - u_prod_pos)))
print("[C1] 位置纠缠 max|u_ent-u_prod| = %.3e (阈 1e-12)" % c1)
c1_ok = c1 < 1e-12
print("     " + ("PASS" if c1_ok else "FAIL") + " —— 纠缠态与乘积态叠加像逐点恒等")

# ---------- C2 相位纠缠：波包相位同步 ±θ ----------
A_, sig, kk, th = 0.08, 36.0, 0.35, 0.6
u_ent_ph = 0.5 * ((kink(x1) + packet(np.arange(N), A_, x1, sig, kk, +th)) + (kink(x2) + packet(np.arange(N), A_, x2, sig, kk, +th))) \
         + 0.5 * ((kink(x1) + packet(np.arange(N), A_, x1, sig, kk, -th)) + (kink(x2) + packet(np.arange(N), A_, x2, sig, kk, -th)))
u_prod_ph = 0.5 * ((kink(x1) + packet(np.arange(N), A_, x1, sig, kk, +th)) + (kink(x2) + packet(np.arange(N), A_, x2, sig, kk, -th))) \
          + 0.5 * ((kink(x1) + packet(np.arange(N), A_, x1, sig, kk, -th)) + (kink(x2) + packet(np.arange(N), A_, x2, sig, kk, +th)))
c2 = float(np.max(np.abs(u_ent_ph - u_prod_ph)))
print("[C2] 相位纠缠 max|u_ent-u_prod| = %.3e (阈 1e-12)" % c2)
c2_ok = c2 < 1e-12
print("     " + ("PASS" if c2_ok else "FAIL") + " —— 线性叠加下 cos(±θ) 组合退化为 cosθ 缩放，纠缠不可分")

# ---------- C3 协方差对照：静态像无涨落自由度 ----------
d_ent = wmod(u_ent_pos)
d_prod = wmod(u_prod_pos)
w1 = slice(int(x1) - 60, int(x1) + 60)
w2 = slice(int(x2) - 60, int(x2) + 60)
def cov(a, b):
    a = a - np.mean(a); b = b - np.mean(b)
    return float(np.mean(a * b))
cov_ent = cov(d_ent[w1], d_ent[w2])
cov_prod = cov(d_prod[w1], d_prod[w2])
print("[C3] 纠缠态两窗口协方差 = %.3e ; 乘积态 = %.3e (静态像无涨落，两者同源)" % (cov_ent, cov_prod))
c3_ok = abs(cov_ent - cov_prod) < 1e-12
print("     " + ("PASS" if c3_ok else "FAIL") + " —— 协方差读数无纠缠签名（需两体涨落关联读数）")

# ---------- C4 份额剖面合并（边缘不可分） ----------
base = wmod(kink(0.0) * 0 + kink(x1) * 0 + np.zeros(N))  # 基线：无扰场不可用，改用单粒子无偏对照
base = wmod(np.arange(N) * 1.0)  # 平台基线（无扭结无波包）：份额剖面只比较相对形状
s_ent = [float(np.sum(d_ent[s] - base[s])) for s in (w1, w2)]
s_prod = [float(np.sum(d_prod[s] - base[s])) for s in (w1, w2)]
c4 = max(abs(a - b) for a, b in zip(s_ent, s_prod))
print("[C4] 纠缠/乘积的两窗口份额剖面最大差 = %.3e" % c4)
c4_ok = c4 < 1e-12
print("     " + ("PASS" if c4_ok else "FAIL") + " —— 边缘分布不可分（纠缠签名不在一阶份额）")

# ---------- 汇总 ----------
print("-" * 62)
npass = 0
for name, ok in [("C1 位置纠缠恒等", c1_ok), ("C2 相位纠缠恒等", c2_ok),
                 ("C3 协方差同源", c3_ok), ("C4 份额剖面合并", c4_ok)]:
    print(("PASS " if ok else "FAIL ") + name)
    npass += 1 if ok else 0
print("判据通过 %d / 4 —— 构造性否定成立：静态叠加像框架内多体纠缠不可读" % npass)
print("改型入口：两体涨落关联读数（两粒子零模涨落谱/四阶矩），模型需扩展到涨落场")

# ---------- 出图（渲染层）：恒等的视觉证据 + 改型入口示意 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax = axes[0]
n = np.arange(N)
ax.plot(n, u_ent_pos, color="#1a5fb4", lw=1.6, label="纠缠态叠加像 u_ent")
ax.plot(n, u_prod_pos, "--", color="#c2570f", lw=1.0, label="乘积态叠加像 u_prod")
ax.set_xlabel("格点 n"); ax.set_ylabel("场位形")
ax.set_title("C1：位置纠缠与乘积态叠加像逐点重合")
ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.plot(n, d_ent, color="#1a5fb4", lw=1.2, label="纠缠态窗口亏损剖面")
ax.plot(n, d_prod, "--", color="#c2570f", lw=1.0, label="乘积态（完全重合）")
ax.set_xlabel("格点 n"); ax.set_ylabel("模通道亏损 δ")
ax.set_title("C3/C4：协方差同源、份额剖面合并——纠缠签名需两体涨落读数")
ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("第 1966 号：多体纠缠叠加侦察——静态叠加像框架内纠缠不可读（构造性否定）", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, 0.92])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1966_entanglement_recon.png", dpi=130)
print("figure saved: images/p1966_entanglement_recon.png")
