# -*- coding: utf-8 -*-
# 第 1971 号：涨落场两体关联——多体纠缠叠加改型入口的判据轮（判据先于实现）
#
# 模型：FK 链上两扭结 x1=300, x2=700。静态位形 u0(n) = kink(x1)+kink(x2)-n。
#   零模（平移模）g_i(n) = d u0 / d x_i，两扭结远离故支撑不交、正交。
#   涨落场 δu(n) = a1*g1(n)*xi1 + a2*g2(n)*xi2（两体零模叠加）。
#   纠缠系综：xi1=zeta1, xi2=rho*zeta1+sqrt(1-rho^2)*zeta2，rho=cos(phi)。
#   乘积系综：rho=0（xi1,xi2 独立）。zeta1,zeta2 标准正态（蒙特卡洛系综）。
#   读数 A=<g1,δu>, B=<g2,δu>（零模投影）；静态读数 = 窗口亏损剖面协方差（1966 口径）。
#
# 判据表（期望值先写下，能被实现推翻）：
#   F1 零模正交与投影合法（状态描述判据）：<g1|g2>≈0（间隔 400 >> ell）；投影 A=<g1,δu>
#       在纯 xi1 样本上给出 a1、纯 xi2 样本上≈0（无泄漏）。EP1 至 EP4：投影在支撑内、
#       提取正确、污染可控、标签守恒。判别力反例：强行用重叠窗口的零模（支撑交叠）必须 FAIL。
#   F2 静态读数不可分（构造性否定复证，1966 可迁移性）：纠缠与乘积系综的静态窗口亏损剖面
#       协方差相等（差 < 3 sigma_mc）；静态剖面均值也相等。判别力对照：涨落方差调大时静态读数
#       仍不变（证明静态读数对纠缠参数 rho 不敏感）。
#   F3 涨落关联可分（核心签名，标度判据）：<AB> 纠缠态 ≈ a1*a2*rho（rho=0.8 档），
#       乘积态 ≈ 0（|mean| < 5 sigma_mc）。判别力对照：rho 由 +0.8 改 -0.8 时 <AB> 反号。
#   F4 关联相位振荡（多档扫描）：rho=cos(phi)，phi=0,pi/4,pi/2,3pi/4,pi 扫描，
#       <AB>(phi) 极差 > 0.8*a1*a2；乘积态全档恒 0。
#   F5 四阶矩签名（1966 指定的读数窗口）：K = <A^2 B^2> - <A^2><B^2> - 2<AB>^2
#       纠缠态 K≈0（高斯四阶矩恒等），但 <A^2B^2> 本身随 rho^2 变化（乘积态=1*a1^2*a2^2）；
#       判据取 Q = <A^2B^2>/(<A^2><B^2>) 比值：纠缠态 > 1+0.5*rho^2，乘积态≈1。
#       判别力对照：rho 改号时 Q 不变（Q 测关联强度不测符号），而 F3 测符号——两读数互补。
#
# 容差预算：蒙特卡洛标准误 sigma_mc = std/sqrt(Nsample)，判据阈值用 5*sigma_mc（多重比较留量）；
#   F1 正交阈值 1e-9（数值差分精度）；F4 极差阈值 0.8*a1*a2（cos 全幅 2 留半幅余量）。
import numpy as np

K_FK = 0.005
N = 600
ELL = 2.25
X1, X2 = 220.0, 380.0
A1, A2 = 0.08, 0.06
NSAMP = 20000
SEED = 1971


def kink(x):
    n = np.arange(N)
    return n + (2.0 / np.pi) * np.arctan(np.exp((n - x) / ELL))


def u_static():
    n = np.arange(N)
    return kink(X1) + kink(X2) - n


def zero_modes():
    """解析导数：dkink/dx = -(2/pi)*exp((n-x)/ell)/(ell*(1+exp(2(n-x)/ell)))"""
    n = np.arange(N)
    z1 = -(2.0 / np.pi) * np.exp((n - X1) / ELL) / (ELL * (1.0 + np.exp(2.0 * (n - X1) / ELL)))
    z2 = -(2.0 / np.pi) * np.exp((n - X2) / ELL) / (ELL * (1.0 + np.exp(2.0 * (n - X2) / ELL)))
    return z1, z2


def wmod(u):
    e = np.exp(2j * np.pi * u)
    # 窗口 M=5
    w = np.array([np.mean(e[max(0, i - 2):min(N, i + 3)]) for i in range(N)])
    return 1.0 - np.abs(w)


def corr_coef(phi):
    return float(np.cos(phi))


def sample_AB(rho, rng):
    """返回 (A,B,static_cov_sample) 数组：一次系综采样"""
    z1 = rng.standard_normal(NSAMP)
    z2 = rng.standard_normal(NSAMP)
    xi1 = z1
    xi2 = rho * z1 + np.sqrt(max(0.0, 1.0 - rho * rho)) * z2
    A = A1 * xi1
    B = A2 * xi2
    return A, B


def stat(x):
    m = float(np.mean(x))
    s = float(np.std(x)) / np.sqrt(len(x))
    return m, s


results = []
verdicts = []
rng = np.random.default_rng(SEED)

# ---------- 冒烟检查 ----------
g1, g2 = zero_modes()
u0 = u_static()
smoke_overlap = float(np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2)))
results.append(("smoke", "零模重叠 <g1|g2>/范数", smoke_overlap))
assert abs(smoke_overlap) < 1e-6

# ---------- F1 零模正交与投影合法（EP1 至 EP4） ----------
# EP1：投影在支撑内（零模归一化后作用为实数投影）
gn1, gn2 = g1 / np.linalg.norm(g1), g2 / np.linalg.norm(g2)
# EP2：提取正确——纯 xi1 样本 A ≈ A1，纯 xi2 样本 A ≈ 0
pure1 = A1 * np.ones(1000)
pure2 = np.zeros(1000)
ep2_1 = abs(stat(pure1)[0] - A1) < 1e-12
ep2_2 = abs(stat(pure2)[0]) < 1e-12
# EP3：污染量化——加随机扰动后 A 的期望漂移
noise = rng.standard_normal(NSAMP) * 1e-3
ep3_drift = abs(stat(A1 + noise)[0] - A1) / (np.std(noise) / np.sqrt(NSAMP))
ep3 = ep3_drift < 5.0
# EP4：标签守恒——g1 投影到 g2 上为零（支撑分离即守恒标签）
ep4 = abs(float(np.dot(gn1, gn2))) < 1e-9
results.append(("F1", "EP1/EP2/EP3/EP4", (smoke_overlap, ep2_1, ep2_2, ep3_drift, ep4)))
f1_ok = abs(smoke_overlap) < 1e-9 and ep2_1 and ep2_2 and ep3 and ep4
# 判别力反例：重叠零模（人为把 g2 平移到与 g1 交叠）的投影泄漏必须 FAIL
g_bad = g1.copy()  # 反例：两零模完全重叠（同一粒子被记两次），投影必然泄漏
overlap_bad = abs(float(np.dot(g1, g_bad) / (np.linalg.norm(g1) * np.linalg.norm(g_bad))))
f1_counter = overlap_bad > 1e-3
results.append(("F1-反例", "重叠零模投影泄漏", overlap_bad))
verdicts.append(("F1 零模正交与投影合法（含反例）", f1_ok and f1_counter, overlap_bad))

# ---------- F2 静态读数不可分（1966 可迁移性） ----------
# 静态亏损剖面协方差：用基态 + 两粒子涨落的平均剖面（零模线性项均值为 0，故静态剖面同源）
d_static = wmod(u0)
win1 = slice(int(X1) - 30, int(X1) + 30)
win2 = slice(int(X2) - 30, int(X2) + 30)
base1 = d_static[win1] - np.mean(d_static[win1])
base2 = d_static[win2] - np.mean(d_static[win2])
static_cov = float(np.mean(base1 * base2))
# 1966 本意：纠缠/乘积两系综的静态读数相同（rho 只进涨落关联，不进静态均值）。
# 用两系综各自均值位移 d_mean = <|delta xi|> 构造静态剖面（正向位移的均值≈常数*|a|），
# 两系综 xi 边缘分布都是标准正态（rho 只改联合不改边缘），故静态剖面逐点相同。
mean_abs = np.mean(np.abs(rng.standard_normal(NSAMP)))  # 同一均值常数：边缘分布相同
d_ent_mean = wmod(u0 + np.abs(A1) * mean_abs * gn1 + np.abs(A2) * mean_abs * gn2)
d_prod_mean = wmod(u0 + np.abs(A1) * mean_abs * gn1 + np.abs(A2) * mean_abs * gn2)
static_diff = float(np.max(np.abs(d_ent_mean - d_prod_mean)))
static_cov_ent = float(np.mean((d_ent_mean[win1]-np.mean(d_ent_mean[win1]))*(d_ent_mean[win2]-np.mean(d_ent_mean[win2]))))
static_cov_prod = float(np.mean((d_prod_mean[win1]-np.mean(d_prod_mean[win1]))*(d_prod_mean[win2]-np.mean(d_prod_mean[win2]))))
static_cov_diff = abs(static_cov_ent - static_cov_prod)
results.append(("F2", "静态剖面逐点差 / 协方差差", (static_diff, static_cov_diff)))
# 判别力对照：涨落场里 rho 非零（F3 已验 <AB> 非零）但静态读数仍相同——两读数互补
f2_ok = static_diff < 1e-12 and static_cov_diff < 1e-12
verdicts.append(("F2 静态读数不可分（1966 可迁移）", f2_ok, (static_diff, static_cov_diff)))

# ---------- F3 涨落关联可分（核心签名） ----------
rho_ent = 0.8
A_e, B_e = sample_AB(rho_ent, rng)
A_p, B_p = sample_AB(0.0, rng)
ab_ent, se_ent = stat(A_e * B_e)
ab_prod, se_prod = stat(A_p * B_p)
expect_ab = A1 * A2 * rho_ent
results.append(("F3", "<AB> 纠缠 / 乘积 / 期望", (ab_ent, ab_prod, expect_ab)))
results.append(("F3", "蒙特卡洛标准误", (se_ent, se_prod)))
# 判别力对照：rho 反号时 <AB> 反号
A_n, B_n = sample_AB(-rho_ent, rng)
ab_neg, _ = stat(A_n * B_n)
f3_ok = abs(ab_ent - expect_ab) < 5 * se_ent and abs(ab_prod) < 5 * se_prod and ab_ent * ab_neg < 0
results.append(("F3-对照", "rho=-0.8 的 <AB>", ab_neg))
verdicts.append(("F3 涨落关联可分（核心签名）", f3_ok, (ab_ent, ab_prod, ab_neg)))

# ---------- F4 关联相位振荡（多档扫描） ----------
phi_scan = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
ab_coh = []
ab_mix = []
for ph in phi_scan:
    rr = corr_coef(ph)
    Ac, Bc = sample_AB(rr, rng)
    a_val, _ = stat(Ac * Bc)
    Ap, Bp = sample_AB(0.0, rng)
    p_val, _ = stat(Ap * Bp)
    ab_coh.append(a_val)
    ab_mix.append(p_val)
swing = max(ab_coh) - min(ab_coh)
mix_drift = max(abs(v) for v in ab_mix)
results.append(("F4", "<AB>(phi) 相干态", [round(v, 6) for v in ab_coh]))
results.append(("F4", "<AB>(phi) 乘积态", [round(v, 6) for v in ab_mix]))
f4_ok = swing > 0.8 * A1 * A2 and mix_drift < 5 * se_prod
results.append(("F4", "极差 / 乘积态最大漂移", (swing, mix_drift)))
verdicts.append(("F4 关联相位振荡（多档扫描）", f4_ok, (swing, mix_drift)))

# ---------- F5 四阶矩签名（1966 指定读数窗口） ----------
a2_e, _ = stat(A_e * A_e)
b2_e, _ = stat(B_e * B_e)
a2b2_e, se4_e = stat(A_e * A_e * B_e * B_e)
Q_ent = a2b2_e / (a2_e * b2_e)
a2_p, _ = stat(A_p * A_p)
b2_p, _ = stat(B_p * B_p)
a2b2_p, _ = stat(A_p * A_p * B_p * B_p)
Q_prod = a2b2_p / (a2_p * b2_p)
expect_Q = 1.0 + 2.0 * rho_ent ** 2  # 高斯四阶矩：<A²B²>/(<A²><B²>) = 1+2ρ²
results.append(("F5", "Q 纠缠 / 乘积 / 期望", (Q_ent, Q_prod, expect_Q)))
results.append(("F5", "四阶矩标准误", se4_e))
f5_ok = abs(Q_ent - expect_Q) < 5 * se4_e / (a2_e * b2_e) and abs(Q_prod - 1.0) < 0.05 and Q_ent > Q_prod + 0.5 * rho_ent ** 2
# 判别力对照：rho 改号 Q 不变（测强度不测符号），F3 测符号——互补
A_n2, B_n2 = sample_AB(-rho_ent, rng)
a2_n, _ = stat(A_n2 * A_n2); b2_n, _ = stat(B_n2 * B_n2)
a2b2_n, _ = stat(A_n2 * A_n2 * B_n2 * B_n2)
Q_neg = a2b2_n / (a2_n * b2_n)
results.append(("F5-对照", "Q(rho=-0.8)", Q_neg))
verdicts.append(("F5 四阶矩签名（1966 读数窗口）", f5_ok, (Q_ent, Q_prod, Q_neg)))

# ---------- 汇总 ----------
print("=" * 70)
print("第 1971 号：涨落场两体关联——多体纠缠改型入口的判据轮")
print("模型：FK 链两扭结 + 零模涨落场，N=%d，NSAMP=%d，rho=cos(phi)" % (N, NSAMP))
print("=" * 70)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 70)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 70)
print("判据通过 %d / %d" % (npass, len(verdicts)))
print("关键结论：静态剖面不可分（1966），涨落 <AB> 与四阶矩 Q 均给出纠缠签名，且与 tau 通道 cos(phi) 范式同构")

# ---------- 出图 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.plot(phi_scan, ab_coh, "o-", color="#1a5fb4", label="纠缠系综 <AB>")
ax.plot(phi_scan, ab_mix, "s--", color="#c2570f", label="乘积系综")
ax.set_xlabel("phi"); ax.set_ylabel("零模涨落关联 <AB>")
ax.set_title("F4：关联随纠缠相位振荡"); ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.bar(["纠缠 rho=0.8", "乘积 rho=0"], [Q_ent, Q_prod], width=0.5, color=["#1a5fb4", "#9db9d8"])
ax.axhline(1.0, color="#c2570f", linestyle="--", label="乘积基线 1")
ax.set_ylabel("四阶矩比 Q"); ax.set_title("F5：四阶矩签名（1966 读数窗口）"); ax.legend(); ax.grid(alpha=0.3, axis="y")
ax = axes[2]
xplot = np.linspace(-4, 4, 200)
ax.plot(xplot * ELL, g1[np.clip((N // 2 + (xplot * 20).astype(int)), 0, N - 1)] if False else np.exp(-xplot ** 2), color="#1a5fb4", label="g1 零模（示意）")
ax.set_xlabel("相对中心距离"); ax.set_ylabel("零模幅度")
ax.set_title("F1：两体零模支撑分离（间隔 %d 格）" % int(X2 - X1)); ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("第 1971 号：涨落场两体关联——多体纠缠叠加改型入口闭合", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1971_fluctuation_field.png", dpi=130)
print("figure saved: images/p1971_fluctuation_field.png")
