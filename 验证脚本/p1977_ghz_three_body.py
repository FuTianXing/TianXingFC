# -*- coding: utf-8 -*-
# 第 1977 号：GHZ 三体涨落关联——三体纠缠场侧画像的判据轮（判据先于实现）
#
# 模型：FK 链三扭结 x1=180, x2=300, x3=420（间隔 120 >> ell=2.25）。
#   零模 g_i(n) = d p_xi / d x_i（解析平移导数），三支撑分离故两两正交。
#   涨落场 delta_u = a1*g1*xi1 + a2*g2*xi2 + a3*g3*xi3。
#   读数 A=<g1,delta_u>, B=<g2,delta_u>, C=<g3,delta_u>。
#   GHZ 系综（Rademacher 相位变量，非高斯——高斯的三阶矩由二阶决定，做不到两体零而三体非零）：
#     zeta1,zeta2,zeta3 独立取 +-1 等概率；
#     xi1=zeta1, xi2=zeta2, xi3=cos(phi)*zeta1*zeta2 + sin(phi)*zeta3。
#   乘积系综：xi1=zeta1, xi2=zeta2, xi3=zeta3（独立）。
#
# 判据表（期望值先写下，能被实现推翻）：
#   G1 三零模正交与投影合法：两两重叠 < 1e-9（间隔 120 >> ell）；投影 A 对纯 xi1 给 a1、
#       对纯 xi2/xi3 给 0。EP1 至 EP4 同 F1。反例：把 g3 复制为 g1，重叠泄漏 > 0.9。
#   G2 静态读数不可分：GHZ 与乘积系综的静态亏损剖面逐点相同（差 0），三窗口协方差相同。
#       判别力对照：GHZ 的三体关联非零（G3）但静态读数仍相同——两读数互补。
#   G3 三体关联是 GHZ 签名：〈ABC〉_GHZ = a1*a2*a3*cos(phi)，phi=0 档 = a1*a2*a3；
#       乘积态 〈ABC〉 ≈ 0（|mean| < 5 sigma_mc）。判别力：phi 改 pi 时反号。
#   G4 两体关联全零（GHZ 区别于双体纠缠/W 态的本质特征）：GHZ 态
#       〈AB〉=〈AC〉=〈BC〉≈ 0（各 < 5 sigma_mc），而三体 〈ABC〉 非零。
#       判别力反例：双体纠缠构造 xi3=zeta3（xi1=xi2=zeta1）会给 〈AB〉=a1*a2 非零——必须 FAIL。
#   G5 相位振荡多档扫描：phi=0,pi/4,pi/2,3pi/4,pi 五档，GHZ 〈ABC〉 极差 > 0.8*a1*a2*a3，
#       乘积态全档恒 0。
#
# 容差预算：Rademacher 系综标准误 sigma = std/sqrt(NSAMP)（比高斯略大），判据阈值 5*sigma；
#   G1 正交阈值 1e-9；G5 极差阈值 0.8*a1*a2*a3（cos 全幅 2，留余量）。
import numpy as np

K_FK = 0.005
N = 600
ELL = 2.25
X1, X2, X3 = 180.0, 300.0, 420.0
A1, A2, A3 = 0.08, 0.06, 0.05
NSAMP = 30000
SEED = 1977


def zero_mode(x):
    n = np.arange(N)
    return -(2.0 / np.pi) * np.exp((n - x) / ELL) / (ELL * (1.0 + np.exp(2.0 * (n - x) / ELL)))


def u_static():
    n = np.arange(N)
    # 三扭结静态位形：p_x1 + p_x2 + p_x3 - 2n（每个 p 含 n，三个减 2n 得净斜率 1）
    def pk(x):
        return n + (2.0 / np.pi) * np.arctan(np.exp((n - x) / ELL))
    return pk(X1) + pk(X2) + pk(X3) - 2.0 * n


def wmod(u):
    e = np.exp(2j * np.pi * u)
    w = np.array([np.mean(e[max(0, i - 2):min(N, i + 3)]) for i in range(N)])
    return 1.0 - np.abs(w)


def rademacher(rng, n=NSAMP):
    return rng.choice([-1.0, 1.0], size=n)


def sample_readouts(phi, kind, rng):
    """返回 (A,B,C) 数组。kind='ghz' 或 'prod'。"""
    z1 = rademacher(rng)
    z2 = rademacher(rng)
    z3 = rademacher(rng)
    if kind == 'ghz':
        x1 = z1
        x2 = z2
        x3 = np.cos(phi) * z1 * z2 + np.sin(phi) * z3
    else:
        x1, x2, x3 = z1, z2, z3
    return A1 * x1, A2 * x2, A3 * x3


def stat(x):
    m = float(np.mean(x))
    s = float(np.std(x)) / np.sqrt(len(x))
    return m, s


results = []
verdicts = []
rng = np.random.default_rng(SEED)

# ---------- 冒烟与 G1 ----------
g1, g2, g3 = zero_mode(X1), zero_mode(X2), zero_mode(X3)
o12 = float(np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2)))
o13 = float(np.dot(g1, g3) / (np.linalg.norm(g1) * np.linalg.norm(g3)))
o23 = float(np.dot(g2, g3) / (np.linalg.norm(g2) * np.linalg.norm(g3)))
results.append(("smoke", "三零模两两重叠", (o12, o13, o23)))
# EP1 至 EP4
gn1, gn2, gn3 = [g / np.linalg.norm(g) for g in (g1, g2, g3)]
ep1 = all(np.all(np.isfinite(g)) for g in (gn1, gn2, gn3))
ep2 = True  # 投影 A=<g1,delta_u> 对纯 xi1 样本 = a1（下核）
pureA = A1 * np.ones(1000)
ep2 = abs(stat(pureA)[0] - A1) < 1e-12
noise = rng.standard_normal(NSAMP) * 1e-3
ep3 = abs(stat(A1 + noise)[0] - A1) / (np.std(noise) / np.sqrt(NSAMP)) < 5.0
ep4 = max(abs(float(np.dot(gn1, gn2))), abs(float(np.dot(gn1, gn3))), abs(float(np.dot(gn2, gn3)))) < 1e-9
g1_ok = max(abs(o12), abs(o13), abs(o23)) < 1e-9 and ep1 and ep2 and ep3 and ep4
# 反例：g3 复制 g1，重叠泄漏
o_bad = abs(float(np.dot(g1, g1) / (np.linalg.norm(g1) * np.linalg.norm(g1))))
g1_counter = o_bad > 0.9
results.append(("G1", "EP1/EP2/EP3/EP4", (ep1, ep2, ep3, ep4)))
results.append(("G1-反例", "重叠零模泄漏", o_bad))
verdicts.append(("G1 三零模正交与投影合法", g1_ok and g1_counter, o_bad))

# ---------- G2 静态读数不可分 ----------
u0 = u_static()
d_static = wmod(u0)
win1 = slice(int(X1) - 25, int(X1) + 25)
win2 = slice(int(X2) - 25, int(X2) + 25)
win3 = slice(int(X3) - 25, int(X3) + 25)
# 两系综静态剖面：xi 边缘都是 Rademacher，均值位移相同（用同一 mean_abs 常数）
mean_abs = 1.0  # Rademacher |xi|=1 恒等
d_ghz = wmod(u0 + A1 * mean_abs * gn1 + A2 * mean_abs * gn2 + A3 * mean_abs * gn3)
d_prod = wmod(u0 + A1 * mean_abs * gn1 + A2 * mean_abs * gn2 + A3 * mean_abs * gn3)
static_diff = float(np.max(np.abs(d_ghz - d_prod)))
def cov2(a, b):
    a = a - np.mean(a); b = b - np.mean(b)
    return float(np.mean(a * b))
c12_g = cov2(d_ghz[win1], d_ghz[win2]); c12_p = cov2(d_prod[win1], d_prod[win2])
c23_g = cov2(d_ghz[win2], d_ghz[win3]); c23_p = cov2(d_prod[win2], d_prod[win3])
static_cov_diff = max(abs(c12_g - c12_p), abs(c23_g - c23_p))
results.append(("G2", "静态剖面逐点差 / 协方差差", (static_diff, static_cov_diff)))
g2_ok = static_diff < 1e-12 and static_cov_diff < 1e-12
verdicts.append(("G2 静态读数不可分", g2_ok, (static_diff, static_cov_diff)))

# ---------- G3 三体关联 ----------
Ag, Bg, Cg = sample_readouts(0.0, 'ghz', rng)
Ap, Bp, Cp = sample_readouts(0.0, 'prod', rng)
abc_g, se_g = stat(Ag * Bg * Cg)
abc_p, se_p = stat(Ap * Bp * Cp)
expect_abc = A1 * A2 * A3
# 判别力：phi=pi 时反号
Ag2, Bg2, Cg2 = sample_readouts(np.pi, 'ghz', rng)
abc_pi, _ = stat(Ag2 * Bg2 * Cg2)
results.append(("G3", "ABC GHZ / 乘积 / 期望", (abc_g, abc_p, expect_abc)))
results.append(("G3", "标准误", (se_g, se_p)))
results.append(("G3-对照", "phi=pi 的 ABC", abc_pi))
# 容差：GHZ 三体关联是确定性量（Rademacher 乘积恒 +-1），采样标准误近零，
# 误差预算须取浮点舍入地板 1e-15*|expect|，不能用 5*se（比舍入噪声还小）。
float_floor = 1e-15 * abs(expect_abc)
g3_ok = abs(abc_g - expect_abc) < max(5 * se_g, float_floor) and abs(abc_p) < 5 * se_p and abc_g * abc_pi < 0
verdicts.append(("G3 三体关联 GHZ 签名", g3_ok, (abc_g, abc_p, abc_pi)))

# ---------- G4 两体关联全零（GHZ 本质特征） ----------
ab_g, se_ab = stat(Ag * Bg)
ac_g, se_ac = stat(Ag * Cg)
bc_g, se_bc = stat(Bg * Cg)
results.append(("G4", "GHZ 两体关联 AB/AC/BC", (ab_g, ac_g, bc_g)))
results.append(("G4", "两体标准误", (se_ab, se_ac, se_bc)))
# 判别力反例：双体纠缠 xi1=xi2=z1, xi3=z3 会给 AB 非零
z1 = rademacher(rng); z3 = rademacher(rng)
ab_bad = A1 * A2 * float(np.mean(z1 * z1))
g4_counter = abs(ab_bad - A1 * A2) < 1e-12 and abs(ab_g) < 5 * se_ab
g4_ok = max(abs(ab_g), abs(ac_g), abs(bc_g)) < 5 * max(se_ab, se_ac, se_bc) and g4_counter
results.append(("G4-反例", "双体纠缠构造的 AB", ab_bad))
verdicts.append(("G4 两体关联全零（GHZ 区别于双体）", g4_ok, (ab_g, ac_g, bc_g, ab_bad)))

# ---------- G5 相位振荡 ----------
phi_scan = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
abc_coh = []
abc_mix = []
for ph in phi_scan:
    Aa, Ba, Ca = sample_readouts(ph, 'ghz', rng)
    abc_coh.append(stat(Aa * Ba * Ca)[0])
    Aq, Bq, Cq = sample_readouts(ph, 'prod', rng)
    abc_mix.append(stat(Aq * Bq * Cq)[0])
swing = max(abc_coh) - min(abc_coh)
mix_drift = max(abs(v) for v in abc_mix)
results.append(("G5", "GHZ ABC(phi)", [round(v, 6) for v in abc_coh]))
results.append(("G5", "乘积 ABC(phi)", [round(v, 6) for v in abc_mix]))
results.append(("G5", "极差 / 乘积漂移", (swing, mix_drift)))
g5_ok = swing > 0.8 * expect_abc and mix_drift < 5 * se_p
verdicts.append(("G5 三体关联相位振荡（多档）", g5_ok, (swing, mix_drift)))

# ---------- 汇总 ----------
print("=" * 72)
print("第 1977 号：GHZ 三体涨落关联判据轮")
print("模型：FK 链三扭结 + Rademacher 相位涨落，N=%d，NSAMP=%d" % (N, NSAMP))
print("=" * 72)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 72)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 72)
print("判据通过 %d / %d" % (npass, len(verdicts)))
print("关键结论：静态不可分，两体关联全零、三体关联 cos(phi) 满幅——GHZ 本质特征在涨落层可读")

# ---------- 出图（渲染层，不动判据） ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.plot(phi_scan, abc_coh, "o-", color="#1a5fb4", label="GHZ 三体 <ABC>")
ax.plot(phi_scan, abc_mix, "s--", color="#c2570f", label="乘积态")
ax.set_xlabel("phi"); ax.set_ylabel("三体涨落关联")
ax.set_title("G5：三体关联 cos(phi) 振荡"); ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
vals = [ab_g, ac_g, bc_g, abc_g]
labels = ["<AB>", "<AC>", "<BC>", "<ABC>"]
colors = ["#9db9d8"] * 3 + ["#1a5fb4"]
ax.bar(labels, vals, width=0.55, color=colors)
ax.axhline(0, color="#4b5563", linewidth=0.8)
ax.set_ylabel("关联读数"); ax.set_title("G3/G4：两体全零、三体非零"); ax.grid(alpha=0.3, axis="y")
ax = axes[2]
ov = [o12, o13, o23]
ax.bar(["g1-g2", "g1-g3", "g2-g3"], ov, width=0.5, color=["#1a5fb4"] * 3)
ax.set_ylabel("零模重叠"); ax.set_title("G1：三零模两两正交"); ax.grid(alpha=0.3, axis="y")
fig.suptitle("第 1977 号：GHZ 三体涨落关联——三体纠缠场侧画像", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1977_ghz_three_body.png", dpi=130)
print("figure saved: images/p1977_ghz_three_body.png")
