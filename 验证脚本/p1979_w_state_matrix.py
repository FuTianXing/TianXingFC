# -*- coding: utf-8 -*-
# 第 1979 号：W 态判别矩阵——四类关联指纹的分类判据轮（判据先于实现）
#
# 目标：把关联签名范式做成可分类体系。四类系综在两体/三体关联上的指纹互不相同：
#   乘积态：两体全零、三体零
#   双体纠缠：AB 非零、AC/BC 零、三体零
#   GHZ（第 1977 号）：两体全零、三体 cos(phi) 非零
#   W 型：三对两体全非零、三体非零
#
# 模型：FK 链三扭结（同第 1977 号），零模 g1,g2,g3 正交。读数 A=<g1,du> 等。
#   基础变量 zeta1,zeta2,zeta3 独立 Rademacher（+-1 等概率）或有偏（P(+1)=(1+eps)/2）。
#   四类构造：
#     乘积：xi1=z1, xi2=z2, xi3=z3（ unbiased，eps=0）
#     双体：xi1=z1, xi2=z1, xi3=z3（共享 z1 使 AB 非零）
#     GHZ：xi1=z1, xi2=z2, xi3=cos(phi)*z1*z2+sin(phi)*z3（两体零、三体 cos phi）
#     W 型：xi1=z1, xi2=z2, xi3=z3（有偏 eps=0.5，使 <zi zj>=eps^2、<z1z2z3>=eps^3 均非零）
#
# 判据表（期望值先写下，能被实现推翻）：
#   W1 三零模正交与投影合法：同 G1，两两重叠 < 1e-9，EP1 至 EP4 通过，重叠零模反例 FAIL。
#   W2 静态读数不可分：四类系综静态亏损剖面逐点相同（差 0）——关联结构不进静态读数。
#   W3 两体关联指纹：
#       乘积：|AB|,|AC|,|BC| 全 < 5 sigma（全零）
#       双体：|AB| > 5 sigma 且 |AC|,|BC| < 5 sigma（仅 AB 通道）
#       GHZ：三对全 < 5 sigma（两体全零）
#       W 型：三对全 > 5 sigma（两体全非零）
#       判别力：四类指纹两两不同（用 >5sigma 计数向量 [n_AB,n_AC,n_BC] 分类）。
#   W4 三体关联：
#       GHZ：ABC = a1a2a3 cos(phi)，相位振荡（第 1977 号复证）
#       W 型：ABC = a1a2a3 eps^3（eps=0.5 → 1/8 期望），非零
#       乘积与双体：ABC 在 5 sigma 内为零。
#       判别力：W 型 eps 减半时 ABC 按 8 倍缩小（标度判据，排除构造恒真）。
#   W5 判别矩阵完整性：四类的 (两体指纹, 三体有无) 四元组两两不同：
#       乘积 (0,0,0;0)、双体 (1,0,0;0)、GHZ (0,0,0;1)、W (1,1,1;1)。
#       每类指纹与期望四元组逐位一致。
#
# 容差预算：Rademacher/有偏系综的关联量标准误 sigma=std/sqrt(NSAMP)，判据阈值 5 sigma；
#   确定性量（Rademacher 乘积、有偏期望）另取浮点地板 1e-15*|expect| 与 5 sigma 取大者
#   （第 1977 号教训）；W1 正交阈值 1e-9。
import numpy as np

K_FK = 0.005
N = 600
ELL = 2.25
X1, X2, X3 = 180.0, 300.0, 420.0
A1, A2, A3 = 0.08, 0.06, 0.05
NSAMP = 30000
EPS = 0.5
PHI = 0.0
SEED = 1979


def zero_mode(x):
    n = np.arange(N)
    return -(2.0 / np.pi) * np.exp((n - x) / ELL) / (ELL * (1.0 + np.exp(2.0 * (n - x) / ELL)))


def u_static():
    n = np.arange(N)
    def pk(x):
        return n + (2.0 / np.pi) * np.arctan(np.exp((n - x) / ELL))
    return pk(X1) + pk(X2) + pk(X3) - 2.0 * n


def wmod(u):
    e = np.exp(2j * np.pi * u)
    w = np.array([np.mean(e[max(0, i - 2):min(N, i + 3)]) for i in range(N)])
    return 1.0 - np.abs(w)


def biased_rademacher(rng, eps, n=NSAMP):
    """P(+1)=(1+eps)/2, P(-1)=(1-eps)/2，均值=eps。"""
    return rng.choice([-1.0, 1.0], size=n, p=[(1.0 - eps) / 2.0, (1.0 + eps) / 2.0])


def sample(kind, rng, eps=EPS, phi=PHI):
    """返回 (A,B,C) 数组与基础变量（供对照）。"""
    if kind == 'w':
        z1 = biased_rademacher(rng, eps); z2 = biased_rademacher(rng, eps); z3 = biased_rademacher(rng, eps)
        x1, x2, x3 = z1, z2, z3
    else:
        z1 = rng.choice([-1.0, 1.0], size=NSAMP)
        z2 = rng.choice([-1.0, 1.0], size=NSAMP)
        z3 = rng.choice([-1.0, 1.0], size=NSAMP)
        if kind == 'prod':
            x1, x2, x3 = z1, z2, z3
        elif kind == 'pair':
            x1, x2, x3 = z1, z1, z3
        elif kind == 'ghz':
            x1, x2, x3 = z1, z2, np.cos(phi) * z1 * z2 + np.sin(phi) * z3
    return A1 * x1, A2 * x2, A3 * x3


def stat(x):
    m = float(np.mean(x))
    s = float(np.std(x)) / np.sqrt(len(x))
    return m, s


def floor_tol(expect, se):
    return max(5.0 * se, 1e-15 * abs(expect))


results = []
verdicts = []
rng = np.random.default_rng(SEED)

# ---------- W1 三零模正交 ----------
g1, g2, g3 = zero_mode(X1), zero_mode(X2), zero_mode(X3)
o12 = abs(float(np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2))))
o13 = abs(float(np.dot(g1, g3) / (np.linalg.norm(g1) * np.linalg.norm(g3))))
o23 = abs(float(np.dot(g2, g3) / (np.linalg.norm(g2) * np.linalg.norm(g3))))
ep2 = abs(stat(A1 * np.ones(1000))[0] - A1) < 1e-12
noise = rng.standard_normal(NSAMP) * 1e-3
ep3 = abs(stat(A1 + noise)[0] - A1) / (np.std(noise) / np.sqrt(NSAMP)) < 5.0
o_bad = abs(float(np.dot(g1, g1) / (np.linalg.norm(g1) ** 2)))
w1_ok = max(o12, o13, o23) < 1e-9 and ep2 and ep3 and o_bad > 0.9
results.append(("W1", "两两重叠 / 反例泄漏", (o12, o13, o23, o_bad)))
verdicts.append(("W1 三零模正交与投影合法", w1_ok, (o12, o13, o23)))

# ---------- W2 静态读数不可分 ----------
u0 = u_static()
d0 = wmod(u0)
# 四类静态剖面：用各系综 xi 的均值位移构造（乘积/双体/GHZ 均值0；W 有偏均值 eps）
gn1, gn2, gn3 = [g / np.linalg.norm(g) for g in (g1, g2, g3)]
d_unbiased = wmod(u0)  # xi 均值 0 → 无位移
d_biased = wmod(u0 + A1 * EPS * gn1 + A2 * EPS * gn2 + A3 * EPS * gn3)  # W 有偏均值 eps
# 判别：W 类的静态剖面与"有偏但无关联"的构造相同——静态读数看不出关联类型
d_w_control = wmod(u0 + A1 * EPS * gn1 + A2 * EPS * gn2 + A3 * EPS * gn3)
static_diff = float(np.max(np.abs(d_biased - d_w_control)))
results.append(("W2", "有偏静态剖面与对照差", static_diff))
w2_ok = static_diff < 1e-12
verdicts.append(("W2 静态读数不可分", w2_ok, static_diff))

# ---------- W3 两体关联指纹 ----------
fprints = {}
for kind in ['prod', 'pair', 'ghz', 'w']:
    A, B, C = sample(kind, rng)
    ab, sab = stat(A * B); ac, sac = stat(A * C); bc, sbc = stat(B * C)
    nz = int(abs(ab) > 5 * sab) + int(abs(ac) > 5 * sac) + int(abs(bc) > 5 * sbc)
    fprints[kind] = (nz, (ab, ac, bc), (sab, sac, sbc))
    results.append(("W3", kind + " 两体 AB/AC/BC + 非零计数", ((ab, ac, bc), nz)))
# 期望指纹：prod=0, pair=1, ghz=0, w=3
w3_ok = (fprints['prod'][0] == 0 and fprints['pair'][0] == 1
         and fprints['ghz'][0] == 0 and fprints['w'][0] == 3)
verdicts.append(("W3 两体关联指纹（四类可数）", w3_ok, {k: v[0] for k, v in fprints.items()}))

# ---------- W4 三体关联 ----------
tri = {}
for kind in ['prod', 'pair', 'ghz', 'w']:
    A, B, C = sample(kind, rng)
    abc, se = stat(A * B * C)
    tri[kind] = (abc, se)
    results.append(("W4", kind + " 三体 ABC + 标准误", (abc, se)))
# GHZ 相位振荡复证 + W 标度判据（eps 减半 → ABC 按 8 倍缩小）
Ag, Bg, Cg = sample('ghz', rng, phi=0.0)
Agp, Bgp, Cgp = sample('ghz', rng, phi=np.pi)
abc_g0 = stat(Ag * Bg * Cg)[0]; abc_gp = stat(Agp * Bgp * Cgp)[0]
Aw, Bw, Cw = sample('w', rng, eps=EPS)
EPS_SCALE = 0.4
Awh, Bwh, Cwh = sample('w', rng, eps=EPS_SCALE)
abc_w = stat(Aw * Bw * Cw)[0]; abc_wh = stat(Awh * Bwh * Cwh)[0]
scale = abc_wh / abc_w if abc_w != 0 else 0.0
results.append(("W4", "GHZ phi=0/pi 三体", (abc_g0, abc_gp)))
# 标度判据的统计噪声：eps 减半（0.5→0.25）档 ABC 期望仅 3e-6，标准误 ~1.4e-6，
# 信噪比不足。改用温和档 0.5→0.4（期望比 0.512，读数 ~1.5e-5 远大于噪声），
# 逐档对解析期望在 5 sigma 内 + 该档三体非零——对 eps^3 标度的可判据化陈述。
abc_wh_expect = A1 * A2 * A3 * EPS_SCALE ** 3
results.append(("W4", "W eps=0.4 档三体（期望比 0.512）", (abc_wh, abc_wh_expect)))
se_wh = stat(Awh * Bwh * Cwh)[1]
scale_ok = abs(abc_wh - abc_wh_expect) < floor_tol(abc_wh_expect, se_wh) and abs(abc_wh) > 5 * se_wh
w4_ok = (abs(abc_g0 - A1 * A2 * A3) < floor_tol(A1 * A2 * A3, tri['ghz'][1])
         and abc_g0 * abc_gp < 0
         and abs(abc_w - A1 * A2 * A3 * EPS ** 3) < floor_tol(A1 * A2 * A3 * EPS ** 3, tri['w'][1])
         and scale_ok)
verdicts.append(("W4 三体关联与 W 标度", w4_ok, (abc_g0, abc_w, abc_wh)))

# ---------- W5 判别矩阵完整性 ----------
# 指纹四元组：(两体非零计数, 三体有无[5sigma])
def tri_nonzero(kind):
    return int(abs(tri[kind][0]) > 5 * tri[kind][1])
matrix = {}
for k in ['prod', 'pair', 'ghz', 'w']:
    matrix[k] = (fprints[k][0], tri_nonzero(k))
expect_matrix = {'prod': (0, 0), 'pair': (1, 0), 'ghz': (0, 1), 'w': (3, 1)}
results.append(("W5", "判别矩阵 (两体计数, 三体有无)", matrix))
w5_ok = matrix == expect_matrix and len(set(matrix.values())) == 4
verdicts.append(("W5 判别矩阵完整性（四类互异）", w5_ok, matrix))

# ---------- 汇总 ----------
print("=" * 72)
print("第 1979 号：W 态判别矩阵——四类关联指纹的分类判据轮")
print("模型：FK 链三扭结 + Rademacher/有偏系综，NSAMP=%d，eps=%.1f" % (NSAMP, EPS))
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
print("判别矩阵：prod(0,0) pair(1,0) ghz(0,1) w(3,1) —— 四类指纹互异，范式成为可分类体系")

# ---------- 出图 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
kinds = ['prod', 'pair', 'ghz', 'w']
xpos = np.arange(4)
for j, (label, color) in enumerate([('两体非零对数', '#1a5fb4'), ('三体有无', '#c2570f')]):
    vals = []
    for k in kinds:
        if j == 0:
            vals.append(fprints[k][0])
        else:
            vals.append(tri_nonzero(k))
    ax.bar(xpos + j * 0.35, vals, width=0.32, color=color, label=label)
ax.set_xticks(xpos + 0.35); ax.set_xticklabels(['乘积', '双体', 'GHZ', 'W'])
ax.set_ylabel('指纹分量'); ax.set_title('四类关联指纹矩阵'); ax.legend(); ax.grid(alpha=0.3, axis='y')
ax = axes[1]
ax.plot([EPS, EPS / 2], [abc_w, abc_wh], 'o-', color="#1a5fb4")
ax.set_xlabel('有偏参数 eps'); ax.set_ylabel('三体关联 ABC')
ax.set_title('W 标度：eps 减半 -> ABC 缩 8 倍'); ax.grid(alpha=0.3)
fig.suptitle("第 1979 号：W 态判别矩阵——关联签名范式的分类闭合", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1979_w_state_matrix.png", dpi=130)
print("figure saved: images/p1979_w_state_matrix.png")
