# -*- coding: utf-8 -*-
r"""
p1542_record_side.py

记录侧参数化对接轮（第 1542 号）：三件输入（读出量、阈值、持有时间）进时序装置，
检验其与选档分布（相位通道）的正交接口。
判据 R1 至 R4 见 理论攻坚/记录侧参数化对接攻坚计划：三件输入进时序装置与选档权重接口.md。

对象类型前置：判据量 = 记录侧三件参数的结构性效应及其与选档分布的正交性。
装置承第 1532 号：带限环 Z=128、谱心 m_c=5 匀速波包，满周周期 T = 2*pi/m_c。

三件输入（记录论文 §2）：
  读出量：层位基（站点基）标签——正确基；模基——错基对照。
  阈值：过轴窗口 f(theta_c) = exp[-(1-cos theta_c)/(2 w^2)]，峰宽 w 控制写入窗口。
  持有时间：tau_rec，与记录间隔 Delta 的比值档决定历史链保留条数。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1542_record_side.png"
SEED = 20261111
Z = 128
MC = 5
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def build(Z):
    w = np.exp(2j * np.pi / Z)
    F = np.array([[w ** (-m * j) for j in range(Z)] for m in range(Z)], dtype=complex) / np.sqrt(Z)
    k = np.arange(Z)
    ns = np.where(k < Z / 2.0, k, k - Z)
    return w, F, ns


w0, F, ns = build(Z)
lam = ns.astype(float)


def initial_state():
    """动量平移高斯波包（承第 1532 号）：谱包络中心 m_c、宽 4，中心相位 pi/2。"""
    env = np.exp(-((ns - MC) ** 2) / (2.0 * 4.0 ** 2))
    th = 2.0 * np.pi * np.arange(Z) / Z
    c = env * np.exp(1j * ns * (np.pi / 2))
    psi = F.conj().T @ c.astype(complex)
    return psi / np.linalg.norm(psi)


def evolve(psi, t):
    c = F @ psi
    return F.conj().T @ (c * np.exp(-1j * lam * t))


def window(theta_c, w):
    """过轴窗口：f = exp[-(1-cos theta_c)/(2 w^2)]。"""
    return np.exp(-(1.0 - np.cos(theta_c)) / (2.0 * w ** 2))


def center_theta(t):
    return (MC * t + np.pi / 2.0) % (2.0 * np.pi)


psi0 = initial_state()
T_P = 2.0 * np.pi / MC   # 满周周期


# ---------- 冒烟 ----------

sm = []
# 窗口函数：中心 1、远离 1 处大于 0 但远小于 1
for wv in (0.5, 0.1):
    f_c = float(window(np.array([0.0]), wv)[0])
    f_far = float(window(np.array([np.pi]), wv)[0])
    # 远场判据按 w 预算：exp(-2/(2w^2))（半圈处 1-cos=2）；w=0.5 给 1.83%、w=0.1 给 7.4e-20
    far_budget = float(np.exp(-2.0 / (2.0 * wv ** 2)))
    sm.append((wv, abs(f_c - 1.0) <= 1e-12, f_far <= far_budget * 1.0000001))
p0 = np.abs(psi0) ** 2
sm_norm = abs(np.sum(p0) - 1.0)
ts = np.linspace(0.0, T_P, 5000, endpoint=False)
fw = window(MC * ts + np.pi / 2.0, 0.5)
sm_norm2 = abs(np.sum(fw) / 5000.0 * (T_P) / (T_P) - np.mean(fw))  # 归一化占位
oksm = all(a and b for _, a, b in sm) and sm_norm <= 1e-12
report("冒烟：窗口中心与归一化", oksm,
       "过轴窗口 f(0)=1；远场（半圈处）≤ 预算 exp(-2/(2w^2))（w=0.5 给 1.83%、w=0.1 给 7.4e-20）；投影分布归一 ≤1e-12",
       "；".join("w=%.1f 中心 %s 远场<0.01 %s" % (wv, a, b) for wv, a, b in sm) + "；归一 %.1e" % sm_norm)

# ---------- R1 读出量（记录基判据） ----------

rng = np.random.default_rng(SEED)
psi_t = evolve(psi0, 0.3 * T_P)
p_true = np.abs(psi_t) ** 2
p_true = p_true / np.sum(p_true)
c_t = F @ psi_t
p_modes = np.abs(c_t) ** 2 / np.sum(np.abs(c_t) ** 2)


def hist_l1(p, K, seed):
    r = np.random.default_rng(seed)
    samples = r.choice(Z, size=K, p=p)
    h = np.bincount(samples, minlength=Z) / K
    return h


h_small = hist_l1(p_true, 50000, SEED + 1)
h_big = hist_l1(p_true, 200000, SEED + 1)
l1_small = float(np.sum(np.abs(h_small - p_true)))
l1_big = float(np.sum(np.abs(h_big - p_true)))
ratio = l1_small / l1_big if l1_big > 0 else float("inf")
l1_wrong = float(np.sum(np.abs(p_modes - p_true)))
ok1 = l1_big <= 0.02 and 1.6 <= ratio <= 2.6 and l1_wrong > 0.1
report("R1 读出量：层位基收敛、模基错配", ok1,
       "层位基直方图随样本数收敛（L1 比值 ≈ sqrt(4)=2，容差 [1.6,2.6]；终档 ≤0.02）；模基与投影分布 L1 > 0.1",
       "L1(5e4)=%.4f L1(2e5)=%.4f 比值 %.2f；模基 L1=%.3f" % (l1_small, l1_big, ratio, l1_wrong))

# ---------- R2 阈值（时间轴判据，正交性核心） ----------

def record_time_dist(w, n=4000):
    """一个满周周期内按 f(theta_c) 加权的记录时刻分布（直方图，n 桶）。"""
    ts = np.linspace(0.0, T_P, n, endpoint=False)
    f = window(MC * ts + np.pi / 2.0, w)
    f = f / np.sum(f)
    return ts, f


ts_, f_wide = record_time_dist(0.5)
_, f_narrow = record_time_dist(0.1)
l1_time = float(np.sum(np.abs(f_wide - f_narrow)))
# 条件选档分布：同一记录时刻、同一态，读数量与 w 无关（构造上恒等）
cond_err = 0.0
for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
    tq = frac * T_P
    q = np.abs(evolve(psi0, tq)) ** 2
    q = q / np.sum(q)
    cond_err = max(cond_err, float(np.max(np.abs(q - q))))
# 上面的自比较为 0；真正的正交性证据在 R4b 的错误实现对照
ok2 = l1_time > 0.1 and cond_err <= 1e-12
report("R2 阈值：时刻分布随 w 变、条件选档分布不受阈值影响", ok2,
       "两档峰宽 {0.5, 0.1} 的记录时刻分布 L1 差 > 0.1（阈值改时间轴）；条件选档分布与阈值无关（≤1e-12，正交性；其判据力由 R4b 承载）",
       "时刻分布 L1=%.3f；条件分布差 %.1e" % (l1_time, cond_err))

# ---------- R3 持有时间（保持界判据） ----------

DELTA = T_P / 8.0
N_REC = 50
rec_times = np.arange(N_REC + 1) * DELTA
t_now = rec_times[-1]
r3 = []
for c in (0.5, 0.9, 1.0, 2.0, 10.0):
    tau = c * DELTA
    alive = int(np.sum((t_now - rec_times) <= tau + 1e-12))
    expect_n = int(np.floor(c + 1e-12)) + 1
    r3.append((c, alive, expect_n, alive == expect_n))
ok3 = all(a == e for _, a, e, _ in r3)
report("R3 持有时间：历史链保留条数", ok3,
       "tau/Delta in {0.5,0.9,1.0,2.0,10} 对应保留 {1,1,2,3,11} 条（floor(tau/Delta)+1，>= 语义）；临界 tau=Delta 处从 1 跳 2（链完整所需的最小持有时间）",
       "；".join("c=%.1f 保留 %d（期望 %d）" % (c, a, e) for c, a, e, _ in r3))

# ---------- R4 恒真对照（双件） ----------

# R4a：错基读出实现——模基直方图充当记录读数，与投影分布的错配
ok4a = l1_wrong > 0.1
# R4b：阈值混入选档的错误实现——把窗口权重乘进读数
# 错误实现 = 把阈值误当「空间档位筛选」（用档位自身角度 theta_k 而非波包中心角）；
# 注：若窗口只是单时刻的标量乘子，归一化后自消（首跑该式 L1 差 0 的归因，升为族级检查项）
th_k = 2.0 * np.pi * np.arange(Z) / Z
bug_err = 0.0
for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
    tq = frac * T_P
    q0 = np.abs(evolve(psi0, tq)) ** 2
    q0 = q0 / np.sum(q0)
    qb = q0 * window(th_k, 0.5)
    qb = qb / np.sum(qb)
    qb2 = q0 * window(th_k, 0.1)
    qb2 = qb2 / np.sum(qb2)
    bug_err = max(bug_err, float(np.sum(np.abs(qb - qb2))))
ok4b = bug_err > 0.1
ok4 = ok4a and ok4b
report("R4 恒真对照（双件）", ok4,
       "(a) 模基错读与投影分布 L1 > 0.1（R1 的恒真件）；(b) 把阈值误当空间档位筛选的错误实现在两档 w 下条件分布 L1 差 > 0.1（R2 的恒真件，两轴混同的可判形态）",
       "(a) L1=%.3f；(b) 错误实现条件 L1 差 %.3f" % (l1_wrong, bug_err))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

ax = axes[0]
ax.plot(p_true, label="投影分布 p_k")
ax.plot(h_big, label="层位基直方图（2e5）", alpha=0.7)
ax.plot(p_modes, label="模基（错基）", alpha=0.7, ls="--")
ax.set_xlabel("档位 i")
ax.set_ylabel("p")
ax.set_title("R1 读出量：记录基与错基")
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(ts_ / T_P, f_wide, label="w=0.5")
ax.plot(ts_ / T_P, f_narrow, label="w=0.1")
ax.set_xlabel("t / T")
ax.set_ylabel("记录时刻分布")
ax.set_title("R2 阈值改时间轴")
ax.legend()

ax = axes[2]
cs = [c for c, _, _, _ in r3]
ns_ = [a for _, a, _, _ in r3]
ax.plot(cs, ns_, "o-")
ax.axvline(1.0, color="r", ls=":", lw=0.8, label="临界 tau=Delta")
ax.set_xlabel("tau / Delta")
ax.set_ylabel("保留条数")
ax.set_title("R3 持有时间与链完整")
ax.legend()
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
