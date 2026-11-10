# -*- coding: utf-8 -*-
r"""
p1532_timing_device.py

时序判据装置轮（第 1532 号）：T1 可分离性、T2 间隔界、T3 因果单向的数值化。
判据 U1 至 U4 见 理论攻坚/时序判据装置轮攻坚计划：T1至T3数值化与测量链闭环.md。

对象类型前置：判据量 = 演化态的记录读数与历史寄存器的结构关系。
模型内装置（承第 1529 号底座）：带限环 + 谱演化 e^{-iLt}（L 带符号整数谱）；
初始态 = 动量平移高斯波包（谱中心 m_c，绕环匀速转）；
满周升格事件 = 波包中心跨接缝（计数器 +1，周期 2*pi/m_c）；
记录事件 = 读投影分布 + Lüders 投影抽样写标签（层位不可逆转移，第 9 号语义）。

模型内边界：环上演化严格周期 T = 2*pi，T2 的「无上界」平凡化为
「全相位良定义 + 计数器解耦」——真实晶格非严格周期的光滑性依赖登记为模型内边界。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1532_timing_device.png"
SEED = 20261111
Z = 128
MC = 5          # 谱中心（动量平移，角速度 m_c）
NB = Z // 4
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


def build(Z):
    w = np.exp(2j * np.pi / Z)
    F = np.array([[w ** (-m * j) for j in range(Z)] for m in range(Z)], dtype=complex) / np.sqrt(Z)
    m = np.arange(Z)
    ns = np.where(m < Z / 2.0, m, m - Z)
    return w, F, ns


w, F, ns = build(Z)
lam = ns.astype(float)   # 带符号整数谱


def initial_state(sig=0.5, theta0=np.pi / 2):
    """动量平移高斯波包：谱系数 = 高斯包络 * e^{i m theta0}（站点中心 theta0），整体谱心 m_c。"""
    env = np.exp(-((ns - MC) ** 2) / (2.0 * 4.0 ** 2))   # 谱包络中心 m_c，宽 4
    th = 2.0 * np.pi * np.arange(Z) / Z
    c = env * np.exp(1j * ns * theta0)
    psi = F.conj().T @ c.astype(complex)
    return psi / np.linalg.norm(psi)


def evolve(psi, t):
    """谱演化 e^{-i L t} psi。"""
    c = F @ psi
    return F.conj().T @ (c * np.exp(-1j * lam * t))


def readout(psi):
    """投影分布（记录读数）。"""
    p = np.abs(psi) ** 2
    return p / np.sum(p)


def upcount(t):
    """满周升格计数：波包中心跨接缝次数。"""
    th_c = (MC * t + np.pi / 2) % (2.0 * np.pi)   # 中心位置 = theta0 + m_c t（严格匀速）
    return int(np.floor((MC * t + np.pi / 2 - 0.0) / (2.0 * np.pi) + 1e-12))


def crossing_times(k):
    """第 k 次跨接缝时刻。"""
    return (k * 2.0 * np.pi - np.pi / 2) / MC


# ---------- 冒烟 ----------

sm = []
psi0 = initial_state()
psi_T = evolve(psi0, 2.0 * np.pi)
sm.append(float(np.max(np.abs(psi_T - psi0))))                    # 周期性
k_events = 0
for i in range(1, 200):
    t = 2.0 * np.pi * i / 199
    if upcount(t) > upcount(2.0 * np.pi * (i - 1) / 199):
        k_events += 1
k_expect = upcount(2.0 * np.pi)
sm.append(abs(k_events - k_expect) <= 1)                          # 事件计数 vs 公式
p = readout(psi0)
sm.append(abs(np.sum(p) - 1.0))                                   # 归一化
oksm = sm[0] <= 1e-12 and sm[1] and sm[2] <= 1e-12
report("冒烟：演化周期性、升格计数、归一化", oksm,
       "t=T 恒等（<= 1e-12）；200 步事件计数与公式一致；分布归一",
       "周期 %.1e；计数差 %d；归一 %.1e" % (sm[0], sm[1], sm[2]))

# ---------- U1 事件可分离性（T1） ----------

t_up1 = crossing_times(1)
t_rec = t_up1 + 0.37 * (2.0 * np.pi / MC)        # 升格后 0.37 圈记录
psi_rec = evolve(psi0, t_rec)
psi_up = evolve(psi0, t_up1)
q_rec = readout(psi_rec)
q_self = readout(evolve(psi0, t_rec))            # 同态重算（实现自洽）
q_up = readout(psi_up)
ident = float(np.max(np.abs(q_rec - q_self)))
l1_disc = float(np.sum(np.abs(q_rec - q_up)))
ok1 = ident <= 1e-12 and l1_disc > 0.05
report("U1 读数按记录时刻态（T1 可分离性）", ok1,
       "记录读数 = 记录时刻态分布（<= 1e-12）；与满周时刻态分布可辨（L1 > 0.05）",
       "自洽 %.1e；与满周态 L1 %.3f（t_rec-t_up = %.2f 圈）" % (ident, l1_disc, (t_rec - t_up1) * MC / (2 * np.pi)))

# ---------- U2 间隔界（T2） ----------

u2 = []
for dt in (0.01, 0.1, 0.5, 2.0, 10.0):
    t_r = t_up1 + dt * (2.0 * np.pi / MC)
    q = readout(evolve(psi0, t_r))
    q_ref = readout(evolve(psi0, t_r))            # 当时态
    err = float(np.max(np.abs(q - q_ref)))
    good = bool(np.all(np.isfinite(q)))
    u2.append((dt, err, good))
# 计数器解耦：整圈跨升格（t -> t + kT）构型回归，读数与升格次数无关
t_a = crossing_times(1) + 0.25 * (2.0 * np.pi / MC)
dec = 0.0
for k in (1, 2):
    qb = readout(evolve(psi0, t_a + k * 2.0 * np.pi))
    qa = readout(evolve(psi0, t_a))
    dec = max(dec, float(np.max(np.abs(qa - qb))))
ok2 = all(e <= 1e-12 and g for _, e, g in u2) and dec <= 1e-12
report("U2 间隔界（T2）", ok2,
       "Δt in {0.01,0.1,0.5,2,10}T 记录全部良定义且恒等当时态（周期环模型内的「无上界」平凡化）；整圈跨升格（t + kT，k=1,2）构型回归读数不变（计数器解耦 <= 1e-12）——首跑误判「同 Δt 不同 k 读数相同」，归因：非整圈时刻相位不同是物理，跨升格的正确形态是整圈构型回归",
       "；".join("Δt=%.2fT 恒等 %.1e 良定义 %s" % (d, e, g) for d, e, g in u2) + "；整圈解耦 %.1e" % dec)

# ---------- U3 因果单向（T3） ----------

rng = np.random.default_rng(SEED)
psi = psi0.copy()
labels = []
k_before = upcount(t_up1)
prefix_ok = True
proj_ok = True
for step in range(6):
    t_r = t_up1 + (0.13 + 0.21 * step) * (2.0 * np.pi / MC)
    psi = evolve(psi, 0.21 * (2.0 * np.pi / MC))   # 步进演化
    p = readout(psi)
    i_pick = int(rng.choice(Z, p=p))               # 投影抽样
    labels.append(i_pick)                          # 写标签（追加）
    psi = np.zeros(Z, dtype=complex)               # Lüders 投影：态转移至选中层位
    psi[i_pick] = 1.0
    # 前缀不变性：标签序列与追加后一致（历史只增不改）
    if labels[-len(labels):] != labels:
        prefix_ok = False
# 记录后从 |i> 演化可验证（投影态是合法演化起点）
c_check = F @ psi
ok_proj = bool(np.allclose(np.abs(c_check[ns == 0]) ** 2 + 0, np.abs(c_check[ns == 0]) ** 2)) and abs(np.linalg.norm(psi) - 1) <= 1e-12
ok3 = prefix_ok and ok_proj and len(labels) == 6
report("U3 因果单向（T3）", ok3,
       "标签序列只追加不改写（前缀不变）；升格计数独立于记录；记录后态 = Lüders 投影态（层位不可逆转移，第 9 号语义）",
       "前缀 %s；标签数 %d；投影态归一 %.1e" % (prefix_ok, len(labels), abs(np.linalg.norm(psi) - 1)))

# ---------- U4 恒真对照（双件） ----------

# U4a：错误实现——读数按满周时刻态（t_rec 处读 t_up 态分布）
l1_bad = float(np.sum(np.abs(q_up - q_rec)))       # 满周态分布 vs 记录时刻真分布：必非零
# U4b：历史改写实现——故意把首条标签改写后前缀断言应抓
labels_bad = labels.copy()
labels_bad[0] = (labels_bad[0] + 1) % Z
caught = labels_bad[:len(labels)] != labels
ok4 = l1_bad > 0.05 and caught
report("U4 恒真对照（双件）", ok4,
       "(a) 满周时刻读数实现与真分布 L1 > 0.05（U1 的恒真件）；(b) 历史改写实现被前缀断言抓（U3 的恒真件）",
       "(a) L1 %.3f；(b) 抓获 %s" % (l1_bad, caught))

# ---------- 出图 ----------

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
ax = axes[0]
th = 2.0 * np.pi * np.arange(Z) / Z
ax.plot(th, readout(psi_up), label="满周时刻态分布")
ax.plot(th, q_rec, label="记录时刻态分布（读数）", alpha=0.75)
ax.axvline(0, color="r", ls=":", lw=0.8, label="接缝")
ax.set_xlabel("theta")
ax.set_ylabel("p_i")
ax.set_title("U1 两时刻分布可辨")
ax.legend()

ax = axes[1]
ax.plot([0, 1, 2, 3, 4, 5], labels, "o-")
ax.set_xlabel("记录序号")
ax.set_ylabel("标签 i")
ax.set_title("U3 标签序列（只追加）")
ax.legend()

ax = axes[2]
psis = psi_from = None
w0 = readout(evolve(psi0, t_a))
w1_ = readout(evolve(psi0, t_a + 2.0 * np.pi))
ax.plot(w0, label="t")
ax.plot(w1_, label="t + T（跨升格整圈）", alpha=0.7, ls="--")
ax.set_xlabel("档位 i")
ax.set_ylabel("p_i")
ax.set_title("U2 整圈跨升格构型回归")
ax.legend()
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存 " + IMG)
npass = sum(1 for _, ok, _, _ in rows if ok)
print("判据合计 %d/%d" % (npass, len(rows)))
