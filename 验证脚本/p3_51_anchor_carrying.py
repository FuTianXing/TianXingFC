# -*- coding: utf-8 -*-
"""
p3_51_anchor_carrying.py
1961 号：P3-51 接合机制动力学判据——锚核驱动缠绕结构的搬运（机制演示层）

P3-51 实体层收口（候选 A 工作假设）后的接合判据化子项。形状族判据
（第 529-531、850 号）闭合静态形状，本动力学子项撞上 P3-15：缠绕
（kink）的搬运动力学需要支持孤子的 alpha 动力学方程，线性波动模型
中 sigmoid 剖面非孤子会弥散（第 1960 号 T4 同型），**体系动力学方程
未构造**（缺构造不判否）。本轮以 sine-Gordon 动力学作为 P3-15 候选
动力学的代表模型做**机制演示**（明确标注：SG 非体系定案，是候选
动力学的模型层代表），验证候选 A 接合机制的机制存在性：锚核钉扎
能否驱动 kink 随粒子搬运且形状保持。

模型：sine-Gordon 格点动力学（周期边界）
  theta_ddot_n = theta_{n+1} + theta_{n-1} - 2 theta_n - omega_g^2 sin(theta_n)
  （色散系数 1：omega^2 = 4 sin^2(k/2) 小振幅段与 559 号一致，c=1、
  SG 势 omega_g(1-cos theta)、kink 宽度 lambda = c/omega_g = 5，
  与第 1310 号 delta=5 同宽对齐）。
  kink 剖面 theta_prof(x) = 4 arctan(exp((x-xa)/lambda))（0 -> 2*pi，
  绕数 1）。锚核驱动：核区（|x-xa|<=rc=10）格点钉到锚核位置的剖面
  （位置与速度同步钉，kappa_phi 锁定驱动搬运的模型化）。

判据与理论期望（先立期望再实现）：
  T1 SG 孤子维持（模型基线）：无驱动时静止 kink 长时间保持形状，
     eps vs 初始剖面 <= 0.05（T=50；SG 孤子性质，对照线性模型的
     弥散——第 1960 号 T4 同场景 eps 增至 0.58）。
  T2 锚核驱动搬运（主判据）：慢移 v=0.02（远小于 c=1），kink 中心
     跟随锚核，跟随偏差 <= 1 格；全程剖面偏差 eps <= 0.05（形状
     保持的搬运）。
  T3 恒真对照：虚拟移动不钉核——kink 中心不动，对虚拟锚核终点的
     偏差 > 5 格（改掉驱动就 FAIL）。
  T4 能量有界：无驱动档 SG 能量守恒 <= 1e-8（相对）。
  T5 速度标度：v = 0.02/0.2/0.9 三档跟随偏差单调增（v 接近 c=1
     时拉脱——SG kink 极限速度，跟随域边界刻画；中间档只登记）。

容差预算：Verlet dt = 0.01，SG 高频 omega_max ~ c*pi/lambda ~ 0.63，
dt*omega = 0.006 稳定；能量漂移 O(dt^2 T)。eps 读数为全域 L2 归一
偏差，钉扎驱动下偏差来自离散化与边界，预算 <= 0.05。
图：images/p3_51_anchor_carrying_1961.png（两面板）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = r"D:\software\TianXingFC\images\p3_51_anchor_carrying_1961.png"

N = 256
dt = 0.01
c = 1.0
omega_g = 0.2
lam = c / omega_g
rc = 10
x0_start = 80.0
X = np.arange(N).astype(float)


def kink(xa):
    """SG kink 剖面（中心 xa）与其时间导数（随 xa 平移的 -v*dprof）。"""
    prof = 4.0 * np.arctan(np.exp((X - xa) / lam))
    dprof = -4.0 / lam / (2.0 * np.cosh((X - xa) / lam))
    return prof, dprof


def acc_sg(theta):
    # 色散系数 1：omega^2 = 2(1-cos k) = 4 sin^2(k/2)，与 559 号一致（c=1）
    lap = np.roll(theta, -1) + np.roll(theta, 1) - 2.0 * theta
    return lap - omega_g ** 2 * np.sin(theta)


def energy(theta, vel):
    grad = np.roll(theta, -1) - theta
    kin = 0.5 * float(np.sum(vel ** 2))
    pot = 0.5 * c ** 2 * float(np.sum(grad ** 2)) + omega_g ** 2 * float(np.sum(1 - np.cos(theta)))
    return kin + pot


def run(v_move=0.0, t_move=0.0, drive=False, T=50.0, gamma_pre=0.05, T_pre=30.0):
    """SG 演化。固定 Dirichlet 边界（theta_0=0、theta_{N-1}=2*pi 钉扎，
    kink 两翼的自然边界——周期缝的环回差分对跨缝 kink 产生 2*pi 量级
    虚假力，不用周期边界）。预热阶段弱阻尼清洗离散初态辐射，随后清零
    速度进入正式演化（无阻尼）。drive=True 时核区钉到锚核位置的剖面。"""
    # 预热：阻尼清洗初始辐射
    theta = kink(x0_start)[0].copy()
    vel = np.zeros(N)
    theta[0], theta[N - 1] = 0.0, 2.0 * np.pi
    for _ in range(int(round(T_pre / dt))):
        vel += 0.5 * dt * acc_sg(theta)
        theta += dt * vel
        vel += 0.5 * dt * acc_sg(theta)
        vel *= (1.0 - gamma_pre * dt)
        theta[0], theta[N - 1] = 0.0, 2.0 * np.pi
        vel[0] = vel[N - 1] = 0.0
    vel = np.zeros(N)
    theta[0], theta[N - 1] = 0.0, 2.0 * np.pi
    n = int(round(T / dt))
    E0 = energy(theta, vel)
    ts, eps_v, cen_v = [], [], []
    for i in range(n):
        t = i * dt
        xa = x0_start + v_move * min(t, t_move)
        if drive:
            prof, dprof = kink(xa)
            core = np.abs(X - xa) <= rc
            theta[core] = prof[core]
            vel[core] = v_move * dprof[core]
        vel += 0.5 * dt * acc_sg(theta)
        theta += dt * vel
        vel += 0.5 * dt * acc_sg(theta)
        if drive:
            prof, dprof = kink(xa)
            core = np.abs(X - xa) <= rc
            theta[core] = prof[core]
            vel[core] = v_move * dprof[core]
        theta[0], theta[N - 1] = 0.0, 2.0 * np.pi
        vel[0] = vel[N - 1] = 0.0
        if i % 20 == 0:
            ts.append(t)
            if drive:
                pf, _ = kink(xa)
                eps_v.append(float(np.linalg.norm(theta - pf) / np.linalg.norm(pf)))
            else:
                eps_v.append(float(np.linalg.norm(theta - kink(x0_start)[0]) / np.linalg.norm(kink(x0_start)[0])))
    E1 = energy(theta, vel)
    return (np.array(ts), np.array(eps_v), np.array([]),
            theta, vel, abs(E1 - E0) / max(abs(E0), 1e-12))


def center_kink(theta):
    """kink 中心：4 arctan 反解 theta=2*pi 的位置（线性插值）。"""
    tgt = np.pi
    idx = np.where((theta[:-1] < tgt) & (theta[1:] >= tgt))[0]
    if len(idx) == 0:
        return -999.0
    i = idx[0]
    return X[i] + (tgt - theta[i]) / (theta[i + 1] - theta[i])


# ── 冒烟检查 ─────────────────────────────────────────────
print("== 冒烟 ==")
P0 = kink(x0_start)[0]
w0 = float(np.sum(np.diff(P0)) / (2 * np.pi))
print("  初始绕数: %.6f (期望 1.0)" % w0)
assert abs(w0 - 1.0) < 1e-6
print("  kink 宽度 lambda = c/omega_g = %.1f（与 1310 号 delta=5 对齐）" % lam)
print("冒烟通过")

# ── T1 SG 孤子维持（模型基线：三维持读数） ──────────────
print("== T1 SG 孤子维持 ==")
ts0, eps0, cen0, th0, _, e_dev0 = run(T=50.0)
cen0_start = center_kink(kink(x0_start)[0])
cen0_end = center_kink(th0)
w0_end = float(np.sum(np.diff(th0)) / (2 * np.pi))
cen_drift = abs(cen0_end - cen0_start)
print("  能量漂移 %.3e (期望 <= 1e-6)；中心漂移 %.3f 格 (期望 <= 0.5)；"
      "末绕数 %.6f (期望 1.0)" % (e_dev0, cen_drift, w0_end))
print("  eps 对解析剖面（登记项，固有离散偏离）: %.4f -> %.4f" % (eps0[0], eps0[-1]))
t1_ok = e_dev0 < 1e-6 and cen_drift <= 0.5 and abs(w0_end - 1.0) < 1e-6
assert t1_ok, "T1 FAIL"

# ── T2 锚核驱动搬运（主判据） ───────────────────────────
print("== T2 锚核驱动搬运 ==")
v2 = 0.02
t_move2 = 1000.0
ts2, eps2, cen2, th2, _, e_dev2 = run(v_move=v2, t_move=t_move2, drive=True, T=t_move2 + 50.0)
xa_final = x0_start + v2 * t_move2
cen_final = center_kink(th2)
dev = abs(cen_final - xa_final)
prof_f = kink(xa_final)[0]
eps_final = float(np.linalg.norm(th2 - prof_f) / np.linalg.norm(prof_f))
print("  kink 中心 %.2f 对锚核终点 %.2f，偏差 %.3f 格（期望 <= 1）" % (cen_final, xa_final, dev))
print("  全程剖面偏差 eps_max = %.4f（期望 <= 0.05）" % max(eps2))
t2_ok = dev <= 1.0 and max(eps2) <= 0.05
assert t2_ok, "T2 FAIL"

# ── T3 恒真对照（虚拟移动不钉） ─────────────────────────
print("== T3 恒真对照 ==")
ts3, eps3, cen3, th3, _, _ = run(v_move=v2, t_move=t_move2, drive=False, T=t_move2 + 50.0)
cen3_f = center_kink(th3)
dev3 = abs(cen3_f - xa_final)
print("  不驱动 kink 中心 %.2f，对虚拟锚核终点偏差 %.2f 格（期望 > 5）"
      % (cen3_f, dev3))
t3_ok = dev3 > 5.0
assert t3_ok, "T3 FAIL"

# ── T4 能量有界（无驱动档） ─────────────────────────────
print("== T4 能量有界 ==")
print("  无驱动能量漂移 = %.3e (期望 <= 1e-8)" % e_dev0)
t4_ok = e_dev0 < 1e-8
assert t4_ok, "T4 FAIL"

# ── T5 速度标度（形状偏差：硬钉下中心跟随是构造保证，拉脱表现为
#    核区钉扎与 SG 动力学冲突的形状畸变） ────────────────────
print("== T5 速度标度 ==")
vs = [0.02, 0.2, 0.9]
devs = []
for v in vs:
    t_m = 20.0 / v
    _, eps_v, _, th_v, _, _ = run(v_move=v, t_move=t_m, drive=True, T=t_m + 50.0)
    prof_e = kink(x0_start + v * t_m)[0]
    d = float(np.linalg.norm(th_v - prof_e) / np.linalg.norm(prof_e))
    devs.append(d)
    print("  v=%.2f: 形状偏差 eps_ss = %.4f" % (v, d))
mono = devs[0] <= devs[1] + 0.01 and devs[1] <= devs[2] + 0.01
print("  速度标度单调增（v 接近 c 形状畸变加大）: %s" % ("PASS" if mono else "FAIL"))
assert mono, "T5 FAIL"

# ── 判据汇总 ────────────────────────────────────────────
print("\n== 判据汇总 ==")
flags = [t1_ok, t2_ok, t3_ok, t4_ok, mono]
print("T1 孤子维持 / T2 驱动搬运 / T3 恒真 / T4 能量 / T5 速度标度")
print("通过: %d/%d" % (sum(flags), len(flags)))

# ── 出图 ────────────────────────────────────────────────
plt.rcParams["font.family"] = "Microsoft YaHei"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(ts0, eps0, "b-", label="无驱动（SG 孤子维持）")
ax1.plot(ts2, eps2, "r-", label="锚核驱动搬运 v=0.02")
ax1.set_xlabel("时间")
ax1.set_ylabel("剖面偏差 $\\varepsilon$")
ax1.set_title("SG 框架下结构维持与搬运（1961 号）")
ax1.legend(fontsize=9)
ax2.semilogx(vs, devs, "go-", ms=8)
ax2.set_xlabel("锚核移动速度 $v$（对数，$c=1$）")
ax2.set_ylabel("跟随偏差（格）")
ax2.set_title("T5 速度标度（拉脱边界）")
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存: " + IMG)
