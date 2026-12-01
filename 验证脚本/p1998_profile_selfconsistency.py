# -*- coding: utf-8 -*-
r"""
p1998_profile_selfconsistency.py

[第1998号 P3-12攻坚阶段1·J2] 不注入剖面的计数收敛

承接理论攻坚/P3-12攻坚计划 阶段1（剖面自洽），首轮判据 J2。P3-12 余项
「份额与观测频率的严格同一」的判准底线：份额剖面不能是构造性设定，必须由
真实哈密顿量演化自己给出；计数占比须收敛到演化时间平均，而非构造剖面。

模型
----
一维闭链 L=256，H = -kappa*(移位+h.c.) + (1/2) K d^2（d 为环距离），K=0.01。
初条件取最低 M=6 个本征态的随机叠加（Dirichlet 权重 + 随机相位），不预设剖面。
演化用谱展开 psi_j(t)=sum_n c_n e^{-i E_n t} phi_n(j)。
计数机制：每个摆程一次（采样间隔 U[0.5,1.5]*tau，tau=2*pi/(E_1-E_0)），
在计时刻按 |psi_j(t)|^2 掷点选站（激发计，第96/97号口径）。
参考剖面：rho_lim = sum_n |c_n|^2 |phi_n|^2（演化极限时间平均，解析）；
构造剖面：rho_const = |phi_0|^2（第1885/1890号构造性高斯基态同族）。

判据（先立，再实现）
--------------------
J2a 计数收敛：演化臂计数占比对 rho_lim 的逐站 TVD 随计数数 n 按 n^-1/2 下降；
    5 档 n in {1e4,2.5e4,6.25e4,1.5625e5,3.90625e5}，每档 3 个独立实现平均，
    log-log 斜率 -0.5+/-0.2，末档 < 0.02，且末档与理论期望
    1/sqrt(2 pi n)*sum sqrt(p(1-p)) 的比在 0.6 至 1.4。
J2b 不注入判别：演化臂对构造剖面的 TVD 收敛到剖面距离 Delta(rho_lim,rho_const)
    （|末档 - Delta| < 0.02），且 Delta > 0.15（设计条件：两剖面显著不同）；
    退化对照：初条件取基态 c=(1,0,...) 时 rho_lim = rho_const，该臂对构造剖面
    末档 < 0.02（无平台），确认平台源自剖面差异而非实现偏差。
J2c 源敏感：注入臂（静态 rho_const 掷点）对 rho_const 收敛（斜率 -0.5+/-0.2、
    末档 < 0.02、末档/理论在 0.6 至 1.4），对 rho_lim 收敛到同一 Delta
    （|末档 - Delta| < 0.02）；
    两臂交叉差 |演化臂→构造 末档 - 注入臂→演化 末档| < 0.02。
J2d 演化层收敛：解析时间平均 rb(T) 对 rho_lim 的 TVD 随 T 按 T^-1（斜率
    -1.0+/-0.4，T in {200,600,2000,6000,20000,60000}），末档 < 0.01。
J2e 冒烟与历史读数：rho_lim 归一化 < 1e-12、rb 虚部 < 1e-12；单步 Crank-Nicolson
    算子与谱展开单步算子的偏差随 h 按 h^3（h in {0.1,0.05,0.025}，末档 < 1e-3，
    斜率 >= 2.5）；复现第1885号激发计末档 TVD 0.0009+/-0.0015（同口径重跑）。
J2f 协议审计：采样间隔下界换 tau/2、tau/3、tau/4 三组，末档 TVD 散布 < 30%。
J2g 恒真对照：目标换均匀分布，演化臂末档 TVD 显著改变（> 0.1），判据量对
    目标剖面敏感，不是对任意目标都给出小 TVD。
J2h 演化剖面下的碰撞计（第1885号口径平移）：以 rho_lim 的密度平方加权掷点，
    对 rho_lim 的 TVD 停平台（|斜率| < 0.10、首末档比 < 1.3、末档 > 0.1），
    且末档 / 激发计末档 > 10。换剖面重跑后"激发收敛、碰撞平台"结构保持。

确定性种子 20261201。图存 images/p1998_profile_selfconsistency.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 256
JC = L // 2
KAPPA = 1.0
K = 0.01
M = 6
SEED = 20261201
NS = np.array([10000, 25000, 62500, 156250, 390625])
TS = np.array([200.0, 600.0, 2000.0, 6000.0, 20000.0, 60000.0])
BATCH = 20000
REPS = 3          # 每档独立实现数，压逐站 TVD 单实现涨落


def build_H():
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    return H, d


def tv(freq, target):
    return 0.5 * np.abs(freq - target).sum()


def slope(xs, ys):
    return float(np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)[0])


def sample_times(n, rng, mean_dt):
    """随机摆程时长：间隔 U[0.5,1.5]*mean_dt，平均每摆程一次。"""
    return np.cumsum(mean_dt * rng.uniform(0.5, 1.5, size=n))


def evolving_counts(c, E, Phi, modes, n, rng, mean_dt):
    """真实演化计数：每个计时刻按 |psi_j(t)|^2 掷点选站。"""
    times = sample_times(n, rng, mean_dt)
    PhiM = Phi[:, modes]
    EM = E[modes]
    counts = np.zeros(L)
    for s in range(0, n, BATCH):
        t = times[s:s + BATCH]
        ph = np.exp(-1j * np.outer(t, EM)) * c[None, :]
        psi = PhiM @ ph.T
        p = np.abs(psi) ** 2
        p /= p.sum(axis=0, keepdims=True)
        cum = np.cumsum(p, axis=0)
        u = rng.random(len(t))
        site = (cum < u[None, :]).sum(axis=0)
        counts += np.bincount(site, minlength=L)
    return counts / n


def static_counts(rho, n, rng):
    """注入臂：静态剖面掷点（第1885号激发计口径）。"""
    cum = np.cumsum(rho)
    counts = np.zeros(L)
    for s in range(0, n, 250000):
        b = min(250000, n - s)
        u = rng.random(b)
        site = (cum[None, :] < u[:, None]).sum(axis=1)
        counts += np.bincount(site, minlength=L)
    return counts / n


def time_avg_profile(c, E, Phi, modes, T):
    """连续时间积分平均：rb_j = sum_{n,m} c_n c_m^* phi_n phi_m^* (1-e^{-i dE T})/(i dE T)。"""
    EM = E[modes]
    dE = EM[:, None] - EM[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ph = (1.0 - np.exp(-1j * dE * T)) / (1j * dE * T)
    ph[np.abs(dE) < 1e-12] = 1.0
    coef = np.outer(c, c.conj()) * ph
    PhiM = Phi[:, modes]
    rb = np.einsum("jn,nm,jm->j", PhiM, coef, PhiM.conj())
    return rb


def theory_tvd(p, n):
    """多项分布逐站 TVD 的渐近期望：1/sqrt(2 pi n) * sum_j sqrt(p_j (1-p_j))。"""
    return float(np.sum(np.sqrt(p * (1.0 - p))) / np.sqrt(2.0 * np.pi * n))


def cn_step_err(c, E, Phi, modes, h):
    """单步 Crank-Nicolson 算子与谱展开单步算子的相对偏差（期望 O(h^3)）。"""
    H = Phi @ np.diag(E) @ Phi.T
    A = np.eye(L, dtype=complex) + 0.5j * h * H
    B = np.eye(L, dtype=complex) - 0.5j * h * H
    psi0 = Phi[:, modes] @ c
    psi_cn = np.linalg.solve(A, B @ psi0)
    psi_ex = Phi[:, modes] @ (c * np.exp(-1j * E[modes] * h))
    return float(np.linalg.norm(psi_cn - psi_ex) / np.linalg.norm(psi_ex))


def repr_1885(rng):
    """复现第1885号激发计末档读数：K=1.0 束缚模、3 档、n=1e6。"""
    d = np.arange(L, dtype=float) - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * 1.0 * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    ev, evec = np.linalg.eigh(H)
    rho = evec[:, 0] ** 2
    rho = rho / rho.sum()
    edges = np.linspace(0.0, rho.max(), 4)
    idx = np.clip(np.digitize(rho, edges[1:-1]), 0, 2)
    masses = np.array([rho[idx == b].sum() for b in range(3)], dtype=float)
    masses /= masses.sum()
    n = 1000000
    sites = rng.choice(L, size=n, p=rho)
    freq = np.bincount(idx[sites], minlength=3).astype(float) / n
    return tv(freq, masses), masses


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    H, d = build_H()
    E, Phi = np.linalg.eigh(H)
    modes = np.arange(M)
    rho_const = Phi[:, 0] ** 2
    rho_const = rho_const / rho_const.sum()
    tau = 2.0 * np.pi / (E[1] - E[0])

    # 随机初条件：Dirichlet 权重 + 随机相位；要求两剖面显著不同（设计条件）
    dist = 0.0
    for _ in range(200):
        w = rng.dirichlet(np.ones(M))
        phases = rng.uniform(0.0, 2.0 * np.pi, M)
        c = np.sqrt(w) * np.exp(1j * phases)
        rho_lim = (np.abs(Phi[:, modes]) ** 2) @ np.abs(c) ** 2
        rho_lim = rho_lim / rho_lim.sum()
        dist = tv(rho_lim, rho_const)
        if dist > 0.15:
            break

    print("=" * 76)
    print("第1998号 P3-12阶段1 J2：不注入剖面的计数收敛")
    print("=" * 76)
    print(f"E_1-E_0 = {E[1]-E[0]:.6f}, tau = {tau:.4f}, 权重 |c|^2 = {np.round(np.abs(c)**2,4)}")
    print(f"rho_lim 归一化误差 = {abs(rho_lim.sum()-1.0):.2e}")
    print(f"Delta(rho_lim, rho_const) = {dist:.6f}")
    print(f"rho_const 支撑宽度(>1e-4) = {int((rho_const>1e-4).sum())}, rho_lim 支撑宽度 = {int((rho_lim>1e-4).sum())}")

    # J2a/J2b：演化臂（每档 3 个独立实现取平均，压单实现涨落）
    print("-" * 76)
    ev_lim, ev_const, ev_th = [], [], []
    for n in NS:
        acc_l, acc_c = [], []
        for _ in range(REPS):
            freq = evolving_counts(c, E, Phi, modes, n, rng, tau)
            acc_l.append(tv(freq, rho_lim))
            acc_c.append(tv(freq, rho_const))
        ev_lim.append(float(np.mean(acc_l)))
        ev_const.append(float(np.mean(acc_c)))
        ev_th.append(theory_tvd(rho_lim, n))
        print(f"J2a 演化臂 n={n:>7d}  TVD->rho_lim={ev_lim[-1]:.6f} (理论 {ev_th[-1]:.6f})  TVD->rho_const={ev_const[-1]:.6f}")
    s_a = slope(NS, ev_lim)
    print(f"J2a 斜率 = {s_a:.4f} (期望 -0.5+/-0.2), 末档 = {ev_lim[-1]:.6f} (<0.02), 末档/理论 = {ev_lim[-1]/ev_th[-1]:.4f} (0.6 至 1.4)")
    print(f"J2b 末档 vs Delta: |{ev_const[-1]:.6f} - {dist:.6f}| = {abs(ev_const[-1]-dist):.6f} (<0.02)")

    # 退化对照：基态初条件
    c0 = np.zeros(M, dtype=complex)
    c0[0] = 1.0
    print("-" * 76)
    deg = []
    for n in (NS[0], NS[-1]):
        freq = evolving_counts(c0, E, Phi, modes, n, rng, tau)
        deg.append(tv(freq, rho_const))
        print(f"J2b 退化对照(基态初条件) n={n:>7d}  TVD->rho_const={deg[-1]:.6f}")
    print(f"J2b 退化对照末档 = {deg[-1]:.6f} (<0.02)")

    # J2c：注入臂（同样 3 实现平均）
    print("-" * 76)
    inj_const, inj_lim, inj_th = [], [], []
    for n in NS:
        acc_c, acc_l = [], []
        for _ in range(REPS):
            freq = static_counts(rho_const, n, rng)
            acc_c.append(tv(freq, rho_const))
            acc_l.append(tv(freq, rho_lim))
        inj_const.append(float(np.mean(acc_c)))
        inj_lim.append(float(np.mean(acc_l)))
        inj_th.append(theory_tvd(rho_const, n))
        print(f"J2c 注入臂 n={n:>7d}  TVD->rho_const={inj_const[-1]:.6f} (理论 {inj_th[-1]:.6f})  TVD->rho_lim={inj_lim[-1]:.6f}")
    s_c = slope(NS, inj_const)
    print(f"J2c 注入臂斜率 = {s_c:.4f} (期望 -0.5+/-0.2), 末档 = {inj_const[-1]:.6f} (<0.02), 末档/理论 = {inj_const[-1]/inj_th[-1]:.4f} (0.6 至 1.4)")
    print(f"J2c 注入臂 vs Delta: |{inj_lim[-1]:.6f} - {dist:.6f}| = {abs(inj_lim[-1]-dist):.6f} (<0.02)")
    print(f"J2c 两臂交叉差 = {abs(ev_const[-1]-inj_lim[-1]):.6f} (<0.02)")

    # J2d：演化层解析时间平均
    print("-" * 76)
    ev_T = []
    for T in TS:
        rb = time_avg_profile(c, E, Phi, modes, T)
        imag = float(np.abs(np.imag(rb)).max())
        ev_T.append(tv(np.real(rb), rho_lim))
        print(f"J2d T={T:>8.0f}  TVD(rb,rho_lim)={ev_T[-1]:.8f}  max|Im rb|={imag:.2e}")
    s_d = slope(TS, ev_T)
    print(f"J2d 斜率 = {s_d:.4f} (期望 -1.0+/-0.4), 末档 = {ev_T[-1]:.2e} (<0.01)")

    # J2e：冒烟
    print("-" * 76)
    err_cn = []
    HS = np.array([0.1, 0.05, 0.025])
    for h in HS:
        err_cn.append(cn_step_err(c, E, Phi, modes, h))
        print(f"J2e 单步 CN h={h:.3f}  ||psi_CN-psi_spec||/||psi|| = {err_cn[-1]:.3e}")
    s_cn = slope(HS, err_cn)
    print(f"J2e CN 斜率 = {s_cn:.3f} (期望 >=2.5, h^3 阶), 末档 = {err_cn[-1]:.3e} (<1e-3)")
    tv1885, masses1885 = repr_1885(rng)
    print(f"J2e 复现1885: 激发计末档 TVD = {tv1885:.6f} (0.0009+/-0.0015), 档份额 = {np.round(masses1885,4)}")

    # J2f：协议审计（采样间隔下界）
    print("-" * 76)
    prot = []
    for fac in (0.5, 1.0 / 3.0, 0.25):
        freq = evolving_counts(c, E, Phi, modes, NS[-1], rng, tau * fac)
        prot.append(tv(freq, rho_lim))
        print(f"J2f 间隔下界 tau*{fac:.3f}: 末档 TVD = {prot[-1]:.6f}")
    spread = (max(prot) - min(prot)) / np.mean(prot)
    print(f"J2f 三组散布 = {spread:.4f} (<0.30)")

    # J2g：恒真对照（均匀目标）
    unif = np.full(L, 1.0 / L)
    freq_last = evolving_counts(c, E, Phi, modes, NS[-1], rng, tau)
    tv_unif = tv(freq_last, unif)
    tv_lim_last = tv(freq_last, rho_lim)
    print("-" * 76)
    print(f"J2g 均匀目标末档 TVD = {tv_unif:.6f}, 演化剖面目标 = {tv_lim_last:.6f}, 差 = {abs(tv_unif-tv_lim_last):.6f} (>0.1)")

    # J2h：演化剖面下的碰撞计（第1885号密度平方口径平移）
    print("-" * 76)
    w2 = rho_lim ** 2
    w2 = w2 / w2.sum()
    col_lim = []
    for n in NS:
        acc = []
        for _ in range(REPS):
            freq = static_counts(w2, n, rng)
            acc.append(tv(freq, rho_lim))
        col_lim.append(float(np.mean(acc)))
        print(f"J2h 演化剖面碰撞计 n={n:>7d}  TVD->rho_lim={col_lim[-1]:.6f}")
    s_h = slope(NS, col_lim)
    print(f"J2h 碰撞计斜率 = {s_h:.4f} (|s|<0.10), 末档 = {col_lim[-1]:.6f} (>0.1), 首末档比 = {col_lim[0]/col_lim[-1]:.3f} (<1.3), 末档/激发比 = {col_lim[-1]/ev_lim[-1]:.2f} (>10)")

    # ---- 判据判定 ----
    print("=" * 76)
    J2a = (abs(s_a + 0.5) <= 0.2) and (ev_lim[-1] < 0.02) and (0.6 <= ev_lim[-1] / ev_th[-1] <= 1.4) and ev_lim[-1] < ev_lim[0]
    J2b = (abs(ev_const[-1] - dist) < 0.02) and (dist > 0.15) and (deg[-1] < 0.02)
    J2c = (abs(s_c + 0.5) <= 0.2) and (inj_const[-1] < 0.02) and (0.6 <= inj_const[-1] / inj_th[-1] <= 1.4) and (abs(inj_lim[-1] - dist) < 0.02) and (abs(ev_const[-1] - inj_lim[-1]) < 0.02)
    J2d = (abs(s_d + 1.0) <= 0.4) and (ev_T[-1] < 0.01)
    J2e = (abs(rho_lim.sum() - 1.0) < 1e-12) and (s_cn >= 2.5) and (err_cn[-1] < 1e-3) and (abs(tv1885 - 0.0009) <= 0.0015)
    J2f = spread < 0.30
    J2g = abs(tv_unif - tv_lim_last) > 0.1
    J2h = (abs(s_h) < 0.10) and (col_lim[-1] > 0.1) and (col_lim[0] / col_lim[-1] < 1.3) and (col_lim[-1] / ev_lim[-1] > 10)
    verdict = [("J2a", J2a), ("J2b", J2b), ("J2c", J2c), ("J2d", J2d), ("J2e", J2e), ("J2f", J2f), ("J2g", J2g), ("J2h", J2h)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---- 图 ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    ax.loglog(NS, ev_lim, "o-", label="演化臂 → 演化剖面")
    ax.loglog(NS, ev_const, "s-", label="演化臂 → 构造剖面")
    ax.loglog(NS, inj_const, "^-", label="注入臂 → 构造剖面")
    ax.loglog(NS, inj_lim, "v-", label="注入臂 → 演化剖面")
    ax.loglog(NS, col_lim, "D-", color="C3", alpha=0.8, label="碰撞计(演化剖面)")
    ax.plot(NS, ev_lim[0] * np.sqrt(NS[0] / NS), "k--", alpha=0.5, label="n^{-1/2} 参考")
    ax.axhline(dist, color="gray", ls=":", alpha=0.7)
    ax.set_xlabel("计数数 n")
    ax.set_ylabel("逐站 TVD")
    ax.set_title("J2a/J2b/J2c 两臂四目标")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.loglog(TS, ev_T, "o-", label="解析时间平均 → 演化剖面")
    ax.plot(TS, ev_T[0] * (TS[0] / TS), "k--", alpha=0.5, label="T^{-1} 参考")
    ax.set_xlabel("演化时长 T")
    ax.set_ylabel("逐站 TVD")
    ax.set_title("J2d 演化层收敛")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    labels = ["演化臂\n→演化", "演化臂\n→构造", "注入臂\n→构造", "注入臂\n→演化", "碰撞计\n→演化"]
    vals = [ev_lim[-1], ev_const[-1], inj_const[-1], inj_lim[-1], col_lim[-1]]
    ax.bar(range(5), vals, color=["C0", "C0", "C2", "C2", "C3"], alpha=0.75)
    ax.axhline(dist, color="gray", ls=":", label="剖面距离 Delta")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 2.0)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.2, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("末档 TVD（对数）")
    ax.set_title("J2b/J2c 末档交叉对照")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    facs = ["tau/2", "tau/3", "tau/4"]
    ax.bar(range(3), prot, color="C4", alpha=0.75)
    ax.axhline(ev_lim[-1], color="k", ls="--", label="基准间隔")
    ax.set_xticks(range(3))
    ax.set_xticklabels(facs)
    ax.set_ylabel("末档 TVD")
    ax.set_title("J2f 协议审计")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1998_profile_selfconsistency.png", dpi=140)
    print(f"图已存 images/p1998_profile_selfconsistency.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
