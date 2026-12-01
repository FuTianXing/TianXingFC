# -*- coding: utf-8 -*-
r"""
p2002_3d_real_dynamics.py

[第2002号 P3-12攻坚阶段5·J6] 三维真实动力学：可分离束缚格点上的不注入计数

承接理论攻坚/P3-12攻坚计划 阶段5 判据 J6。第 1890 号已做三维，但份额剖面是
构造性各向同性高斯；本轮的剖面由三维真实本征态演化给出（可分离哈密顿量
H = H_x + H_y + H_z，本征矢为张量积）。

判据（先立，再实现）
--------------------
J6a 计数收敛：三维随机叠加初条件，计数占比对演化时间平均 rho_lim 的逐站 TVD
    随 n 按 n^-1/2（斜率 -0.5+/-0.2），末档 <0.02。
J6b 不注入：同计数对构造剖面（三维基态模方）的 TVD 收敛到剖面距离（差 <0.02、
    距离 >0.1）。
J6c 碰撞计平台：rho_lim 的密度平方加权对 rho_lim 的 TVD 停平台（|s|<0.10、
    末档 >0.05、首末档比 <1.3）。
J6d 维度无关结构：把 J6a/J6c 的判定方向与第 1998 号一维读数（收敛斜率
    -0.5105、碰撞平台 0.101345）对照，结构一致、平台数值可变；判据结构
    不因维度改变。

确定性种子 20261205。图存 images/p2002_3d_real_dynamics.png。
"""
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

L = 12
JC = L // 2
KAPPA = 1.0
KXYZ = [0.15, 0.19, 0.23]
SEED = 20261205
NS = np.array([10000, 25000, 62500, 156250, 390625])
REPS = 3
BATCH = 500
REF_1D_SLOPE = -0.5105
REF_1D_COL = 0.101345


def build_H1(K):
    j = np.arange(L)
    d = j - JC
    d = np.where(d > L / 2, d - L, d)
    V = 0.5 * K * d ** 2
    H = np.diag(V + 2.0 * KAPPA)
    H += np.diag(-KAPPA * np.ones(L - 1), 1) + np.diag(-KAPPA * np.ones(L - 1), -1)
    H[0, L - 1] = -KAPPA
    H[L - 1, 0] = -KAPPA
    return H


def tv(freq, target):
    return 0.5 * np.abs(freq - target).sum()


def slope(xs, ys):
    return float(np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)[0])


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    Hx = build_H1(KXYZ[0])
    Hy = build_H1(KXYZ[1])
    Hz = build_H1(KXYZ[2])
    Ex, Px = np.linalg.eigh(Hx)
    Ey, Py = np.linalg.eigh(Hy)
    Ez, Pz = np.linalg.eigh(Hz)
    print("=" * 76)
    print("第2002号 P3-12阶段5 J6：三维真实动力学的计数收敛")
    print("=" * 76)
    print(f"L = {L}, L^3 = {L**3}, K_xyz = {KXYZ}, E1x[0..1] = {np.round(Ex[:2],6)}")

    # 三维本征态：n_vec in {0,1}^3，能量为和
    nvecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    M = len(nvecs)
    w = rng.dirichlet(np.ones(M))
    phases = rng.uniform(0.0, 2.0 * np.pi, M)
    c = np.sqrt(w) * np.exp(1j * phases)
    Ev = np.array([Ex[a] + Ey[b] + Ez[cc] for a, b, cc in nvecs])

    # 站点坐标与三维波函数表
    idx = np.arange(L ** 3)
    ii, jj, kk = np.unravel_index(idx, (L, L, L))
    # Psi[s, m] = phi_a(i) phi_b(j) phi_c(k)
    Psi = np.zeros((L ** 3, M), dtype=complex)
    for m, (a, b, cc) in enumerate(nvecs):
        Psi[:, m] = Px[ii, a] * Py[jj, b] * Pz[kk, cc]
    # rho_lim 与构造剖面
    rho_lim = (np.abs(Psi) ** 2) @ (np.abs(c) ** 2)
    rho_lim /= rho_lim.sum()
    rho_const = np.abs(Psi[:, 0]) ** 2
    rho_const /= rho_const.sum()
    dist = tv(rho_lim, rho_const)
    mask = rho_lim > 1e-10
    Lsub = int(mask.sum())
    rho_sub = rho_lim[mask] / rho_lim[mask].sum()
    Psi_sub = Psi[mask, :]
    print(f"权重 |c|^2 = {np.round(np.abs(c)**2, 4)}")
    print(f"rho_lim 归一化误差 = {abs(rho_lim.sum()-1.0):.2e}, Delta(rho_lim, rho_const) = {dist:.6f}")
    print(f"rho_lim 支撑(>1e-10) = {Lsub} / {L**3}")

    tau = 2.0 * np.pi / (Ev[1] - Ev[0])
    print(f"tau = {tau:.4f}")

    def evolving_counts(n, rng, mean_dt):
        times = np.cumsum(mean_dt * rng.uniform(0.5, 1.5, size=n))
        counts = np.zeros(Lsub)
        for s in range(0, n, BATCH):
            t = times[s:s + BATCH]
            ph = np.exp(-1j * np.outer(t, Ev)) * c[None, :]
            psi = Psi_sub @ ph.T                  # (Lsub, B)
            p = np.abs(psi) ** 2
            p /= p.sum(axis=0, keepdims=True)
            cum = np.cumsum(p, axis=0)
            u = rng.random(len(t))
            site = (cum < u[None, :]).sum(axis=0)
            counts += np.bincount(site, minlength=Lsub)
        out = np.zeros(L ** 3)
        out[mask] = counts / n
        return out

    def static_counts(rho, n, rng):
        cum = np.cumsum(rho)
        counts = np.zeros(Lsub)
        for s in range(0, n, 250000):
            b = min(250000, n - s)
            u = rng.random(b)
            site = (cum[None, :] < u[:, None]).sum(axis=1)
            counts += np.bincount(site, minlength=Lsub)
        out = np.zeros(L ** 3)
        out[mask] = counts / n
        return out

    print("-" * 76)
    ev_lim, ev_const = [], []
    for n in NS:
        al, ac = [], []
        for _ in range(REPS):
            f = evolving_counts(n, rng, tau)
            al.append(tv(f, rho_lim))
            ac.append(tv(f, rho_const))
        ev_lim.append(float(np.mean(al)))
        ev_const.append(float(np.mean(ac)))
        print(f"J6a n={n:>7d}  TVD->rho_lim={ev_lim[-1]:.6f}  TVD->rho_const={ev_const[-1]:.6f}")
    s_a = slope(NS, ev_lim)
    print(f"J6a 斜率 = {s_a:.4f}, 末档 = {ev_lim[-1]:.6f}, 首末比 = {ev_lim[0]/ev_lim[-1]:.2f}")
    print(f"J6b 末档 vs Delta: |{ev_const[-1]:.6f} - {dist:.6f}| = {abs(ev_const[-1]-dist):.6f}")

    print("-" * 76)
    w2 = rho_lim ** 2
    w2 /= w2.sum()
    w2_sub = w2[mask] / w2[mask].sum()
    col = []
    for n in NS:
        acc = [tv(static_counts(w2_sub, n, rng), rho_lim) for _ in range(REPS)]
        col.append(float(np.mean(acc)))
        print(f"J6c 碰撞计 n={n:>7d}  TVD->rho_lim={col[-1]:.6f}")
    s_c = slope(NS, col)
    print(f"J6c 斜率 = {s_c:.4f} (|s|<0.10), 末档 = {col[-1]:.6f} (>0.05), 首末比 = {col[0]/col[-1]:.3f} (<1.3)")

    print("=" * 76)
    J6a = (abs(s_a + 0.5) <= 0.2) and (ev_lim[-1] < 0.02)
    J6b = (abs(ev_const[-1] - dist) < 0.02) and (dist > 0.1)
    J6c = (abs(s_c) < 0.10) and (col[-1] > 0.05) and (col[0] / col[-1] < 1.3)
    struct_ok = (ev_lim[-1] < ev_lim[0]) and (col[-1] > ev_lim[-1] * 5) and (abs(s_a + 0.5) <= 0.2)
    J6d = struct_ok
    print(f"J6d 维度无关结构：3D 收敛斜率 {s_a:.3f}（1D 参考 {REF_1D_SLOPE}），"
          f"3D 碰撞平台 {col[-1]:.4f}（1D 参考 {REF_1D_COL}，数值可变），结构一致 {struct_ok}")
    verdict = [("J6a", J6a), ("J6b", J6b), ("J6c", J6c), ("J6d", J6d)]
    print("判据：" + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in verdict))
    print(f"合计 {sum(v for _, v in verdict)}/{len(verdict)}")

    # ---------------- 图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    ax = axes[0, 0]
    mid = rho_lim.reshape(L, L, L)[:, :, JC]
    im = ax.imshow(mid, origin="lower")
    ax.set_title("J6a rho_lim 中心切片（z=中心）")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[0, 1]
    ax.loglog(NS, ev_lim, "o-", label="演化臂 → 演化剖面")
    ax.loglog(NS, ev_const, "s-", label="演化臂 → 构造剖面")
    ax.loglog(NS, col, "D-", label="碰撞计 → 演化剖面")
    ax.plot(NS, ev_lim[0] * np.sqrt(NS[0] / NS), "k--", alpha=0.5, label="n^{-1/2} 参考")
    ax.axhline(dist, color="gray", ls=":")
    ax.set_xlabel("计数数 n")
    ax.set_ylabel("逐站 TVD")
    ax.set_title("J6a/b/c 三维两臂三目标")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    labels = ["3D 演化→演化", "3D 演化→构造", "3D 碰撞计"]
    vals = [ev_lim[-1], ev_const[-1], col[-1]]
    ax.bar(range(3), vals, color=["C0", "C0", "C3"], alpha=0.75)
    ax.axhline(dist, color="gray", ls=":", label="剖面距离")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("末档 TVD")
    ax.set_title("J6d 末档对照")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.bar([0, 1], [REF_1D_COL, col[-1]], color=["C2", "C3"], alpha=0.75)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["1D（第1998号）", "3D（本轮）"], fontsize=9)
    ax.set_ylabel("碰撞计平台 TVD")
    ax.set_title("J6d 维度无关：结构同、数值变")

    fig.tight_layout()
    fig.savefig("images/p2002_3d_real_dynamics.png", dpi=140)
    print(f"图已存 images/p2002_3d_real_dynamics.png，用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
