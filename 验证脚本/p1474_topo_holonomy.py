#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1474 号：偏振的拓扑 holonomy——U(1) 联络的格点实现。

链接变量 U_ij = exp(i(psi_j - psi_i))，闭合回路的相位累积 = arg(prod U)。
psi = alpha * theta（theta 绕原点多值）：
  alpha=0 单值 -> 0；alpha=1/2 -> +-pi（偏振 e -> -e）；
  alpha=1 -> 0（2pi 在 U(1) 下不可见）；alpha=1/4 -> +-pi/2。
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def loop_path(c, h):
    pts = []
    for i in range(c - h, c + h):
        pts.append((i, c - h))
    for j in range(c - h, c + h):
        pts.append((c + h, j))
    for i in range(c + h, c - h, -1):
        pts.append((i, c + h))
    for j in range(c + h, c - h, -1):
        pts.append((c - h, j))
    pts.append((c - h, c - h))
    return pts


def holonomy(theta, alpha, path):
    """沿路径 unwrap theta 再取 alpha*theta，累积 = 端点差（无主值歧义）。"""
    th = np.array([theta[p] for p in path])
    th_u = np.unwrap(th)
    psi = alpha * th_u
    total = float(psi[-1] - psi[0])
    e = rot_z(total) @ np.array([1.0, 0.0, 0.0])
    return total, e


def main():
    print("=" * 78)
    print("第 1474 号：偏振的拓扑 holonomy（U(1) 联络的格点实现）")
    print("=" * 78)

    N = 64
    c = N // 2
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    x = ii - c
    y = jj - c
    theta = np.arctan2(y, x)
    path = loop_path(c, 6)

    def run(alpha, pth=None):
        return holonomy(theta, alpha, pth if pth is not None else path)

    tot0, e0 = run(0.0)
    report("V1", "alpha=0（单值）：累积 %.3e、偏振差 %.3e（均须 ~0）"
           % (tot0, np.linalg.norm(e0 - np.array([1.0, 0, 0]))),
           abs(tot0) < 1e-12 and np.linalg.norm(e0 - np.array([1.0, 0, 0])) < 1e-12)

    tot_h, e_h = run(0.5)
    report("V2", "alpha=1/2：累积 %.6f（期望 +-pi）、偏振 e -> -e（差 %.6f）"
           % (tot_h, np.linalg.norm(e_h + np.array([1.0, 0, 0]))),
           abs(abs(tot_h) - np.pi) < 1e-9
           and np.linalg.norm(e_h + np.array([1.0, 0, 0])) < 1e-9)

    tot_1, e_1 = run(1.0)
    report("V3", "alpha=1：累积 %.6f（期望 2pi）、偏振不变（2pi 在 U(1) 下不可见）"
           % tot_1,
           abs(abs(tot_1) - 2.0 * np.pi) < 1e-9
           and np.linalg.norm(e_1 - np.array([1.0, 0, 0])) < 1e-9)

    tot_q, e_q = run(0.25)
    ang = np.arctan2(e_q[1], e_q[0])
    report("V4", "alpha=1/4：累积 %.6e（期望 +-pi/2）、偏振转角 %.6f（期望 +-pi/2）"
           % (tot_q, ang), abs(abs(tot_q) - np.pi / 2) < 1e-9
           and abs(abs(ang) - np.pi / 2) < 1e-9)

    # V5 恒真：同一半绕数场，路径不包围奇点 -> 0
    path2 = loop_path(c + 12, 3)
    tot_v, e_v = holonomy(theta, 0.5, path2)
    report("V5", "半绕数场、不包围奇点的路径：累积 %.3e（须 ~0，证明 holonomy 是拓扑的）"
           % tot_v, abs(tot_v) < 1e-9)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        alphas = [0.0, 0.25, 0.5, 1.0]
        vals = [abs(run(a)[0]) for a in alphas]
        ax[0].bar([r"$\alpha=0$", r"$1/4$", r"$1/2$", r"$1$"], vals, width=0.55)
        ax[0].axhline(np.pi, color="k", ls="--", lw=0.8, label=r"$\pi$")
        ax[0].axhline(np.pi / 2, color="k", ls=":", lw=0.8, label=r"$\pi/2$")
        ax[0].set_ylabel("闭合回路相位累积")
        ax[0].set_title("(a) 多值场的拓扑 holonomy")
        ax[0].legend(fontsize=8)

        th = np.linspace(-np.pi, np.pi, 400)
        ax[1].plot(th, 0.5 * th, lw=1.4, label=r"$\psi=\theta/2$")
        ax[1].plot(th, th, lw=1.0, ls="--", label=r"$\psi=\theta$")
        ax[1].set_xlabel(r"$\theta$")
        ax[1].set_ylabel(r"$\psi$")
        ax[1].set_title("(b) 两种多值场在分支处的跳变")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1474_topo_holonomy.png", dpi=150)
        print("figure saved: images/p1474_topo_holonomy.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
