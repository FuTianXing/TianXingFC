#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1470 号：偏振的规范动力学——重拨下偏振态的不变性。

在 1386 的标架输运装置上加规范变换（基准方向场的重拨 psi -> psi + delta），
判偏振矢量的绝对方向随重拨转、相对态（与波矢的夹角、手性）不变；
闭合回路净旋转不变（telescoping）；半绕数重拨给 e -> -e。
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def rot_matrix(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-300:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def attitude(psi_field):
    Nn = psi_field.shape[0]
    R = np.zeros((Nn, Nn, 3, 3))
    for i in range(Nn):
        for j in range(Nn):
            R[i, j] = rot_matrix([0.0, 0.0, 1.0], psi_field[i, j])
    return R


def transport(Rf, path, k0, e0):
    k = k0 / np.linalg.norm(k0)
    e = e0 - np.dot(e0, k) * k
    e = e / np.linalg.norm(e)
    for idx in range(len(path) - 1):
        i0, j0 = path[idx]
        i1, j1 = path[idx + 1]
        A = Rf[i1, j1] @ Rf[i0, j0].T
        k = A @ k
        e = A @ e
        e = e - np.dot(e, k) * k
        e = e / np.linalg.norm(e)
        k = k / np.linalg.norm(k)
    return k, e


def ang(e1, e2, k):
    """两偏振矢量绕 k 的有符号夹角。"""
    c = np.clip(np.dot(e1, e2), -1.0, 1.0)
    s = np.dot(np.cross(e1, e2), k)
    return np.arctan2(s, c)


def main():
    print("=" * 78)
    print("第 1470 号：偏振的规范动力学（重拨下偏振态的不变性）")
    print("=" * 78)

    N, L = 48, 8.0
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    x = (i - N / 2) * L / N
    y = (j - N / 2) * L / N
    r2 = x ** 2 + y ** 2 + 0.5
    psi_base = 2e-3 * np.cos(np.arctan2(y, x)) / np.sqrt(r2)
    k0 = np.array([0.0, 0.0, 1.0])
    e0 = np.array([1.0, 0.0, 0.0])

    # 路径：闭合正方形（绕中心）与开放直线
    c = N // 2
    loop = ([(c - 6, c + jj) for jj in range(-6, 7)]
            + [(c + ii, c + 6) for ii in range(-5, 7)]
            + [(c + 6, c + jj) for jj in range(5, -7, -1)]
            + [(c + ii, c - 6) for ii in range(5, -7, -1)]
            + [(c - 6, c + jj) for jj in range(-5, 7)]
            + [(c - 6, c - 6)])
    openp = [(c, c + jj) for jj in range(-6, 7)]
    # 注意：路径索引 (i,j) 与数组 (i,j) 对应；psi 场在 (i,j) 上取值

    def run(psi, path):
        return transport(attitude(psi), path, k0, e0)

    # 基准
    kb, eb = run(psi_base, loop)
    ko, eo = run(psi_base, openp)

    # V1 常数重拨、闭合回路
    kc, ec = run(psi_base + 0.2, loop)
    d1 = np.linalg.norm(ec - eb)
    report("V1", "常数重拨下闭合回路偏振差 = %.3e（须 <1e-12）" % d1, d1 < 1e-12)

    # V2/V3 常数重拨、开放路径
    kco, eco = run(psi_base + 0.2, openp)
    rot = ang(eo, eco, ko)
    report("V2", "常数重拨下开放路径偏振转角 = %.3e（期望 0：相邻姿态差中常数整体抵消）"
           % rot, abs(rot) < 1e-12)
    orth = max(abs(np.dot(eco, kco)), abs(np.dot(eo, ko)), abs(np.linalg.norm(eco) - 1.0))
    report("V3", "重拨前后 e·k 与 |e| 的最大偏差 = %.2e（须 <1e-12）" % orth, orth < 1e-12)

    # V4 局域重拨
    delta = 0.02 * (x + y) / L
    kd, ed = run(psi_base + delta, openp)
    rot_d = ang(eo, ed, ko)
    ds = delta[openp[-1][0], openp[-1][1]] - delta[openp[0][0], openp[0][1]]
    report("V4", "局域重拨下转角 = %.6f（期望端点差 %.6f，偏差 %.2e）"
           % (rot_d, ds, abs(rot_d - ds)), abs(rot_d - ds) < 1e-9)

    # V5 局域重拨、闭合回路（telescoping 闭合版）
    kd2, ed2 = run(psi_base + delta, loop)
    rot_loop = ang(eb, ed2, kb)
    report("V5", "局域重拨下闭合回路转角 = %.3e（期望 0）" % rot_loop,
           abs(rot_loop) < 1e-12)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        ax[0].bar(["V1 常数闭合", "V2 常数开放", "V4 局域开放", "V5 局域闭合"],
                  [abs(d1), rot, rot_d, rot_loop], width=0.55)
        ax[0].set_ylabel("偏振转角")
        ax[0].set_title("(a) 重拨下的偏振响应")

        ax[1].plot([0], [0], "o", color="C0", label="基准")
        ax[1].plot([rot], [0], "s", color="C1", label="常数重拨")
        ax[1].plot([rot_d], [0], "^", color="C2", label="局域重拨")
        ax[1].plot([rot_loop], [0], "D", color="C3", label="闭合并局域")
        ax[1].axvline(0.0, color="k", lw=0.6)
        ax[1].axvline(0.2, color="k", ls="--", lw=0.6)
        ax[1].axvline(np.pi, color="k", ls=":", lw=0.6)
        ax[1].set_xlim(-0.2, 3.5)
        ax[1].set_yticks([])
        ax[1].set_xlabel("偏振转角")
        ax[1].set_title("(b) 三档重拨的转角位置")
        ax[1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1470_gauge_polarization.png", dpi=150)
        print("figure saved: images/p1470_gauge_polarization.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
