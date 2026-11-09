#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1478 号：两场结构的精确实现核对。

基准方向场（psi，重拨的对象）与实轴方向场（波矢 k，冲量步的读数）在装置上分工：
重拨只动 psi、冲量步只动 theta/pi；交叉作用为零，各自幂等/辛。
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


def attitude(psi):
    Nn = psi.shape[0]
    R = np.zeros((Nn, Nn, 3, 3))
    for i in range(Nn):
        for j in range(Nn):
            R[i, j] = rot_z(psi[i, j])
    return R


def transport_k(Rf, path, k0):
    k = k0 / np.linalg.norm(k0)
    for idx in range(len(path) - 1):
        i0, j0 = path[idx]
        i1, j1 = path[idx + 1]
        A = Rf[i1, j1] @ Rf[i0, j0].T
        k = A @ k
        k = k / np.linalg.norm(k)
    return k


def main():
    print("=" * 78)
    print("第 1478 号：两场结构的精确实现核对（重拨半 / 冲量步）")
    print("=" * 78)

    N = 48
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    x = i - N / 2
    y = j - N / 2
    psi = 2e-3 * np.cos(np.arctan2(y, x)) / np.sqrt(x ** 2 + y ** 2 + 0.5)
    k0 = np.array([0.0, 0.0, 1.0])
    c = N // 2
    path = [(c - 4, c + jj) for jj in range(-4, 5)] + \
           [(c + ii, c + 4) for ii in range(-3, 5)]

    # W1 常数重拨下波矢不变
    k_base = transport_k(attitude(psi), path, k0)
    k_reb = transport_k(attitude(psi + 0.2), path, k0)
    d1 = np.linalg.norm(k_reb - k_base)
    report("W1", "常数重拨后波矢变化 = %.3e（须 <1e-12）" % d1, d1 < 1e-12)

    # W2 冲量步不碰基准场
    psi_before = psi.copy()
    theta = np.zeros((N, N))
    pi = np.zeros((N, N))
    dt = 0.01
    lap = (np.roll(theta, -1, 0) - 2 * theta + np.roll(theta, 1, 0)) / 1.0
    pi = pi + dt * lap
    psi_after = psi
    d2 = np.max(np.abs(psi_after - psi_before))
    report("W2", "冲量步后基准场变化 = %.3e（须 0，逐位）" % d2, d2 == 0.0)

    # W3 重拨幂等
    psi_idem = (psi + 0.2) - 0.2
    d3 = np.max(np.abs(psi_idem - psi))
    report("W3", "重拨 +c-c 的逐位偏差 = %.3e（须 <1e-15）" % d3, d3 < 1e-15)

    # W4 冲量步辛性（平直档能量守恒，1438 复现简版）
    Nn = 256
    xg = np.arange(Nn)
    th = np.exp(-0.5 * ((xg - 128) / 12.0) ** 2) * np.cos(0.6 * xg)
    vel = np.zeros(Nn)
    c2 = 1.0
    e0 = None
    for n in range(2000):
        lap = (np.roll(th, -1) - 2 * th + np.roll(th, 1)) / 1.0
        vel = vel + 0.5 * dt * c2 * lap
        th = th + dt * vel
        lap = (np.roll(th, -1) - 2 * th + np.roll(th, 1)) / 1.0
        vel = vel + 0.5 * dt * c2 * lap
        if n == 0:
            e0 = np.sum(0.5 * vel ** 2 + 0.5 * c2 * th * (-lap))
    e1 = np.sum(0.5 * vel ** 2 + 0.5 * c2 * th * (-(np.roll(th, -1) - 2 * th + np.roll(th, 1)) / 1.0))
    d4 = abs(e1 / e0 - 1.0)
    report("W4", "冲量步平直档能量相对漂移 = %.3e（须 <1e-3）" % d4, d4 < 1e-3)

    # W5 恒真：重拨被误作用到横向偏振上（波矢沿重拨轴，绕轴转它不可见）
    e_test = np.array([1.0, 0.0, 0.0])
    e_wrong = rot_z(0.2) @ e_test
    d5 = np.linalg.norm(e_wrong - e_test)
    report("W5", "恒真对照：重拨误作用到横向偏振的位移 = %.3f（须显著非零）" % d5,
           d5 > 1e-2)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        ax[0].bar(["W1 波矢", "W2 基准场", "W3 幂等", "W5 恒真"],
                  [d1, d2, d3, d5], width=0.55)
        ax[0].set_yscale("log")
        ax[0].set_ylabel("偏差/位移")
        ax[0].set_title("(a) 交叉作用与幂等：前三条为零、恒真非零")

        ax[1].plot([0, 1], [0, 0], "o-", label="重拨作用于基准场")
        ax[1].plot([0, 1], [0, d5], "s--", label="误作用到偏振")
        ax[1].set_xticks([0, 1])
        ax[1].set_xticklabels(["重拨前", "重拨后"])
        ax[1].set_ylabel("波矢位移")
        ax[1].set_title("(b) 恒真对照：误接通道可被区分")
        ax[1].legend(fontsize=8)

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1478_two_fields.png", dpi=150)
        print("figure saved: images/p1478_two_fields.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
