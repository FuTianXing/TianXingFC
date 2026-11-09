#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1454 号：复刻插入非正则性的累积。

从 C=I 起，每次插入 theta'=M theta、pi'=M pi，C <- M C M^T，
看偏差 ||C-I|| 随插入次数的标度；对照独立新点（丙）。
"""
import numpy as np

FAIL = []


def report(tag, detail, ok):
    print("[%s] %-5s %s" % ("PASS" if ok else "FAIL", tag, detail))
    if not ok:
        FAIL.append(tag)


def insert_M(N, i0, independent=False):
    M = np.zeros((N + 1, N))
    for i in range(N + 1):
        if i <= i0:
            M[i, i] = 1.0
        elif i == i0 + 1:
            if not independent:
                M[i, i0] = 1.0
        else:
            M[i, i - 1] = 1.0
    return M


def accumulate(n_ins, mode="center", independent=False, seed=0):
    N = 16
    C = np.eye(N)
    rng = np.random.RandomState(seed)
    norms = [0.0]
    maxs = [0.0]
    for k in range(n_ins):
        if mode == "center":
            i0 = N // 2
        else:
            i0 = int(rng.randint(0, N))
        M = insert_M(N, i0, independent)
        C = M @ C @ M.T
        N += 1
        dev = C - np.eye(N)
        norms.append(float(np.linalg.norm(dev, "fro")))
        maxs.append(float(np.max(np.abs(dev))))
    return np.array(norms), np.array(maxs), C


def main():
    print("=" * 78)
    print("第 1454 号：复刻插入非正则性的累积")
    print("=" * 78)

    # Y1 单次复现
    n1, m1, _ = accumulate(1, "center")
    report("Y1", "单次插入 ||C-I||_F = %.4f、max = %.2f（1443 复现：两处 1）"
           % (n1[1], m1[1]), abs(n1[1] - np.sqrt(2.0)) < 1e-9 and abs(m1[1] - 1.0) < 1e-9)

    # Y2/Y3 中心插入的累积
    ns_center, ms_center, C_center = accumulate(40, "center")
    steps = np.arange(len(ns_center))
    report("Y2", "中心插入 40 次：||C-I||_F = %.3f -> %.3f，max = %.2f -> %.2f"
           % (ns_center[1], ns_center[-1], ms_center[1], ms_center[-1]),
           ns_center[-1] > ns_center[1] and ms_center[-1] >= ms_center[1])
    k = ms_center[20]
    print("    中心档第 20 次 max 偏差 = %.3f，第 40 次 = %.3f" % (k, ms_center[-1]))

    # 随机插入
    ns_rand, ms_rand, _ = accumulate(40, "random", seed=1)
    print("    随机档 40 次：||C-I||_F = %.3f -> %.3f，max = %.2f -> %.2f"
          % (ns_rand[1], ns_rand[-1], ms_rand[1], ms_rand[-1]))

    # Y4 两档插入率的累积比（同模式，10 与 20 次）
    n10, _, _ = accumulate(10, "center")
    n20, _, _ = accumulate(20, "center")
    ratio = n20[-1] / max(n10[-1], 1e-300)
    report("Y4", "中心档 20/10 次的 ||C-I||_F 比 = %.3f（线性标度应约 2）" % ratio,
           1.2 < ratio < 2.2)

    # Y5 恒真：独立新点（丙）
    n_ind, m_ind, _ = accumulate(10, "center", independent=True)
    report("Y5", "独立新点 10 次：||C-I||_F = %.3f、max = %.2f（须与复刻档形态不同）"
           % (n_ind[-1], m_ind[-1]), abs(n_ind[-1] - n10[-1]) > 1e-6)

    # ---------------- 图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4))

        ax[0].plot(steps, ns_center, "o-", ms=3, label="复刻（中心）")
        ax[0].plot(steps, ns_rand, "s-", ms=3, label="复刻（随机）")
        ax[0].plot(np.arange(len(n_ind)), n_ind, "^-", ms=3, label="独立新点")
        ax[0].set_xlabel("插入次数")
        ax[0].set_ylabel(r"$\Vert C-I\Vert_F$")
        ax[0].set_title("(a) 非正则性累积")
        ax[0].legend(fontsize=8)

        im = ax[1].imshow(C_center - np.eye(C_center.shape[0]),
                          cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax[1].set_title(r"(b) 中心档 40 次后的 $C-I$")
        ax[1].set_xlabel("j")
        ax[1].set_ylabel("i")

        for a_ in ax.ravel():
            a_.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("images/p1454_insert_accumulation.png", dpi=150)
        print("figure saved: images/p1454_insert_accumulation.png")
    except Exception as exc:
        print("plot skipped: %s" % exc)

    print("-" * 78)
    print("FAILED: %s" % (FAIL if FAIL else "none"))
    print("=" * 78)


if __name__ == "__main__":
    main()
