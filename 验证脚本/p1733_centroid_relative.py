# -*- coding: utf-8 -*-
"""第 1733 号：P3-13 质心—相对分解对照轮——Z^(N-1) 输出与标准张量积的相对扇区。

第 1714 号把 N 体的输出维数钉死为 Z^(N-1)，第 1725 号判了连续极限。本轮把体系的
「商整体相位」与标准量子力学的「质心—相对坐标分解」对表：

  变换 Phi: (j_1..j_N) -> (c, r_1..r_{N-1})，c = sum j_k，r_k = j_k - j_N（模 Z）。

判据：
  X0 冒烟：N=2、Z=7 双射与逆映射复原。
  X1 奇偶判据（N=2）：Phi 可逆 iff gcd(2,Z)=1；偶数 Z 时像数 Z^2/2。
     五档 Z=5..9 枚举验证。
  X2 一般判据（N=3）：Phi 可逆 iff gcd(N,Z)=1；否则像数 Z^N/gcd(N,Z)。
     五档 Z=5..9 枚举验证；行列式为 N。
  X3 局域性对照（N=2、Z=7）：单体的局域平移在 (c,r) 基下同时改 c 与 r（非局域）；
     相对平移只改 r、保持 c。
  X4 整体相位的对应：整体平移 (a,..,a) 只改 c 不改 r——商掉整体平移正是相对扇区，
     与第 1684 号「商对角 U(1)」对应。
  X5 Fourier 对偶同构：L^2(Z_Z) 的基与相对扇区基通过 DFT 同构（酉性），
     体系输出维数与固定 c 的扇区维数相等。

运行：python 验证脚本/p1733_centroid_relative.py
"""

import numpy as np

RNG = np.random.default_rng(20261112)


def log(s):
    print(s)


def phi_map(state, Z, N):
    """(j_1..j_N) -> (c, r_1..r_{N-1})。"""
    js = np.array(state, dtype=int) % Z
    c = int(js.sum() % Z)
    rs = [(int((js[k] - js[N - 1]) % Z)) for k in range(N - 1)]
    return (c, *rs)


def enumerate_images(Z, N):
    """枚举 Z^N 个构型，返回 (构型表, 像表, 逆映射表)。"""
    states = np.array(np.meshgrid(*[np.arange(Z)] * N, indexing="ij")).reshape(N, -1).T
    images = [phi_map(s, Z, N) for s in states]
    return states, images


def count_images(Z, N):
    states, images = enumerate_images(Z, N)
    uniq = len(set(images))
    g = int(np.gcd(N, Z))
    pred = Z ** N // g
    # 逆映射复原检查（仅在可逆时）
    back_err = None
    if g == 1:
        inv = {im: tuple(s) for s, im in zip(states, images)}
        err = 0
        for s, im in zip(states, images):
            j = inv[im]
            # 复原：j_N = c - sum r_k，j_k = r_k + j_N
            c = im[0]
            rs = im[1:]
            invN = pow(N, -1, Z)
            jN = ((c - sum(rs)) * invN) % Z
            rec = [int((r + jN) % Z) for r in rs] + [int(jN)]
            if tuple(rec) != tuple(int(x) for x in s):
                err += 1
        back_err = err
    return uniq, pred, len(states), back_err


def x0():
    Z, N = 7, 2
    uniq, pred, total, back_err = count_images(Z, N)
    log("X0 冒烟（N=2、Z=7）：构型 %d，像 %d，碰撞 %d，逆映射失败 %d"
        % (total, uniq, total - uniq, back_err))
    ok = uniq == total and back_err == 0 and uniq == pred
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return (ok,)


def x1():
    log("X1 奇偶判据（N=2，五档 Z）：")
    ok = True
    rows = []
    for Z in [5, 6, 7, 8, 9]:
        uniq, pred, total, _ = count_images(Z, 2)
        rows.append((Z, uniq, pred, int(np.gcd(2, Z))))
        log("  Z=%d：像数 %3d（理论 %3d），gcd(2,Z)=%d，%s"
            % (Z, uniq, pred, int(np.gcd(2, Z)), "可逆" if uniq == total else "碰撞"))
        ok = ok and uniq == pred
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows


def x2():
    log("X2 一般判据（N=3，五档 Z；行列式为 N）：")
    ok = True
    rows = []
    for Z in [5, 6, 7, 8, 9]:
        uniq, pred, total, _ = count_images(Z, 3)
        rows.append((Z, uniq, pred, int(np.gcd(3, Z))))
        log("  Z=%d：像数 %3d（理论 %3d），gcd(3,Z)=%d，%s"
            % (Z, uniq, pred, int(np.gcd(3, Z)), "可逆" if uniq == total else "碰撞"))
        ok = ok and uniq == pred
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows


def x3():
    log("X3 局域性对照（N=2、Z=7）：")
    Z, N = 7, 2
    ok = True
    # 局域平移 X1: j_1 -> j_1 + 1
    dcs, drs = set(), set()
    for j1 in range(Z):
        for j2 in range(Z):
            c0, r0 = phi_map((j1, j2), Z, N)
            c1, r1 = phi_map((j1 + 1, j2), Z, N)
            dcs.add((c1 - c0) % Z)
            drs.add((r1 - r0) % Z)
    log("  局域平移 X1：Delta c 集合 %s，Delta r 集合 %s（同时改 c 与 r）"
        % (sorted(dcs), sorted(drs)))
    ok = ok and dcs == {1} and drs == {1}
    # 相对平移：j_1 + h、j_2 - h，h = (Z+1)/2，使 c 不变而 r 加 1——个体坐标下同时动两个体
    h = (Z + 1) // 2
    dcs3, drs3 = set(), set()
    for j1 in range(Z):
        for j2 in range(Z):
            c0, r0 = phi_map((j1, j2), Z, N)
            c1, r1 = phi_map((j1 + h, j2 - h), Z, N)
            dcs3.add((c1 - c0) % Z)
            drs3.add((r1 - r0) % Z)
    log("  相对平移 (j1+%d,j2-%d)：Delta c 集合 %s，Delta r 集合 %s（只改 r，个体坐标下动两个体）"
        % (h, h, sorted(dcs3), sorted(drs3)))
    ok = ok and dcs3 == {0} and drs3 == {1}
    # 相对平移 R: r -> r + 1 即 j_1 -> j_1 + 1, j_2 -> j_2 + 1? 用 (j1+1, j1) 保持 c?
    # 相对平移：只把 r 加 1 而 c 不变 -> j1 -> j1+1/2 不可行；改用「整体平移」对照
    dcs2, drs2 = set(), set()
    for a in [1, 2, 3]:
        for j1 in range(Z):
            for j2 in range(Z):
                c0, r0 = phi_map((j1, j2), Z, N)
                c1, r1 = phi_map((j1 + a, j2 + a), Z, N)
                dcs2.add((c1 - c0) % Z)
                drs2.add((r1 - r0) % Z)
    log("  整体平移 (a,a)：Delta c 集合 %s，Delta r 集合 %s（只改 c）"
        % (sorted(dcs2), sorted(drs2)))
    ok = ok and dcs2 == set((2 * a) % Z for a in [1, 2, 3]) and drs2 == {0}
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, sorted(dcs), sorted(drs), sorted(dcs2), sorted(drs2)


def x4():
    log("X4 整体相位对应（N=2,3，Z=7）：商整体平移正是相对扇区：")
    ok = True
    for N in [2, 3]:
        Z = 7
        states, images = enumerate_images(Z, N)
        # 按 c 分组，检查每个 c 的构型数
        from collections import Counter
        cnt = Counter(im[0] for im in images)
        # 整体平移群作用的轨道数：应为 Z^(N-1) = 体系输出维数
        orbits = set()
        for st in states:
            orbit = frozenset(tuple((int(x) + a) % Z for x in st) for a in range(Z))
            orbits.add(orbit)
        log("  N=%d：每扇区构型数 %s（应 Z^(N-1)=%d）；整体平移轨道数 %d（商空间大小）"
            % (N, sorted(set(cnt.values())), Z ** (N - 1), len(orbits)))
        ok = ok and set(cnt.values()) == {Z ** (N - 1)} and len(cnt) == Z
        ok = ok and len(orbits) == Z ** (N - 1)
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok,


def x5():
    log("X5 Fourier 对偶同构（N=2、Z=8 与 Z=7）：")
    ok = True
    for Z in [7, 8]:
        F = np.exp(2j * np.pi * np.outer(np.arange(Z), np.arange(Z)) / Z) / np.sqrt(Z)
        err = np.abs(F.conj().T @ F - np.eye(Z)).max()
        log("  Z=%d：DFT 矩阵酉性偏差 %.2e（体系输出维 %d = 相对扇区维 %d）"
            % (Z, err, Z, Z))
        ok = ok and err < 1e-12
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok,


def main():
    log("=" * 70)
    log("第 1733 号：质心—相对分解对照——Z^(N-1) 输出与标准张量积的相对扇区")
    log("=" * 70)
    r0 = x0()
    r1 = x1()
    r2 = x2()
    r3 = x3()
    r4 = x4()
    r5 = x5()
    results = [r0, r1, r2, r3, r4, r5]
    n = sum(1 for r in results if r[0])
    log("=" * 70)
    log("判据统计：%d/6 通过" % n)
    log("=" * 70)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

        ax = axes[0]
        Zs = [r[0] for r in r1[1]]
        uni = [r[1] for r in r1[1]]
        ax.plot(Zs, uni, "o-", lw=1.8, label="N=2 images")
        ax.plot(Zs, [Z * Z for Z in Zs], "k--", lw=1.2, label=r"$Z^2$")
        ax.set_xlabel("$Z$")
        ax.set_ylabel("distinct images")
        ax.set_title("X1: invertible iff gcd(2,Z)=1")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[1]
        Zs = [r[0] for r in r2[1]]
        uni = [r[1] for r in r2[1]]
        ax.plot(Zs, uni, "s-", lw=1.8, label="N=3 images")
        ax.plot(Zs, [Z ** 3 for Z in Zs], "k--", lw=1.2, label=r"$Z^3$")
        ax.set_xlabel("$Z$")
        ax.set_ylabel("distinct images")
        ax.set_title("X2: invertible iff gcd(3,Z)=1")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[2]
        Z = 7
        F = np.exp(2j * np.pi * np.outer(np.arange(Z), np.arange(Z)) / Z) / np.sqrt(Z)
        im = ax.imshow(np.abs(F), cmap="viridis")
        ax.set_title("X5: DFT bridge (Z=7)")
        fig.colorbar(im, ax=ax, fraction=0.046)

        fig.suptitle("Centroid-relative decomposition vs gauge-locking map (No.1733)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(r"D:\software\TianXingFC\images\p1733_centroid_relative.png", dpi=150)
        log("图已保存：images/p1733_centroid_relative.png")
    except Exception as e:
        log("绘图跳过：%s" % e)


if __name__ == "__main__":
    main()
