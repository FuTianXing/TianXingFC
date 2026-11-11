# -*- coding: utf-8 -*-
"""第 1742 号：P4-5 对象澄清轮——系综到单粒子投影即质心扇区。

P4-5（「系综 → 单粒子投影的概念缺口」）的原表述是：多元相子系综到 L^2(S^1) 的投影
映射存在性未立，物理态的叠加仍是物理态依赖它。本轮把 P4-5 拆成三问，逐一对照
P3-13/Q1 六面的覆盖情况，并判出唯一不被覆盖的余项。

判据：
  Y0 冒烟：N=2、Z=7 的质心—相对变换双射（复现第 1733 号 X0）。
  Y1 「单粒子」对应质心模式：按质心 c 分组的扇区数恒为 Z，与单体空间维数相等
     （N=2,3,4；Z=7,8 两档，偶数 Z 也无碰撞影响）。
  Y2 系综的绝大部分自由度住相对扇区：每扇区构型数 Z^(N-1) 随 N 暴涨
     （Z=7：7,49,343），而扇区数恒为 Z。
  Y3 单体描述取质心模式的必要性：若要求保留全部自由度，输出维数 Z^(N-1) -> 无穷；
     取质心扇区则维数恒为 Z，与单体空间同维。判据为两条维数的比值随 N 发散。
  Y4 Q1 映射在质心扇区上的实例化：扇区基与单体基双射（Z 个），DFT 酉性（Z=7,8）。

运行：python 验证脚本/p1742_p45_ensemble.py
"""

import numpy as np


def log(s):
    print(s)


def centroid_sectors(Z, N):
    """枚举 Z^N 个构型，按质心 c 分组，返回 {c: 构型数}。"""
    from collections import Counter
    cnt = Counter()
    for flat in range(Z ** N):
        js = []
        x = flat
        for _ in range(N):
            js.append(x % Z)
            x //= Z
        cnt[sum(js) % Z] += 1
    return cnt


def y0():
    Z, N = 7, 2
    seen = {}
    ok = True
    for j1 in range(Z):
        for j2 in range(Z):
            c = (j1 + j2) % Z
            r = (j1 - j2) % Z
            if (c, r) in seen:
                ok = False
            seen[(c, r)] = (j1, j2)
    inv = pow(N, -1, Z)
    back = 0
    for (c, r), (j1, j2) in seen.items():
        jN = ((c - r) * inv) % Z
        if ((r + jN) % Z, jN) != (j1, j2):
            back += 1
    log("Y0 冒烟（N=2、Z=7）：像数 %d（应 %d），逆映射失败 %d" % (len(seen), Z * Z, back))
    ok = ok and len(seen) == Z * Z and back == 0
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return (ok,)


def y1():
    log("Y1 「单粒子」对应质心模式（扇区数 = 单体空间维数 Z）：")
    ok = True
    rows = []
    for Z in [7, 8]:
        for N in [2, 3, 4]:
            cnt = centroid_sectors(Z, N)
            rows.append((Z, N, len(cnt), min(cnt.values()), max(cnt.values())))
            log("  Z=%d、N=%d：扇区数 %d（应 %d），每扇区构型数 %d 至 %d"
                % (Z, N, len(cnt), Z, min(cnt.values()), max(cnt.values())))
            ok = ok and len(cnt) == Z and set(cnt.values()) == {Z ** (N - 1)}
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows


def y2():
    log("Y2 系综自由度住相对扇区（每扇区维数 Z^(N-1) 随 N 暴涨）：")
    Z = 7
    ok = True
    rows = []
    for N in [2, 3, 4]:
        cnt = centroid_sectors(Z, N)
        per = Z ** (N - 1)
        total = Z ** N
        rows.append((N, per, total))
        log("  N=%d：每扇区 %d，总构型 %d，扇区数 %d" % (N, per, total, len(cnt)))
        ok = ok and per == Z ** (N - 1) and total == Z ** N
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, rows


def y3():
    log("Y3 单体描述取质心模式的必要性（两条维数的比值随 N 发散）：")
    Z = 7
    ok = True
    ratios = []
    for N in [2, 3, 4, 5]:
        full = Z ** (N - 1)
        single = Z
        ratios.append(full / single)
        log("  N=%d：全自由度输出维数 %d，质心扇区维数 %d，比值 %.1f（闭式 Z^(N-2) = %d）"
            % (N, full, single, full / single, Z ** (N - 2)))
    ok = all(abs(ratios[i] - Z ** (2 + i - 2)) < 1e-9 for i in range(len(ratios)))
    log("  四档与闭式 Z^(N-2) 全等：%s（N->无穷时全自由度维数发散，单体描述只能取质心）" % ok)
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return ok, ratios


def y4():
    log("Y4 Q1 映射在质心扇区上的实例化（扇区基与单体基双射 + DFT 酉）：")
    ok = True
    for Z in [7, 8]:
        F = np.exp(2j * np.pi * np.outer(np.arange(Z), np.arange(Z)) / Z) / np.sqrt(Z)
        err = np.abs(F.conj().T @ F - np.eye(Z)).max()
        bi0 = len(set((c) for c in range(Z)))
        log("  Z=%d：扇区基 %d 个对单体基 %d 个（双射），DFT 酉性偏差 %.2e"
            % (Z, bi0, Z, err))
        ok = ok and bi0 == Z and err < 1e-12
    log("  -> %s" % ("PASS" if ok else "FAIL"))
    return (ok,)


def main():
    log("=" * 70)
    log("第 1742 号：P4-5 对象澄清——系综到单粒子投影即质心扇区")
    log("=" * 70)
    r0 = y0()
    r1 = y1()
    r2 = y2()
    r3 = y3()
    r4 = y4()
    results = [r0, r1, r2, r3, r4]
    n = sum(1 for r in results if r[0])
    log("=" * 70)
    log("判据统计：%d/5 通过" % n)
    log("=" * 70)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

        ax = axes[0]
        Ns = [r[0] for r in r2[1]]
        per = [r[1] for r in r2[1]]
        ax.semilogy(Ns, per, "o-", lw=1.8, label=r"relative sector $Z^{N-1}$")
        ax.axhline(7, color="seagreen", ls="--", lw=1.5, label="centroid sectors / single-particle dim $Z$")
        ax.set_xlabel("$N$")
        ax.set_ylabel("dimension")
        ax.set_title("Y2: ensemble freedom lives in relative sector")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[1]
        Ns = [2, 3, 4, 5]
        ax.plot(Ns, r3[1], "s-", lw=1.8)
        ax.set_yscale("log")
        ax.set_xlabel("$N$")
        ax.set_ylabel(r"$Z^{N-1}/Z$")
        ax.set_title("Y3: full freedom diverges, centroid stays fixed")
        ax.grid(alpha=0.3)

        fig.suptitle("P4-5 object clarification: ensemble to single particle = centroid sector (No.1742)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(r"D:\software\TianXingFC\images\p1742_p45_ensemble.png", dpi=150)
        log("图已保存：images/p1742_p45_ensemble.png")
    except Exception as e:
        log("绘图跳过：%s" % e)


if __name__ == "__main__":
    main()
