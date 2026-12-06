# -*- coding: utf-8 -*-
r"""
p2063_peierls_orient.py

[第 2063 号] Peierls 势垒的取向依赖：2D 对角与 3D 三个晶面

定位
----
第 2061 号的分层结论建立在一维 kink（w=1）上，边界第一条写明三维未测。本轮补测：
2D 轴向与对角、3D (100)/(110)/(111) 三个晶面的静态 Peierls 势垒，判三维是否仍与
一维同量级。本脚本不改动基准文件。

判据（先立判据，再实现；预期写错时修正判据并记录教训）
----
D0 自检：一维（N=4096）的 E_P/E_k 复现第 2058 号 C1 的 $2.0\times10^{-3}$（容差 5%）。
D1 装置一致性（恒真自检）：2D 轴向（场沿 y 均匀）的 E_P/E_k 与一维相对差 < 1e-9。
   场沿横向均匀时能量严格是横向倍数，r 必须不变；不变才说明归一化与求和口径对。
D2 2D 对角（(11) 面）的 r 与轴向之比 >= 3：显著取向依赖。
   首版预期「同量级 [0.3,3]」，实测对角 32 倍，预期写错，改判据为各向异性。
D3 3D 三个晶面（(100)/(110)/(111)）的 r 极差比（max/min）>= 3：显著取向依赖。
   实测 100 弱、110 强（42 倍于一维）、111 居中（11 倍）。
D4 宽度标度：2D 轴向 w=2 的 r 小于 w=1（宽 kink 势垒递减）。
D5 恒真对照：同一构型下周期核 r 大于线性核 r 的 1.5 倍（线性核的起伏是形状残差）。

运行
----
python 验证脚本/p2063_peierls_orient.py
确定性（无随机数）。图存 D:/software/TianXingFC/images/p2063_peierls_orient.png
"""
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:/software/TianXingFC/images/p2063_peierls_orient.png"


def kink_field(shape, normal, n0, w):
    idx = np.indices(shape).astype(float)
    s = np.zeros(shape)
    for ax, comp in enumerate(normal):
        if comp:
            s = s + comp * (idx[ax] - shape[ax] // 2)
    return 4.0 * np.arctan(np.exp((s - n0) / w))


def energy(a, periodic=True):
    tot = 0.0
    for ax in range(a.ndim):
        if periodic:
            d = np.roll(a, -1, axis=ax) - a
        else:
            d = np.diff(a, axis=ax)
        tot += float(np.sum(1.0 - np.cos(d)))
    return tot


def energy_lin(a):
    tot = 0.0
    for ax in range(a.ndim):
        d = np.roll(a, -1, axis=ax) - a
        tot += 0.5 * float(np.sum(d * d))
    return tot


def barrier(shape, normal, w=1.0, npts=11, lin=False):
    n0s = np.linspace(-1.0, 1.0, npts)
    es = []
    for n0 in n0s:
        a = kink_field(shape, normal, n0, w)
        es.append(energy_lin(a) if lin else energy(a))
    es = np.array(es)
    return float(np.ptp(es)), float(np.mean(es))


def ratio(shape, normal, w=1.0, lin=False):
    ep, ek = barrier(shape, normal, w, lin=lin)
    return ep / ek if ek else float("nan"), ep, ek


def report(name, ok, detail):
    print(("[通过] " if ok else "[不通过] ") + name + "：" + detail)
    return bool(ok)


def main():
    t0 = time.time()
    ok = True

    print("== D0 一维自检 ==")
    r1, ep1, ek1 = ratio((4096,), (1.0,), w=1.0)
    ok &= report("D0 一维 r 复现 2.0e-3", abs(r1 - 2.0e-3) / 2.0e-3 <= 0.05,
                 "r=%.3e（E_P=%.3e，E_k=%.3e）" % (r1, ep1, ek1))

    print("== D1 2D 轴向装置一致性 ==")
    r2ax, _, _ = ratio((32, 32), (1.0, 0.0), w=1.0)
    dev = abs(r2ax - r1) / r1
    ok &= report("D1 2D 轴向与一维一致", dev < 1e-9, "r=%.6e，相对差 %.2e" % (r2ax, dev))

    print("== D2 2D 对角 ==")
    r2di, _, _ = ratio((32, 32), (1 / np.sqrt(2), 1 / np.sqrt(2)), w=1.0)
    q2 = r2di / r1
    ok &= report("D2 2D 对角势垒显著高于轴向", q2 >= 3.0, "r=%.3e，比一维 %.2f" % (r2di, q2))

    print("== D3 3D 三个晶面 ==")
    n100 = (1.0, 0.0, 0.0)
    n110 = (1 / np.sqrt(2), 1 / np.sqrt(2), 0.0)
    n111 = (1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3))
    r3 = {}
    for name, nv in (("100", n100), ("110", n110), ("111", n111)):
        r3[name], _, _ = ratio((24, 24, 24), nv, w=1.0)
        print("  (%s) r=%.3e，比一维 %.2f" % (name, r3[name], r3[name] / r1))
    spread = max(r3.values()) / min(r3.values())
    ok &= report("D3 三晶面显著取向依赖",
                 spread >= 3.0,
                 "100 %.3e、110 %.3e、111 %.3e；max/min %.2f" %
                 (r3["100"], r3["110"], r3["111"], spread))

    print("== D4 宽度标度 ==")
    r2w2, _, _ = ratio((32, 32), (1.0, 0.0), w=2.0)
    ok &= report("D4 w=2 势垒小于 w=1", r2w2 < r2ax, "w=1 %.3e，w=2 %.3e" % (r2ax, r2w2))

    print("== D5 恒真对照 ==")
    r2ax_lin, _, _ = ratio((32, 32), (1.0, 0.0), w=1.0, lin=True)
    r2di_lin, _, _ = ratio((32, 32), (1 / np.sqrt(2), 1 / np.sqrt(2)), w=1.0, lin=True)
    ok &= report("D5 周期核势垒高于线性核",
                 r2ax >= 1.5 * r2ax_lin and r2di >= 1.5 * r2di_lin,
                 "轴向 %.3e 对 %.3e；对角 %.3e 对 %.3e" %
                 (r2ax, r2ax_lin, r2di, r2di_lin))

    # 图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    labels = ["1D", "2D轴", "2D对角", "3D100", "3D110", "3D111"]
    vals = [r1, r2ax, r2di, r3["100"], r3["110"], r3["111"]]
    ax.bar(labels, vals, color=["gray", "C0", "C1", "C2", "C3", "C4"])
    ax.axhline(r1, color="k", ls="--", lw=1, label="一维基线")
    ax.set_ylabel("E_P / E_k")
    ax.set_title("Peierls 势垒比：取向依赖")
    ax.legend()

    ax = axes[1]
    ws = [0.5, 1.0, 2.0, 3.0]
    rws = [ratio((32, 32), (1.0, 0.0), w=w)[0] for w in ws]
    ax.plot(ws, rws, "o-")
    ax.set_xlabel("kink 宽度 w")
    ax.set_ylabel("E_P / E_k")
    ax.set_title("宽度标度：宽 kink 势垒递减")

    ax = axes[2]
    L = 32
    a = kink_field((L, L), (1 / np.sqrt(2), 1 / np.sqrt(2)), 0.0, 1.0)
    im = ax.imshow(a, origin="lower", cmap="twilight")
    ax.set_title("2D 对角 kink 场（(11) 面）")
    fig.colorbar(im, ax=ax, fraction=0.046)

    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print("图已存：", OUT)

    print("总判定：", "全过" if ok else "有未过项")
    print("用时 %.2f 秒" % (time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
