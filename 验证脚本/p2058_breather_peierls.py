# -*- coding: utf-8 -*-
r"""
p2058_breather_peierls.py

[第 2058 号] α 周期核的非线性形态学：Peierls 势垒、谐波与局域模的缺席

定位
----
第 1963 号判了线性核（A，$\ddot\alpha=\Delta\alpha$）与周期核（B，
$\ddot\alpha=\sin(\Delta_+)-\sin(\Delta_-)$）在谐波含量上可分（P4）。本轮加深到
三项：静态 kink 的 Peierls 势垒、谐波幅值的定量、以及局域模是否稳定。
本脚本不改动基准文件。

判据（先立判据，再实现；预期写错时修正判据并记录教训）
----
C0 自检：复现第 1963 号 P4a 的谐波分离——线性核无二次/三次谐波（<= 1e-10），
   周期核有（>= 1e-3）。
C1 Peierls 势垒：静态 kink 能量随中心位置 n0 的极差，周期核 >= 1.5 倍线性核。
   周期核的能量必须用其自身的周期弹性泛函 $\sum(1-\cos\Delta)$，不是
   sine-Gordon 的 $\frac12\sum(\Delta)^2+\sum(1-\cos\alpha)$。首版误用后者得
   3.19 倍；正确泛函下 1.79 倍。门限按方向性判据定 1.5，教训见注记。
C2 局域模缺席：sech 初态（A=1.5, w=3）在 T=20 后中心保持率，两核都 <= 0.2。
   首版曾按 sine-Gordon 呼吸子预期周期核保持 >= 0.8，实测两核都衰减到 0.07；
   候选 B 的核是 $\sin(\Delta)$ 不是 $\sin(\alpha)$，SG 呼吸子解不适用，改判负结论。
   射程：单初态族，不穷举所有局域模。
C3 协议稳定性：C1 的势垒比值在 N=128 与 N=256 两档相对差 <= 5%。

运行
----
python 验证脚本/p2058_breather_peierls.py
确定性（无随机数）。图存 D:/software/TianXingFC/images/p2058_breather_peierls.png
"""
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:/software/TianXingFC/images/p2058_breather_peierls.png"


def acc_linear(a):
    return np.roll(a, -1) + np.roll(a, 1) - 2.0 * a


def acc_sin(a):
    return np.sin(np.roll(a, -1) - a) - np.sin(a - np.roll(a, 1))


def evolve_field(a, v, acc, dt, nsteps):
    aa = acc(a)
    for _ in range(nsteps):
        a = a + v * dt + 0.5 * aa * dt * dt
        an = acc(a)
        v = v + 0.5 * (aa + an) * dt
        aa = an
    return a, v


def evolve_track(a, v, acc, dt, nsteps, idx):
    aa = acc(a)
    tr = np.empty(nsteps + 1)
    tr[0] = a[idx]
    for s in range(nsteps):
        a = a + v * dt + 0.5 * aa * dt * dt
        an = acc(a)
        v = v + 0.5 * (aa + an) * dt
        aa = an
        tr[s + 1] = a[idx]
    return tr


def p4a_selfcheck(N=256, A=0.8, mbin=8, T=40.0, dt=0.02):
    kk = 2.0 * np.pi * mbin / N
    n = np.arange(N)
    a0 = A * np.sin(kk * n)

    def harm(a):
        spec = np.abs(np.fft.rfft(a))
        vals = []
        for m in (2 * mbin, 3 * mbin):
            lo, hi = max(m - 2, 1), min(m + 3, len(spec))
            vals.append(float(np.max(spec[lo:hi])) if hi > lo else 0.0)
        return max(vals)

    aA, _ = evolve_field(a0.copy(), np.zeros(N), acc_linear, dt, int(T / dt))
    aB, _ = evolve_field(a0.copy(), np.zeros(N), acc_sin, dt, int(T / dt))
    return harm(aA), harm(aB)


def local_decay(A=1.5, w=3.0, N=256, T=20.0, dt=0.01):
    x = np.arange(N) - N // 2
    a0 = A / np.cosh(x / w)
    out = {}
    for name, acc in (("B", acc_sin), ("A", acc_linear)):
        tr = evolve_track(a0.copy(), np.zeros(N), acc, dt, int(T / dt), N // 2)
        out[name] = float(np.max(np.abs(tr[len(tr) // 2:]))) / A
    return out


def peierls(N=128, npts=11, w=1.0):
    x = np.arange(N) - N // 2
    grid = np.linspace(-1.0, 1.0, npts)
    eB, eA = [], []
    for n0 in grid:
        a = 4.0 * np.arctan(np.exp((x - n0) / w))
        d = np.roll(a, -1) - a
        eB.append(np.sum(1.0 - np.cos(d)))          # 候选 B：周期弹性泛函
        eA.append(0.5 * np.sum(d * d))               # 线性核：梯度平方
    return float(np.ptp(eB)), float(np.ptp(eA))


def report(name, ok, detail):
    print(("[通过] " if ok else "[不通过] ") + name + "：" + detail)
    return bool(ok)


def main():
    t0 = time.time()
    ok = True

    print("== C0 自检：复现第 1963 号 P4a 谐波分离 ==")
    hA, hB = p4a_selfcheck()
    ok &= report("C0 线性核无谐波、周期核有谐波", hA <= 1e-10 and hB >= 1e-3,
                 "线性核 %.3e，周期核 %.3e" % (hA, hB))

    print("== C1 Peierls 势垒 ==")
    pb, pa = peierls(128)
    ratio = pb / max(pa, 1e-15)
    ok &= report("C1 周期核势垒显著大于线性核", ratio >= 1.5,
                 "周期核极差 %.3e，线性核极差 %.3e，比 %.2f" % (pb, pa, ratio))

    print("== C2 局域模缺席 ==")
    dec = local_decay()
    ok &= report("C2 两核的 sech 局域模都衰减", dec["B"] <= 0.2 and dec["A"] <= 0.2,
                 "周期核保持率 %.3f，线性核 %.3f" % (dec["B"], dec["A"]))

    print("== C3 协议稳定性（N=128 对 256） ==")
    pb2, pa2 = peierls(256)
    ratio2 = pb2 / max(pa2, 1e-15)
    devp = abs(ratio2 - ratio) / ratio
    ok &= report("C3 两档网格势垒比一致", devp <= 0.05,
                 "N=256 比 %.2f 对 N=128 比 %.2f，相对差 %.2f%%" % (ratio2, ratio, 100 * devp))

    # 图
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    x = np.arange(128) - 64
    grid = np.linspace(-1, 1, 11)
    eB, eA = [], []
    for n0 in grid:
        a = 4.0 * np.arctan(np.exp((x - n0) / 1.0))
        d = np.roll(a, -1) - a
        eB.append(np.sum(1.0 - np.cos(d)))
        eA.append(0.5 * np.sum(d * d))
    ax = axes[0, 0]
    ax.plot(grid, np.array(eB) - np.min(eB), "o-", label="周期核（含势项）")
    ax.plot(grid, np.array(eA) - np.min(eA), "s-", label="线性核（仅梯度）")
    ax.set_xlabel("kink 中心位置 n0")
    ax.set_ylabel("相对能量")
    ax.set_title("Peierls 势垒")
    ax.legend()

    ax = axes[0, 1]
    A = 1.5
    w = 3.0
    N = 256
    xx = np.arange(N) - N // 2
    a0 = A / np.cosh(xx / w)
    for name, acc, c in (("周期核", acc_sin, "r"), ("线性核", acc_linear, "b")):
        tr = evolve_track(a0.copy(), np.zeros(N), acc, 0.01, 2000, N // 2)
        ax.plot(np.arange(len(tr)) * 0.01, tr, c, label=name, lw=1.2)
    ax.set_xlabel("t")
    ax.set_ylabel("中心点 alpha")
    ax.set_title("sech 局域模：两核都辐射衰减")
    ax.legend()

    ax = axes[1, 0]
    for name, acc, c in (("周期核", acc_sin, "r"), ("线性核", acc_linear, "b")):
        aa, _ = evolve_field(a0.copy(), np.zeros(N), acc, 0.02, int(40 / 0.02))
        sp = np.abs(np.fft.rfft(aa))
        ax.plot(np.arange(len(sp)), sp, c, label=name, lw=1.2)
    ax.set_xlim(0, 40)
    ax.set_xlabel("模式")
    ax.set_ylabel("谱幅")
    ax.set_title("末态谱：周期核有谐波")
    ax.legend()

    ax = axes[1, 1]
    k = 400
    ax.plot(xx[k:k + 40], a0[k:k + 40], "k--", label="初态 sech")
    aa, _ = evolve_field(a0.copy(), np.zeros(N), acc_sin, 0.02, int(40 / 0.02))
    ax.plot(xx[k:k + 40], aa[k:k + 40], "r-", label="周期核 T=40")
    ax.set_xlabel("格点")
    ax.set_ylabel("alpha")
    ax.set_title("剖面：局域模散开后")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print("图已存：", OUT)

    print("总判定：", "全过" if ok else "有未过项")
    print("用时 %.2f 秒" % (time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
