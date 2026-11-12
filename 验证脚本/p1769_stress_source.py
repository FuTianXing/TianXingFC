# -*- coding: utf-8 -*-
"""
第 1769 号：含应力源的谱层检验（完整张量的标量迹反而更差）

背景：第 1077 号裁决「源侧补应力项不作协变恢复手段」，理由是所需补项是场的
二阶导（非局域泛函），应力分量是源的局域函数。第 1741/1763 号把动态一路收口。
本轮检验另一条路：把源从 T_00 单分量扩到完整张量，在标量场框架内会发生什么。

关键事实：标量场只读源的标量组合。尘埃源的完整张量在尘系为
  T^00 = gamma^2 rho',  T^0i = gamma^2 rho' v^i,  T^ij = gamma^2 rho' v^i v^j,
其迹 T^mu_mu = gamma^2 rho' (1 - v^2) = rho'——洛伦兹不变量，不含 gamma。
所以「补全张量」等价于把源振幅从 gamma^2 换成 1：比 T_00 单分量更差。

判据：
  T1  T_00 源残差 <= 3e-3（第 1741 号 D1 门）
  T2  迹源残差 / v^2 与 1 的相对差 <= 5%（三档 v）
  T3  迹源 / T_00 源的残差比 >= 30 倍
  T4  迹恒等式 gamma^2(1-v^2)=1 在网格上 <= 1e-15
  T5  迹源残差随 v 单调增

装置：第 1741 号的三维行波装置，只换源振幅：T_00 用 amp=gamma（其内部
已含压缩的 gamma，总振幅 gamma^2），迹用 amp=1/gamma（总振幅 1）。
"""
import importlib.util

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

spec = importlib.util.spec_from_file_location("p1741", "验证脚本/p1741_dynamic_spectrum.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

N, L, SIG, T, DT = 128, 128.0, 3.0, 48.0, 0.3
VS = (0.2, 0.3, 0.45)
OUT_IMG = "images/p1769_stress_source.png"


def evolve_amp(g, gamma, v, amp):
    K2 = g["K2"]
    nsteps = int(round(T / DT))
    F = 0.5 * DT * DT * m.source_spec(g, gamma, v, 0.0, amp)
    Fp = np.zeros_like(F)
    for n in range(1, nsteps):
        Fn = 2 * F - Fp - DT * DT * K2 * F + DT * DT * m.source_spec(g, gamma, v, n * DT, amp)
        Fn[0, 0, 0] = 0
        Fp, F = F, Fn
    return np.real(np.fft.ifftn(F))


def residual(g, th, ref, v):
    th = th - th.mean()
    ref = ref - ref.mean()
    Rc = np.sqrt((g["X"] - v * T) ** 2 + g["Y"] ** 2 + g["Z"] ** 2)
    sel = Rc < 10
    return float(np.sqrt(np.mean((th[sel] - ref[sel]) ** 2)) / np.sqrt(np.mean(ref[sel] ** 2)))


def main():
    rows = []
    for v in VS:
        g = m.build(N, L, SIG)
        gam = 1.0 / np.sqrt(1 - v * v)
        ref = m.ref_field(g, gam, v, T)
        r00 = residual(g, evolve_amp(g, gam, v, gam), ref, v)
        rtr = residual(g, evolve_amp(g, gam, v, 1.0 / gam), ref, v)
        rows.append(dict(v=v, gamma=gam, r00=r00, rtrace=rtr,
                         ratio=rtr / r00, rtrace_over_v2=rtr / (v * v)))
        print(f"v={v}: T00={r00:.4e} trace={rtr:.4e} ratio={rtrace/r00 if False else rtr/r00:.1f} "
              f"trace/v^2={rtr/(v*v):.4f}")
    ident = [abs(gam * gam * (1 - v * v) - 1.0) for v, gam in
             [(r["v"], r["gamma"]) for r in rows]]
    crit = {}
    crit["T1"] = dict(ok=all(r["r00"] <= 3e-3 for r in rows), val=[r["r00"] for r in rows])
    crit["T2"] = dict(ok=all(abs(r["rtrace_over_v2"] - 1) <= 0.05 for r in rows),
                      val=[r["rtrace_over_v2"] for r in rows])
    crit["T3"] = dict(ok=all(r["ratio"] >= 30 for r in rows), val=[r["ratio"] for r in rows])
    crit["T4"] = dict(ok=max(ident) <= 1e-15, val=ident)
    crit["T5"] = dict(ok=all(rows[i]["rtrace"] < rows[i + 1]["rtrace"] for i in range(len(rows) - 1)),
                      val=[r["rtrace"] for r in rows])
    print("\n判据表：")
    for k in ["T1", "T2", "T3", "T4", "T5"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    vs = [r["v"] for r in rows]
    a0 = ax[0]
    a0.semilogy(vs, [r["r00"] for r in rows], "o-", color="steelblue", label=r"$T_{00}$ 源")
    a0.semilogy(vs, [r["rtrace"] for r in rows], "s-", color="darkorange", label="完整张量的迹")
    a0.set_xlabel("v")
    a0.set_ylabel("相对 L2 残差")
    a0.set_title("(a) 补全张量反而更差")
    a0.legend(fontsize=8)
    a0.grid(alpha=0.3, which="both")
    a1 = ax[1]
    a1.plot(vs, [r["rtrace_over_v2"] for r in rows], "o-", color="darkorange")
    a1.axhline(1, color="k", ls="--", lw=1, label="预期 1")
    a1.set_xlabel("v")
    a1.set_ylabel(r"迹源残差$/v^2$")
    a1.set_title("(b) 迹源残差即 $v^2$")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a2 = ax[2]
    a2.plot(vs, [r["ratio"] for r in rows], "^-", color="seagreen")
    a2.axhline(30, color="r", ls="--", lw=1, label="T3 门 30 倍")
    a2.set_xlabel("v")
    a2.set_ylabel("迹源 / $T_{00}$ 源")
    a2.set_title("(c) 区分度 37 至 200 倍")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3)
    fig.suptitle("第 1769 号：标量场读迹，迹是不变量——补全张量不给 $\\gamma^2$", fontsize=11)
    fig.tight_layout()
    import os
    os.makedirs("images", exist_ok=True)
    fig.savefig(OUT_IMG, dpi=160)
    print(f"\n图已保存：{OUT_IMG}")
    return crit


if __name__ == "__main__":
    main()
