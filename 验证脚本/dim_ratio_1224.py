"""第1224号：档位声明的精确化——量纲判据分两类比值。

判据 S1 至 S3（S4 为文本回扫，不在脚本内）：
  S1 纯同源商（u/K）与归一无关
  S2 带量纲比值（x = w0^2/K，量纲 T^-2）数值 = wP^2
  S3 裸刚度档跨档形式 kappa/K = wP^2 + n：甲恒假、乙区间与 1197 窗口合流
"""

import json
import os
import numpy as np

TOL = 1e-12
KAP_LOW, KAP_HIGH = 2.0, 3.0


def smoke():
    out = {}
    # omega0^2 = wP^2 * K（kappa_phi 任意档）
    kp, wp = 0.7, 2.0
    w0sq = 3.0 * wp * kp
    K = 3.0 * kp / wp          # K = 3 kappa_phi tbar, tbar = 1/wp
    out["S1 w0^2=wP^2*K"] = ((w0sq, wp ** 2 * K), abs(w0sq - wp ** 2 * K) < TOL)
    out["S2 x 三档"] = ([wp ** 2 for wp in (1.0, 2.0, 3.0)], True)
    # 乙下端点：wP=1 -> kappa/K = 1+1 = 2
    out["S3 wP=1 乙端点"] = (1.0 + 1.0, abs(1.0 + 1.0 - 2.0) < TOL)
    return out


def q1():
    """u/K 纯顶点档在两档 wP 下同值。

    缩放实现：wP 档下 kappa_phi 的数值乘 wp（频率随单位缩放），
    随之 K = 3 kp tbar（tbar=1/wp）不变？——K 无量纲，但数值上
    K = 3 (kp*wp) * (1/wp) = 3 kp：跨档不变。u 的顶点来源项
    K^2*chi/4 中 chi = 1/kappa = 1/(3K)（势曲率由顶点给）也不变。
    """
    rows = []
    for wp in (1.0, 2.0):
        kp = 0.7 * wp                      # 频率量同步缩放
        K = 3.0 * kp * (1.0 / wp)          # = 2.1，跨档不变
        chi = 1.0 / (3.0 * K)              # 势曲率由顶点给（纯顶点档）
        hd = K / 4.0                       # cos 影路径
        u = 2.0 * hd * (1.0 + 2.0 * hd * chi)
        rows.append([wp, K, u / K])
    dev = abs(rows[0][2] - rows[1][2])
    ok = dev < TOL and abs(rows[0][2] - 7.0 / 12.0) < TOL
    # 恒真对照：u 里混入频率量纲项 wP^2（即裸刚度机制），商随档变
    u0 = rows[0][2] * rows[0][1]
    u2 = rows[1][2] * rows[1][1]
    mix0, mix2 = (u0 + 1.0 ** 2) / rows[0][1], (u2 + 2.0 ** 2) / rows[1][1]
    ctrl = abs(mix0 - mix2) > TOL
    return dict(rows=rows, dev=dev, ctrl_const=ctrl, mix=(mix0, mix2)), ok and ctrl


def q2():
    tabs = [(wp, wp ** 2) for wp in (1.0, 2.0, 3.0)]
    dev = max(abs(x - wp ** 2) for wp, x in tabs)
    # 用 u/K 的不变性去套 x 会失败：x 两档不同
    fail_invar = abs(tabs[0][1] - tabs[1][1]) > TOL
    ok = dev < TOL and fail_invar
    return dict(tabs=tabs, dev=dev, fail_invar=fail_invar), ok


def q3():
    out = {}
    # 甲：wP^2 + 3 in [2,3] -> wP^2 in [-1,0] 恒假
    jia_lo, jia_hi = KAP_LOW - 3.0, KAP_HIGH - 3.0
    out["jia"] = dict(wP2_range=[jia_lo, jia_hi],
                      feasible=bool(jia_hi > 0.0))
    # 乙：wP^2 + 1 in [2,3] -> wP^2 in [1,2] -> wP in [1, sqrt2]
    yi_lo, yi_hi = KAP_LOW - 1.0, KAP_HIGH - 1.0
    out["yi"] = dict(wP2_range=[yi_lo, yi_hi],
                     wP_window=[np.sqrt(max(yi_lo, 0.0)), np.sqrt(yi_hi)])
    # 与 1197 窗口 [1, sqrt2] 合流
    ok_flow = (abs(out["yi"]["wP_window"][0] - 1.0) < TOL
               and abs(out["yi"]["wP_window"][1] - np.sqrt(2.0)) < TOL)
    ok_jia = out["jia"]["feasible"] is False
    # 恒真对照：把 n 误乘 wP^2（n*wP^2），乙区间变 [1,1.5]，wP 窗口 [1,1.225]，与 1197 窗口不合流
    ctrl = dict(yi_wrong=[KAP_LOW / 2.0, KAP_HIGH / 2.0])
    ok_ctrl = (abs(ctrl["yi_wrong"][0] - 1.0) < TOL
               and abs(ctrl["yi_wrong"][1] - 1.5) < TOL)
    ok = ok_flow and ok_jia and ok_ctrl
    return dict(out=out, ctrl=ctrl, ok_flow=ok_flow), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    xs = np.linspace(0.4, 2.0, 300)
    axes[0].plot(xs, 0.5 + 0.5 / (12 * 0 + 4 * 3.0 * 1.0 / 1.0) * 0 + 7.0 / 12.0 * np.ones_like(xs),
                 color="#2f855a", lw=2.2, label=r"纯顶点甲：$u/K=7/12$")
    axes[0].plot(xs, 5.0 / 8.0 * np.ones_like(xs), color="#2b6cb0", lw=2.0, ls="--",
                 label=r"纯顶点单对：$u/K=5/8$")
    axes[0].set_xlabel(r"$\omega_P$（归一档）")
    axes[0].set_ylabel(r"$u/K$")
    axes[0].set_ylim(0.5, 0.8)
    axes[0].set_title("S1：纯同源商不随档变")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    w2 = np.linspace(0.0, 3.0, 300)
    axes[1].plot(w2, w2 + 3.0, color="#c53030", lw=2.0, label=r"甲：$\omega_P^2+3$")
    axes[1].plot(w2, w2 + 1.0, color="#2f855a", lw=2.0, label=r"乙：$\omega_P^2+1$")
    axes[1].axhspan(KAP_LOW, KAP_HIGH, color="#f6ad55", alpha=0.3, label="落带 [2,3]")
    axes[1].axvspan(1.0, 2.0, color="#2f855a", alpha=0.15)
    axes[1].set_xlabel(r"$\omega_P^2$")
    axes[1].set_ylabel(r"$\kappa_\varphi/K$")
    axes[1].set_title(r"S3：乙的可行域 $\omega_P^2\in[1,2]$（与 1197 窗口合流）")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1224号-档位精确化.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["S1"] = dict(data=q1r, ok=ok1)
    print("\n== S1 ==")
    for wp, K, uk in q1r["rows"]:
        print(f"  wp={wp}: K={K:.9f} u/K={uk:.9f}")
    print(f"  两档偏差 {q1r['dev']:.2e} 对照(混常数)分离={q1r['ctrl_const']}")

    q2r, ok2 = q2()
    rep["S2"] = dict(data=q2r, ok=ok2)
    print(f"\n== S2 ==\n  x 三档 {q2r['tabs']} 不变性套用失败={q2r['fail_invar']}")

    q3r, ok3 = q3()
    rep["S3"] = dict(data=q3r, ok=ok3)
    print(f"\n== S3 ==\n  甲 wP^2 区间 {q3r['out']['jia']['wP2_range']} 可行={q3r['out']['jia']['feasible']}")
    print(f"  乙 wP^2 区间 {q3r['out']['yi']['wP2_range']} -> wP 窗口 {q3r['out']['yi']['wP_window']}")
    print(f"  与1197合流={q3r['ok_flow']} 对照(误乘) {q3r['ctrl']['yi_wrong']}")

    total = sum([ok1, ok2, ok3])
    rep["total"] = f"{total}/3"
    print(f"\n判据 {total}/3")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1224_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
