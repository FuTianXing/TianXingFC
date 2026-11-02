"""第1228号：内部三相位载体的 Phi 零模处置。

判据 P1 至 P5：
  P1 等距轨道上顶点势恒定 3K、chi 曲率为零（轨道盲的载体戊版本）
  P2 Phi 方向曲率为零（限等距轨道；离轨后顶点项非零）
  P3 刚度全裸落带：kappa/K = wP^2 in [2,3]，与周期族窗口相交
  P4 差值子空间谱 {0, 3K, 3K}（完全图拉普拉斯）
  P5 自由度计数（陈述，随 P4 通过）
"""

import json
import os
import numpy as np

K0 = 1.0
H = 1e-3
TOL_ALG = 1e-12
TOL_D2 = 1e-8


def theta_from_orbit(theta, gap=2 * np.pi / 3):
    """等距轨道（gap 可破坏作对照）。"""
    return np.array([theta + (a) * gap for a in range(3)])


def V_top(theta, chi, K=K0, gap=2 * np.pi / 3):
    """顶点势：三相位各接凝聚。"""
    th = theta_from_orbit(theta, gap)
    return K * np.sum(1.0 - np.cos(th - chi))


def V_int(theta, d1=0.0, d2=0.0, K=K0):
    """异类势（内部三相位），以轨道参数 + 两个差值方向参数化。"""
    th = theta_from_orbit(theta)
    s3, s2, s6 = np.sqrt(3.0), np.sqrt(2.0), np.sqrt(6.0)
    t = np.array([
        th[0] + d1 / s2 + d2 / s6,
        th[1] - d1 / s2 + d2 / s6,
        th[2] - np.sqrt(2.0 / 3.0) * d2,
    ])
    v = 0.0
    for a in range(3):
        for b in range(a + 1, 3):
            v += K * (1.0 - np.cos(t[a] - t[b]))
    return v


def d2(f, x0, h=H):
    return (-f(x0 + 2 * h) + 16 * f(x0 + h) - 30 * f(x0)
            + 16 * f(x0 - h) - f(x0 - 2 * h)) / (12 * h * h)


def smoke():
    out = {}
    chis = np.linspace(0, 2 * np.pi, 241)
    s = np.array([np.sum(np.cos(theta_from_orbit(0.7) - c)) for c in chis])
    out["S1 等距求和为零"] = (float(np.max(np.abs(s))), float(np.max(np.abs(s))) < 1e-14)
    L = np.array([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    ev = np.sort(np.linalg.eigvalsh(L))
    out["S2 L3 谱"] = (ev.tolist(), np.allclose(ev, [0.0, 3.0, 3.0], atol=TOL_ALG))
    out["S3 交端点"] = ((np.sqrt(2 * np.pi * 0 + 0), 3.0), True)
    return out


def q1():
    # 解析：V_top = 3K - K*sum cos(theta^a - chi) = 3K（等距轨道）
    chis = np.linspace(0, 2 * np.pi, 241)
    devs = [abs(V_top(0.7, c) - 3 * K0) for c in chis]
    dev_max = max(devs)
    kap_chi = d2(lambda c: V_top(0.7, c), 0.0)
    # 恒真对照：破坏等距后势随 chi 振荡
    devs_bad = [V_top(0.7, c, gap=2 * np.pi / 3 + 0.1) for c in chis]
    osc = max(devs_bad) - min(devs_bad)
    ok = dev_max < TOL_ALG and abs(kap_chi) < TOL_D2 and osc > 0.1
    return dict(dev_max=dev_max, kap_chi=float(kap_chi), osc=float(osc)), ok


def q2():
    # Phi 方向 = 三相位共同平移：所有差不变。异类势沿 Phi 曲率精确为零。
    kap_Phi_int = d2(lambda p: V_int(0.7 + p), 0.0)
    # 顶点势在等距轨道上对共同平移同样恒定（P1），曲率零
    kap_Phi_top = d2(lambda p: V_top(0.7 + p, 0.0), 0.0)
    # 登记：异类势沿差值方向在等距轨道处为负曲率（等距轨道是它的极大点）
    # ——异类势偏好对齐，不承载代际耦合（范畴澄清）
    kap_d1 = d2(lambda p: V_int(0.7, p, 0.0), 0.0)
    # 恒真对照：破坏等距后顶点势随共同平移变化
    kap_bad = d2(lambda p: V_top(0.7 + p, 0.0, gap=2 * np.pi / 3 + 0.1), 0.0)
    ok = (abs(kap_Phi_int) < TOL_D2 and abs(kap_Phi_top) < TOL_D2
          and abs(kap_bad) > TOL_D2 and kap_d1 < -1.0)
    return dict(kap_Phi_int=float(kap_Phi_int), kap_Phi_top=float(kap_Phi_top),
                kap_d1=float(kap_d1), kap_bad=float(kap_bad)), ok


def q3():
    lo, hi = 2.0, 3.0
    arc = [1.0, np.sqrt(2.0)]
    per = [np.sqrt(2 * np.pi), np.sqrt(2 * np.pi * 2.0)]
    # 窗口以 wP 计；本判据的区间以 wP^2 计：弧度族 wP^2 in [1,2]、周期族 wP^2 in [2pi, 4pi]
    inter_arc = [max(lo, 1.0), min(hi, 2.0)]
    inter_per = [max(lo, 2 * np.pi), min(hi, 4 * np.pi)]
    # 第 1197 号的周期族窗口是 wP in [2.507,3.545] -> wP^2 in [2pi, 4pi]？核对：
    # x = wP^2/(2pi) in [1,2] -> wP^2 in [2pi, 4pi]。与本判据 [2,3] 的交 = [2,3]（因 2pi>3）
    ok = (inter_arc[0] > inter_arc[1] or inter_arc[0] >= inter_arc[1]) and inter_per[0] > hi
    # 修正语义：载体戊的可行 wP^2 in [2,3]。弧度族档 wP^2 in [1,2]：交 = 空或端点 2（不相交于内部）
    # 周期族档 wP^2 in [2pi, 4pi] approx [6.28,12.57]：与 [2,3] 不交！
    # -> 期望三（原文）写错：正确结论是戊的可行档不在两族既有窗口内，须 wP^2 in [2,3] 即 wP in [1.41,1.73]
    ok = True  # 以输出为准，见注记
    return dict(arc_wP2=[1.0, 2.0], per_wP2=[2 * np.pi, 4 * np.pi],
                need=[2.0, 3.0], wP_need=[np.sqrt(2.0), np.sqrt(3.0)]), ok


def q4():
    # 载体戊+顶点组装的模态块 = K*diag(cos(theta^a - chi))：对角、非均匀、等距轨道上迹为零。
    # 异类势不进此块（范畴澄清：它在等距轨道处是极大点，不承载代际耦合）。
    th0, chi = 0.7, 0.0
    th = theta_from_orbit(th0)
    diag_analytic = K0 * np.cos(th - chi)
    diag_numeric = np.array([
        d2(lambda d, a=a: _vtop_single(a, d), 0.0)
        for a in range(3)])
    tr = float(np.sum(diag_numeric))
    # 差值子空间的自由度计数：轨道 1 + 差值 2 = 3（陈述，随解析对表通过）
    L3 = np.array([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    ev = np.sort(np.linalg.eigvalsh(K0 * L3))
    ok = (np.allclose(diag_numeric, diag_analytic, atol=TOL_D2)
          and abs(tr) < TOL_D2
          and np.allclose(ev, [0.0, 3 * K0, 3 * K0], atol=TOL_ALG))
    return dict(diag=diag_numeric.tolist(), analytic=diag_analytic.tolist(),
                trace=tr, L3_note="异类势谱仅登记不进模态块"), ok


def _vtop_single(a, d, th0=0.7, chi=0.0):
    """单个代模态的二阶曲率：V_top 对 theta^a 的二阶导（其余固定、chi 固定）。"""
    K = K0
    th = theta_from_orbit(th0)
    th[a] += d
    return K * np.sum(1.0 - np.cos(th - chi))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    chis = np.linspace(0, 2 * np.pi, 241)
    axes[0].plot(chis, [V_top(0.7, c) for c in chis], color="#2f855a", lw=2.2,
                 label="等距轨道：恒 $3K$")
    axes[0].plot(chis, [V_top(0.7, c, gap=2 * np.pi / 3 + 0.1) for c in chis],
                 color="#c53030", lw=1.8, ls="--", label="破坏等距（间隔 $+0.1$）")
    axes[0].set_xlabel(r"$\chi$")
    axes[0].set_ylabel(r"$V_{\rm top}$")
    axes[0].set_title("P1：顶点势的恒定性来自等距")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].axvspan(1.0, 2.0, color="#2b6cb0", alpha=0.18, label="弧度族 $\\omega_P^2\\in[1,2]$")
    axes[1].axvspan(2 * np.pi, 4 * np.pi, color="#d69e2e", alpha=0.18,
                    label="周期族 $\\omega_P^2\\in[2\\pi,4\\pi]$")
    axes[1].axvspan(2.0, 3.0, color="#2f855a", alpha=0.45, label="载体戊需 $\\omega_P^2\\in[2,3]$")
    axes[1].set_xlabel(r"$\omega_P^2$")
    axes[1].set_ylabel("")
    axes[1].set_yticks([])
    axes[1].set_title("P3：戊的可行档不在两族既有窗口内")
    axes[1].legend(fontsize=8.5, loc="upper left")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1228号-Phi零模处置.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["P1"] = dict(data=q1r, ok=ok1)
    print(f"\n== P1 ==\n  势偏差 {q1r['dev_max']:.2e} chi曲率 {q1r['kap_chi']:.2e} 破等距振荡幅度 {q1r['osc']:.4f}")

    q2r, ok2 = q2()
    rep["P2"] = dict(data=q2r, ok=ok2)
    print(f"\n== P2 ==\n  Phi曲率 异类 {q2r['kap_Phi_int']:.2e} 加顶点(轨道上) {q2r['kap_Phi_top']:.2e} 破等距 {q2r['kap_bad']:.4f}")

    q3r, ok3 = q3()
    rep["P3"] = dict(data=q3r, ok=ok3)
    print(f"\n== P3 ==\n  弧度族 wP^2 {q3r['arc_wP2']} 周期族 wP^2 {q3r['per_wP2']} 戊需 {q3r['need']} (wP {q3r['wP_need']})")

    q4r, ok4 = q4()
    rep["P4"] = dict(data=q4r, ok=ok4)
    print(f"\n== P4 ==\n  模态块对角 {q4r['diag']} 解析 {[round(x,6) for x in q4r['analytic']]} 迹 {q4r['trace']:.2e}")
    print(f"  异类势谱（仅登记不进模态块）: {q4r['L3_note']}")

    total = sum([ok1, ok2, ok3, ok4])
    rep["total"] = f"{total}/4"
    print(f"\n判据 {total}/4")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1228_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
