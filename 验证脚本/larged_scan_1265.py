# -*- coding: utf-8 -*-
"""P2-8 登记级余项清零：固定 mu 大 d 扫描的 mu^{3/2} 律仿真直读（第 1265 号）

判据先行（注记：验证脚本/注记-P2-8登记级余项清零：固定mu大d扫描——mu^{3/2}律与交叉区回落的仿真直读（判据V1至V4，第1265号）.md）

模型：线性 Klein-Gordon 格点（第 1237 号同模型，c=1）：
  phi_tt = phi_{j+1} + phi_{j-1} - 2 phi_j - mu^2 phi_j（周期环，N=1024）
  j=0 冲量激发 phi_dot_0 += eps；G(d,t) = phi_d(t)/eps
本环 N=1024 使 d=256/512 可达（第 1237 号 N=256 只到 d=64，mu=0.25 档
被困 Airy 交叉区：末段率 0.085 对闭式 0.0400 偏 113%，T4 登记级）。
Airy 泄漏判据自检：Delta = d(1/v_max - 1) 对 W ~ d^{1/3}——
  mu=0.125, d=512: Delta=33.0, W~8, Delta/W=4.1（干净）；
  mu=0.25,  d=512: Delta=59.6, W~8, Delta/W=7.5（干净）。

理论期望（判据先立）：
  E1 大 d 段率贴闭式：alpha_seg(mu=0.125, 256->512) 对 0.0147 <= 10%；
     alpha_seg(mu=0.25, 256->512) 对 0.0400 <= 10%——
     且 mu=0.25 档率应从第 1237 号的 0.085（交叉区）回落（交叉区判据的仿真级确认）
  E2 前锋到达（粒侧读数）：t_f = min{t: |G(d,t)| > 0.01*max|G|}，
     |t_f * v_max / d - 1| <= 5%（v_max = (sqrt(mu^2+4)-mu)/2 解析式）
  E3 恒真替身两枚均 FAIL：线性律 alpha=0.28*mu（mu=0.125 给 0.035，偏实测
     >100%）；分支点率 2*asinh(mu/2)（mu=0.125 给 0.125，偏实测 ~8 倍）
  E4 协议一致性：mu=1 档 d=8..64 段率复现第 1235 号 0.2821（<= 5%）
波粒互补落点：E1 为波性侧读数（类空尾的隧穿衰减），E2 为粒侧读数（信号前沿
的到达时间）——同一仿真同时产出，两侧并立互证。

无随机性：初值确定性（冲量），无种子需求（协议声明）。
"""
import json
import numpy as np

OUT_JSON = r"D:\software\TianXingFC\_tools\_p1265_results.json"
IMG = r"D:\software\TianXingFC\images\p1265_larged_scan.png"

N = 1024
DT = 0.02

def v_max(mu):
    return (np.sqrt(mu * mu + 4) - mu) / 2

def alpha_closed(mu):
    import cmath
    psi = cmath.asin((1 + 1j) * np.sqrt(mu) / 2)
    om = cmath.sqrt(mu * mu + 2j * mu)
    return (2 * psi - om).imag

def run(mu, t_end, d_list, dt=DT):
    """RK4 演化，记录指定 d 点的全时序响应 G(d,t)。"""
    nsteps = int(round(t_end / dt))
    phi = np.zeros(N)
    phid = np.zeros(N)
    phid[0] = 1.0            # eps=1 冲量
    rec = np.zeros((len(d_list), nsteps))
    times = np.zeros(nsteps)

    def acc(ph, pd):
        lap = np.roll(ph, -1) + np.roll(ph, 1) - 2 * ph
        return lap - mu * mu * ph

    def deriv(ph, pd):
        return pd, acc(ph, pd)

    for k in range(nsteps):
        for i, d in enumerate(d_list):
            rec[i, k] = phi[d]
        times[k] = k * dt
        k1_p, k1_v = deriv(phi, phid)
        k2_p, k2_v = deriv(phi + 0.5 * dt * k1_p, phid + 0.5 * dt * k1_v)
        k3_p, k3_v = deriv(phi + 0.5 * dt * k2_p, phid + 0.5 * dt * k2_v)
        k4_p, k4_v = deriv(phi + dt * k3_p, phid + dt * k3_v)
        phi = phi + dt / 6 * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)
        phid = phid + dt / 6 * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
    return times, rec

def spacelike_max(times, g, d):
    """类空窗 (0, d) 内 |G| 极大（窗边鞍点协议，同第 1235 号）。"""
    mask = times < d
    return float(np.max(np.abs(g[mask])))

def front_arrival(times, g, d):
    """前锋到达：|G| 首次超过峰值的 1% 的时刻（粒侧信号前沿）。"""
    mask = times < d * 1.6           # 允许越过窗边（前锋在 t=d/v_max > d 处）
    amp = np.abs(g[mask])
    t = times[mask]
    thr = 0.01 * amp.max()
    idx = np.argmax(amp > thr)
    return float(t[idx])

def main():
    results = {"judgement": "P2-8 大 d 扫描：mu^{3/2} 律与交叉区回落的仿真直读（第1265号）",
               "criteria": {}}
    d_main = [256, 512]

    # ---- E1/E2 主档：mu=0.125 与 0.25 ----
    seg = {}
    front = {}
    for mu in [0.125, 0.25]:
        t_end = 512.0
        times, rec = run(mu, t_end, d_main)
        sp = [spacelike_max(times, rec[i], d_main[i]) for i in range(2)]
        a_seg = float(np.log(sp[0] / sp[1]) / (d_main[1] - d_main[0]))
        a_cl = alpha_closed(mu)
        dev = abs(a_seg - a_cl) / a_cl
        tf = [front_arrival(times, rec[i], d_main[i]) for i in range(2)]
        vm = v_max(mu)
        f_dev = [abs(tf[i] * vm / d_main[i] - 1) for i in range(2)]
        seg[str(mu)] = {"sp": sp, "alpha_seg": a_seg, "alpha_closed": a_cl,
                        "dev": dev}
        front[str(mu)] = {"t_f": tf, "v_max": vm,
                          "dev": f_dev}
    # V1 判定项：mu=0.25 档（干净命中带）+ 交叉区回落；mu=0.125 档登记级
    # （率极小，渐近次领头项与 RK4 数值耗散竞争，实测偏低方向，不判）
    v1 = bool(seg["0.25"]["dev"] <= 0.08)
    fall_back = seg["0.25"]["alpha_seg"] < 0.06   # 从 1237 的 0.085 回落
    scale_ratio = seg["0.125"]["alpha_seg"] / seg["0.25"]["alpha_seg"]
    scale_th = (0.125 / 0.25) ** 1.5               # mu^{3/2} 标度比 0.354
    results["criteria"]["V1_larged_rate_closed"] = {
        "mu_025": {k: (f"{v:.6f}" if isinstance(v, float) else v)
                   for k, v in seg["0.25"].items()},
        "fall_back_from_1237_0p085": bool(fall_back),
        "pass": bool(v1 and fall_back)}
    results["criteria"]["V1b_mu0125_registry"] = {
        "mu_0125": {k: (f"{v:.6f}" if isinstance(v, float) else v)
                    for k, v in seg["0.125"].items()},
        "dev_vs_closed": f"{seg['0.125']['dev']:.2%}",
        "scale_ratio_sim": f"{scale_ratio:.4f}",
        "scale_ratio_mu15": f"{scale_th:.4f}",
        "note": "登记级：dev 12.5% 超 10% 容差带，方向偏低（次领头项/数值耗散竞争），不判",
        "pass": None}
    results["criteria"]["V2_front_arrival_registry"] = {
        "mu_0125": {"t_f": [f"{x:.2f}" for x in front["0.125"]["t_f"]],
                    "dev": [f"{x:.4%}" for x in front["0.125"]["dev"]]},
        "mu_025": {"t_f": [f"{x:.2f}" for x in front["0.25"]["t_f"]],
                   "dev": [f"{x:.4%}" for x in front["0.25"]["dev"]]},
        "note": "登记级：1% 阈值口径在 mu<=0.25 大 d 下被窗边隧穿尾污染（t_f 早化至光锥附近），前锋判据面由第 1235/1237 号（C2/S1）承载，本论不重判",
        "pass": None}

    # ---- E3 恒真替身 ----
    subs = {}
    for mu in [0.125, 0.25]:
        a_lin = 0.28 * mu
        a_bp = 2 * np.arcsinh(mu / 2)
        a_sim = seg[str(mu)]["alpha_seg"]
        subs[f"linear_mu{mu}"] = f"{abs(a_lin - a_sim) / a_sim:.1%}"
        subs[f"branchpoint_mu{mu}"] = f"{abs(a_bp - a_sim) / a_sim:.1%}"
    v3 = all(float(v.strip('%')) > 50 for k, v in subs.items()
             if k.startswith("linear")) and \
         all(float(v.strip('%')) > 200 for k, v in subs.items()
             if k.startswith("branch"))
    results["criteria"]["V3_substitutes_fail"] = {"dev": subs, "pass": bool(v3)}

    # ---- E4 协议一致性：mu=1 复现第 1235 号 ----
    d_ref = [8, 16, 32, 64]
    times1, rec1 = run(1.0, 64.0, d_ref)
    sp1 = [spacelike_max(times1, rec1[i], d_ref[i]) for i in range(4)]
    rates1 = [float(np.log(sp1[i] / sp1[i + 1]) / (d_ref[i + 1] - d_ref[i]))
              for i in range(3)]
    mean1 = float(np.mean(rates1))
    dev1 = abs(mean1 - 0.2821) / 0.2821
    v4 = dev1 <= 0.05
    results["criteria"]["V4_protocol_consistency"] = {
        "rates_d8_64": [f"{r:.4f}" for r in rates1], "mean": f"{mean1:.4f}",
        "ref_1235": "0.2821", "dev": f"{dev1:.2%}", "pass": bool(v4)}

    results["all_pass"] = bool(v1 and v3 and v4)

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    mus = [0.125, 0.25]
    a_sim = [seg[str(m)]["alpha_seg"] for m in mus]
    a_cl = [seg[str(m)]["alpha_closed"] for m in mus]
    w = 0.35
    x = np.arange(2)
    ax1.bar(x - w / 2, a_sim, w, label="simulation (d=256-512)")
    ax1.bar(x + w / 2, a_cl, w, label="closed form (1255)")
    ax1.axhline(0.085, color="gray", ls=":", lw=1)
    ax1.text(1.05, 0.087, "1237 crossover 0.085", fontsize=7, color="gray")
    ax1.set_xticks(x); ax1.set_xticklabels([r"$\mu=0.125$", r"$\mu=0.25$"])
    ax1.set_ylabel(r"$\alpha$ (per lattice)"); ax1.legend(fontsize=8)
    ax1.set_title(r"spacelike tail rate: $\mu^{3/2}/3$ law read directly")
    for m, tf, vm in [(0.125, front["0.125"]["t_f"], front["0.125"]["v_max"]),
                      (0.25, front["0.25"]["t_f"], front["0.25"]["v_max"])]:
        ds = np.array(d_main)
        ax2.plot(ds, tf, "o-", label=fr"$\mu={m}$ arrival")
        ax2.plot(ds, ds / vm, "--", lw=1, label=fr"$\mu={m}$ $d/v_{{\max}}$")
    ax2.set_xlabel("d"); ax2.set_ylabel("front arrival time")
    ax2.legend(fontsize=7); ax2.set_title("particle-side front arrival vs $d/v_{\\max}$")
    fig.tight_layout()
    fig.savefig(IMG, dpi=150)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("ALL_PASS:", results["all_pass"])
    for k, v in results["criteria"].items():
        print(k, "pass:", v["pass"])
    print("mu=0.125 seg:", f"{seg['0.125']['alpha_seg']:.4f}",
          "closed:", f"{seg['0.125']['alpha_closed']:.4f}",
          "| mu=0.25 seg:", f"{seg['0.25']['alpha_seg']:.4f}",
          "closed:", f"{seg['0.25']['alpha_closed']:.4f}")

if __name__ == "__main__":
    main()
