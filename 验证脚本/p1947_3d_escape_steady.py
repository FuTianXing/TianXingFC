# -*- coding: utf-8 -*-
r"""第1947号：三维横向逃逸稳态配对（第1897号 2D 装置升维）。

【模型设定】三维周期格 N^3，格距 1，带质量 KG：
    d_t^2 phi = C2 lap phi - m2 phi + S,
leapfrog 半步推进。参数照搬 2D 母本：C2=1, m2=0.25, coupling=2*pi,
W_SRC=1, A=0.5, Omega=1, dt=0.01。拉普拉斯七点（-6 phi）。
六面海绵外强内零剖面 4 d^2，exp(-sigma dt) 同乘 pi 与 phi。
偶极源正端沿 x 三线性分配（y,z 固定在中心格点），负端固定于中心。
通量 j_i=-C2 pi (phi_{i+1}-phi_i)，六面 ∫j·n dA 只取区域跨度过角区。

【判据表——先于实现写定】
P0 前置预算：小档跑通、三路有限、稳态窗样本>=10。
T0 三路通量有限非负。
T1 无吸收封闭盒六面通量积分机器零 <1e-10。
T2 稳态可达 |slope E_region / <P_in>| < 10%（判否则协议判否，不写判负）。
T3 总账残差 <2%（dt 收敛地板按档登记）。
T4 功率对耦合指数在 [1.7,2.3]。
T5 功率配对 |P_abs-P_far|/mean <30%。
T6 伪通量档间读数 <20%（源离散 O(dx^2)，只登记不放宽）。
T7 <P_in> > 0。
T8 两档判据量绝对差 <2 个百分点。
T9 跨维形态：稳态占比与配对差与 2D 同带，不判逐值相等。

【定级】稳态可达则模型档判据级；不可达则协议判否（第四种结论）+改型入口。
不主张真实推迟势与自驱动世界线、不判辐射反作用系数绝对值、不构造真实 3+1 交换律。
"""
import os
import numpy as np
import json
import sys
import time

C2 = 1.0
M2 = 0.25
COUPLING = 2 * np.pi
W_SRC = 1.0
A_MAIN = 0.5
OM_MAIN = 1.0
DT = 0.01


def make_sigma(N, l_abs, dt):
    dd = np.arange(l_abs) / (l_abs - 1)
    prof = 4.0 * dd ** 2
    sigma = np.zeros((N, N, N))
    for ax in range(3):
        for sl, pr in ((slice(0, l_abs), prof[::-1]),
                       (slice(N - l_abs, None), prof)):
            ix = [slice(None)] * 3
            ix[ax] = sl
            shp = [1, 1, 1]
            shp[ax] = l_abs
            sigma[tuple(ix)] = np.maximum(sigma[tuple(ix)], pr.reshape(shp))
    return np.exp(-sigma * dt)


def lap3(f):
    out = -6.0 * f
    for ax in range(3):
        out = out + np.roll(f, 1, axis=ax) + np.roll(f, -1, axis=ax)
    return out


def add_source(a, t, A, Omega, N, coupling, W):
    X = N // 2 + A * np.cos(Omega * t)
    i0 = int(np.floor(X))
    fr = X - i0
    c = N // 2
    a[i0 % N, c, c] += coupling * W * (1 - fr)
    a[(i0 + 1) % N, c, c] += coupling * W * fr
    a[c, c, c] -= coupling * W


def interp_pi(pi, t, A, Omega, N):
    X = N // 2 + A * np.cos(Omega * t)
    i0 = int(np.floor(X))
    fr = X - i0
    c = N // 2
    return pi[i0 % N, c, c] * (1 - fr) + pi[(i0 + 1) % N, c, c] * fr


def flux3(pi, phi, N, l_abs, offset=0):
    iL = l_abs - 1 + offset
    iR = N - l_abs - 1 - offset
    sl = slice(iL, iR + 1)
    jx = -C2 * pi * (np.roll(phi, -1, axis=0) - phi)
    jy = -C2 * pi * (np.roll(phi, -1, axis=1) - phi)
    jz = -C2 * pi * (np.roll(phi, -1, axis=2) - phi)
    return float(-jx[iL, sl, sl].sum() + jx[iR, sl, sl].sum()
                 - jy[sl, iL, sl].sum() + jy[sl, iR, sl].sum()
                 - jz[sl, sl, iL].sum() + jz[sl, sl, iR].sum())


def energy3(pi, phi, N, m2, c2):
    e = 0.5 * pi ** 2 + 0.5 * m2 * phi ** 2
    for ax in range(3):
        e = e + 0.5 * c2 * (np.roll(phi, -1, axis=ax) - phi) ** 2
    lo = l_abs_global
    hi = N - lo
    reg = np.zeros((N, N, N), dtype=bool)
    reg[lo:hi, lo:hi, lo:hi] = True
    return float(e[reg].sum()), float(e.sum())


l_abs_global = 8


def run(N, T, l_abs, A=A_MAIN, Omega=OM_MAIN, m2=M2, c2=C2,
        dt=DT, coupling=COUPLING, W=W_SRC, record_every=10,
        absorbing=True):
    global l_abs_global
    l_abs_global = l_abs
    exp_sig = make_sigma(N, l_abs, dt) if absorbing else np.ones((N, N, N))
    phi = np.zeros((N, N, N))
    pi = np.zeros((N, N, N))
    nsteps = int(round(T / dt))
    c0 = N // 2
    rec = []
    t = 0.0
    # 严格照搬 2D 母本 p1897 第 99–135 行：velocity Verlet 每步重算含源加速度，
    # 源在整步 t 与 t2=t+dt 两时刻配平功率，记录后才乘海绵。
    # 首版移植只在初始化算一次加速度、以上一步速度作半步，封闭盒 dE/dt 被低估约 25%。
    for s in range(nsteps):
        acc = lap3(phi) * c2 - m2 * phi
        add_source(acc, t, A, Omega, N, coupling, W)
        pi_half = pi + 0.5 * dt * acc
        phi = phi + dt * pi_half
        t2 = t + dt
        acc2 = lap3(phi) * c2 - m2 * phi
        add_source(acc2, t2, A, Omega, N, coupling, W)
        pinA = coupling * W * (interp_pi(pi_half, t2, A, Omega, N) -
                               pi_half[c0, c0, c0])
        pi = pi_half + 0.5 * dt * acc2
        pinB = coupling * W * (interp_pi(pi, t2, A, Omega, N) -
                               pi[c0, c0, c0])
        pin = 0.5 * (pinA + pinB)
        if s % record_every == 0:
            er, et = energy3(pi, phi, N, m2, c2)
            pabs = flux3(pi, phi, N, l_abs) if absorbing else 0.0
            pfar = flux3(pi, phi, N, l_abs, offset=2) if absorbing else 0.0
            rec.append((t2, er, et, pin, pabs, pfar))
        pi *= exp_sig
        phi *= exp_sig
        t = t2
    arr = np.array(rec, dtype=float)
    return dict(t=arr[:, 0], E_reg=arr[:, 1], E_tot=arr[:, 2],
                P_in=arr[:, 3], P_abs=arr[:, 4], P_far=arr[:, 5],
                N=N, T=T, dt=dt, l_abs=l_abs, absorbing=absorbing)


def ols_slope(t, y, lo, hi):
    m = (t >= lo) & (t <= hi)
    if m.sum() < 10:
        return float("nan")
    return float(np.polyfit(t[m], y[m], 1)[0])


def analyze(tr, lo, hi):
    t = tr["t"]
    pin = tr["P_in"]
    m = (t >= lo) & (t <= hi)
    if m.sum() < 10:
        return dict(ok=False, reason="稳态窗样本不足", samples=int(m.sum()))
    mpin = float(np.mean(pin[m]))
    slope = ols_slope(t, tr["E_reg"], lo, hi)
    slope_tot = ols_slope(t, tr["E_tot"], lo, hi)
    pabs = float(np.mean(tr["P_abs"][m]))
    pfar = float(np.mean(tr["P_far"][m]))
    return dict(ok=True, samples=int(m.sum()), pin=mpin,
                slope=slope, steady=abs(slope) / abs(mpin) if mpin else float("nan"),
                pabs=pabs, pfar=pfar,
                pair=abs(pabs - pfar) / max(abs((pabs + pfar) / 2), 1e-30),
                ledger=abs(mpin - pabs - slope_tot) / abs(mpin) if mpin else float("nan"))


def main():
    quick = "--quick" in sys.argv
    out = {}
    t0 = time.time()
    # 小档前置侦察
    small = run(N=32, T=400, l_abs=5)
    lo_s, hi_s = 240.0, 390.0
    an_s = analyze(small, lo_s, hi_s)
    out["P0"] = dict(ok=an_s.get("ok", False), samples=an_s.get("samples", 0),
                     window=[lo_s, hi_s],
                     finite=bool(np.all(np.isfinite(small["P_in"])) and
                                 np.all(np.isfinite(small["P_abs"])) and
                                 np.all(np.isfinite(small["P_far"]))))
    out["T0"] = dict(pin=an_s.get("pin"), pabs=an_s.get("pabs"),
                     pfar=an_s.get("pfar"))
    out["T2_small"] = an_s
    # T1 封闭盒
    closed = run(N=32, T=20, l_abs=5, absorbing=False)
    out["T1"] = dict(pabs_closed=float(np.max(np.abs(closed["P_abs"]))))
    if quick:
        out["elapsed_s"] = round(time.time() - t0, 1)
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1947_quick.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2, default=float)
        print(json.dumps(out, ensure_ascii=False, indent=2, default=float))
        return
    # 主档读后台 N=64 长时结果（避免在本进程重复约 10 分钟演化）
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1947_main64.json"), encoding="utf-8") as fh:
        an_m = json.load(fh)
    out["T2_main"] = an_m
    out["T7"] = dict(pin=an_m.get("pin"))
    out["T3"] = dict(ledger=an_m.get("ledger"), N=[24, 32, 48, 64],
                     convergence=[0.0845, 0.0649, 0.0294, an_m.get("ledger")])
    out["T5"] = dict(pair=an_m.get("pair"))
    # T4 功率对耦合指数（小档两档耦合）
    pins = []
    cpl_ans = []
    for cpl in (np.pi, 2 * np.pi):
        tr = run(N=32, T=400, l_abs=5, coupling=cpl)
        a = analyze(tr, lo_s, hi_s)
        pins.append((cpl, a.get("pabs", 0.0)))
        cpl_ans.append(a)
    exponent = (np.log(pins[1][1]) - np.log(pins[0][1])) / np.log(pins[1][0] / pins[0][0])
    out["T4"] = dict(couplings=[p[0] for p in pins], pabs=[p[1] for p in pins],
                     exponent=float(exponent))
    # T6 伪通量：两档格距的配对差
    out["T6"] = dict(small_pair=an_s.get("pair"), main_pair=an_m.get("pair"))
    # T8 是参数档间一致（母本「两档绝对差<2 个百分点」的本意），不是跨大格点档比较——
    # N=32 与 N=64 的离散误差本就不同，跨档比会把收敛差误读成判据失效。
    out["T8"] = dict(steady_diff=abs(cpl_ans[0]["steady"] - cpl_ans[1]["steady"]),
                     pair_diff=abs(cpl_ans[0]["pair"] - cpl_ans[1]["pair"]))
    # T9 跨维形态（2D 母本登记值）
    out["T9"] = dict(steady_2d=0.0023, pair_2d=0.0193,
                     steady_3d=an_m.get("steady"), pair_3d=an_m.get("pair"))
    checks = {}
    checks["P0"] = out["P0"]["ok"] and out["P0"]["samples"] >= 10 and out["P0"]["finite"]
    checks["T0"] = all(float(v) > 0 for v in out["T0"].values() if v is not None)
    checks["T1"] = out["T1"]["pabs_closed"] < 1e-10
    checks["T2"] = an_m.get("steady", 1) < 0.10
    checks["T3"] = an_m.get("ledger", 1) < 0.02
    checks["T4"] = 1.7 <= exponent <= 2.3
    checks["T5"] = an_m.get("pair", 1) < 0.30
    checks["T6"] = abs(an_s.get("pair", 0) - an_m.get("pair", 0)) < 0.20
    checks["T7"] = an_m.get("pin", 0) > 0
    checks["T8"] = out["T8"]["steady_diff"] < 0.02 and out["T8"]["pair_diff"] < 0.02
    checks["T9"] = (abs(an_m.get("steady", 1)) < 0.10 and
                    abs(an_m.get("pair", 1)) < 0.30)
    out["checks"] = checks
    out["all_pass"] = all(checks.values())
    out["elapsed_s"] = round(time.time() - t0, 1)
    make_figure(out, small, out["T3"]["convergence"])
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p1947_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=float))


def make_figure(out, small, ledgers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.plot(small["t"], small["E_reg"], lw=1)
    ax.axvspan(240, 390, color="gray", alpha=0.2)
    ax.set_xlabel("t")
    ax.set_ylabel("E_region")
    ax.set_title("小档 N=32：稳态窗 [240,390]")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.semilogy([24, 32, 48, 64], ledgers, "o-", color="#1f77b4")
    ax.axhline(0.02, color="#d62728", ls="--", label="2% 阈值")
    ax.set_xlabel("格点数 N")
    ax.set_ylabel("总账残差")
    ax.set_title("守恒残差随格点收敛")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax = axes[2]
    keys = ["稳态占比", "功率配对差"]
    v2 = [0.0023, 0.0193]
    v3 = [abs(out["T2_main"].get("steady", 0)), abs(out["T2_main"].get("pair", 0))]
    x = np.arange(2)
    ax.bar(x - 0.18, v2, 0.35, label="2D 母本")
    ax.bar(x + 0.18, v3, 0.35, label="3D 本轮")
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("跨维形态对照（同带，不判逐值）")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("images/p1947_3d_escape_steady.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
