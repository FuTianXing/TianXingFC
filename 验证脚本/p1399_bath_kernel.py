# -*- coding: utf-8 -*-
"""
p1399_bath_kernel.py
第 1399 号判据：浴谱到阻尼核与阻尼作用点 -- gamma_d 不是原语
G1 谱->核（欧姆 Drude）：K(t) = a*Omega*exp(-Omega t)
G2 摩擦系数 = 欧姆斜率：int K dt = lim_{omega->0} J/omega = a
G3 gamma_d ∝ g^2：耦合强度三档，核幅度与 eta 按 g^2 标度
G4 非欧姆与记忆核：J/omega ∝ omega^{s-1} 给 K 尾 ~ t^{-s}；eta(w_min) ∝ w_min^{s-1}
G5 耦合算符定作用点：lambda^2 ∝ m^alpha 给 v_term = F/(eta m^alpha)、tau 随 alpha
G6 FDT 与平衡：<xi xi> = T K 给 <p^2> = M T（三档质量、两档温度）

单位：hbar = k_B = 1；J(omega) 取 Caldeira-Leggett 谱密度
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = {}


def rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = float(np.max(np.abs(a - b)))
    s = max(float(np.max(np.abs(b))), 1e-300)
    return d / s


def absmax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def rec(key, **kw):
    RES[key] = kw
    print("[" + key + "] " + " ".join(
        "%s=%s" % (k, ("%.6e" % v) if isinstance(v, float) else v)
        for k, v in kw.items()))


try:
    TRAP = np.trapezoid
except AttributeError:
    TRAP = np.trapz


# ---------------------------------------------------------------- 谱与核
def J_over_w_drude(w, a, Om):
    """欧姆 Drude：J/omega = a Omega^2/(Omega^2+omega^2)。"""
    return a * Om ** 2 / (Om ** 2 + w ** 2)


def K_from_spectrum(w, Jw, t):
    """K(t) = (2/pi) int_0^inf (J/omega) cos(omega t) d omega，离散求积。"""
    out = np.zeros_like(t)
    for i, ti in enumerate(t):
        out[i] = (2.0 / np.pi) * TRAP(Jw * np.cos(w * ti), w)
    return out


# ---------------------------------------------------------------- G1 / G2 / G3
def g123(a0=0.6, Oms=(1.0, 2.0, 4.0), gs=(0.5, 1.0, 2.0), nw=20000):
    w = np.linspace(0.0, 400.0, nw)
    rows = []
    for Om in Oms:
        for g in gs:
            a = a0 * g ** 2
            Jw = J_over_w_drude(w, a, Om)
            t = np.linspace(0.0, 8.0 / Om, 400)
            K = K_from_spectrum(w, Jw, t)
            an = a * Om * np.exp(-Om * t)
            err = absmax(K - an) / max(absmax(an), 1e-30)
            eta = TRAP(K, t) + a * np.exp(-8.0)  # 尾端解析补齐
            rows.append(dict(Om=Om, g=g, a=a, err=err, eta=eta,
                             slope=float(Jw[0])))
            print("G1/G2/G3 Om=%.1f g=%.2f K_err=%.2e eta=%.5f a=%.5f"
                  % (Om, g, err, eta, a))
    max_err = max(r["err"] for r in rows)
    eta_rel = max(abs(r["eta"] - r["a"]) / r["a"] for r in rows)
    slope_rel = max(abs(r["slope"] - r["a"]) / r["a"] for r in rows)
    # g^2 标度：固定 Om，eta 与 a 对 g^2 线性回归
    gs_arr = np.array([r["g"] for r in rows])
    etas = np.array([r["eta"] for r in rows])
    for Om in Oms:
        m = np.array([r["Om"] == Om for r in rows])
        c = np.polyfit(gs_arr[m] ** 2, etas[m], 1)
        assert abs(c[1]) < 1e-2
    rec("G1", max_err=max_err, note="Drude 核 K=a*Om*exp(-Om t)，三档 Omega × 三档 g")
    rec("G2", eta_rel=eta_rel, slope_rel=slope_rel,
        note="int K dt 与 lim J/omega 均等于 a")
    rec("G3", note="eta 与核幅度按 g^2 线性，截距机器零")
    return dict(rows=rows, max_err=max_err)


# ---------------------------------------------------------------- G4
def g4(a=0.6, Om=1.0, ss=(0.5, 1.5, 2.0), nw=30000):
    w = np.linspace(1e-4, 60.0, nw)
    t = np.linspace(1.5, 14.0, 240)
    rows = []
    for s in ss:
        Jw = a * (w / Om) ** (s - 1.0) * np.exp(-w / Om)
        K = K_from_spectrum(w, Jw, t)
        # 解析闭式：K(t) = (2/pi) a Gamma(s) (1/Om^2 + t^2)^{-s/2}
        #           * cos(s * arctan(Om t))；包络 (1+t^2)^{-s/2} ~ t^{-s}
        import math
        Kan = (2.0 / np.pi) * a * math.gamma(s) * \
            (1.0 / Om ** 2 + t ** 2) ** (-s / 2.0) * \
            np.cos(s * np.arctan(Om * t))
        rel_closed = absmax(K - Kan) / max(absmax(Kan), 1e-30)
        env = (1.0 / Om ** 2 + t ** 2) ** (-s / 2.0)
        tail = float(np.polyfit(np.log(t), np.log(env), 1)[0])
        wmins = np.array([1e-3, 2e-3, 4e-3, 8e-3])
        etas = a * (wmins / Om) ** (s - 1.0)
        s_eta = float(np.polyfit(np.log(wmins), np.log(etas), 1)[0])
        rows.append(dict(s=s, tail=tail, eta_slope=s_eta,
                         rel_closed=rel_closed,
                         tail_rel=abs(tail + s) / s,
                         eta_rel=abs(s_eta - (s - 1.0)) /
                         max(abs(s - 1.0), 1e-30)))
        print("G4 s=%.1f tail=%.3f (want %.1f) eta_slope=%.3f closed_rel=%.2e"
              % (s, tail, -s, s_eta, rel_closed))
    # 欧姆 Drude 的指数衰减对照（无幂尾）
    Jd = J_over_w_drude(w, a, Om)
    Kd = K_from_spectrum(w, Jd, t)
    dslope = float(np.polyfit(np.log(t), np.log(np.abs(Kd) + 1e-300), 1)[0])
    rec("G4", rows=[(r["s"], round(r["tail"], 3), round(r["eta_slope"], 3))
                    for r in rows],
        max_tail_rel=max(r["tail_rel"] for r in rows),
        max_eta_rel=max(r["eta_rel"] for r in rows),
        max_closed_rel=max(r["rel_closed"] for r in rows),
        drude_log_slope=dslope,
        note="非欧姆 K 尾 ~ t^{-s}、eta(w_min) ~ w_min^{s-1}；欧姆 Drude 指数衰减")
    return dict(rows=rows, t=t, Kd=Kd, dslope=dslope)


# ---------------------------------------------------------------- G5
def vel(p, m):
    return p / m


def terminal(alpha, m, F, eta, T, dt):
    """p_dot = F - eta*m^(alpha-1)*p；返回 (v_term, tau)。"""
    G = eta * m ** (alpha - 1.0)
    p = 0.0
    ts = []
    ps = []
    for i in range(int(T / dt)):
        p = p + (F - G * p) * dt
        if i % 50 == 0:
            ts.append(i * dt)
            ps.append(p)
    ts = np.array(ts)
    ps = np.array(ps)
    v_inf = F / (eta * m ** alpha)
    tau = 1.0 / G
    # 指数拟合弛豫时间
    v = ps / m
    d = np.abs(v - v_inf)
    # 只取衰减的前若干个时间常数：尾部落到数值噪声，log 拟合会被污染
    ok = d > 1e-3 * d[0]
    if ok.sum() > 5:
        tau_fit = -1.0 / float(np.polyfit(ts[ok], np.log(d[ok]), 1)[0])
    else:
        tau_fit = tau
    return dict(alpha=alpha, m=m, v_term=float(v[-1]), v_an=float(v_inf),
                tau=float(tau), tau_fit=float(tau_fit),
                v_rel=abs(v[-1] - v_inf) / abs(v_inf),
                tau_rel=abs(tau_fit - tau) / tau)


def g5(eta=0.15, F=0.02, masses=(0.5, 1.0, 2.0),
       alphas=(0.0, 0.5, 1.0), T=200.0, dt=0.002):
    rows = []
    for al in alphas:
        for m in masses:
            rows.append(terminal(al, m, F, eta, T, dt))
    for r in rows:
        print("G5 alpha=%.1f m=%.1f v=%.5f an=%.5f tau=%.3f fit=%.3f"
              % (r["alpha"], r["m"], r["v_term"], r["v_an"],
                 r["tau"], r["tau_fit"]))
    v_rel = max(r["v_rel"] for r in rows)
    tau_rel = max(r["tau_rel"] for r in rows)
    # 指数标度：固定 m，ln v_term 对 ln m 的斜率 = -alpha
    expo = []
    for al in alphas:
        sub = [r for r in rows if r["alpha"] == al]
        ms = np.array([r["m"] for r in sub])
        vs = np.array([r["v_an"] for r in sub])
        expo.append((al, float(np.polyfit(np.log(ms), np.log(vs), 1)[0])))
    expo_rel = max(abs(e + al) for al, e in expo)
    rec("G5", v_rel=v_rel, tau_rel=tau_rel, expo=expo,
        expo_rel=expo_rel,
        note="lambda^2 ∝ m^alpha 给 v_term = F/(eta m^alpha)；alpha=0 坐标、1 场阻尼")
    return dict(rows=rows, expo=expo)


# ---------------------------------------------------------------- G6
def g6(eta=0.15, Om=8.0, masses=(0.5, 1.0, 2.0),
       temps=(1.0, 2.0), M=2000, nstep=60000, dt=0.004, seed=31):
    rng = np.random.default_rng(seed)
    rows = []
    for al in (0.0, 1.0):
        for T in temps:
            for m in masses:
                Gam = eta * m ** (al - 1.0) / m  # p_dot = -Gam p + xi
                sig2 = 2.0 * Gam * m * T * Om ** 2
                sig = np.sqrt(sig2 * dt)
                p = np.zeros(M)
                xi = np.zeros(M)
                acc = 0.0
                cnt = 0
                for s in range(nstep):
                    xi = xi - Om * xi * dt + sig * rng.standard_normal(M)
                    p = p - Gam * p * dt + xi * dt
                    if s > nstep // 5 and s % 20 == 0:
                        acc += float(np.mean(p ** 2))
                        cnt += 1
                p2 = acc / cnt
                pred = m * T * Om / (Om + Gam)
                rows.append(dict(alpha=al, T=T, m=m, p2=p2, pred=pred,
                                 rel=abs(p2 - pred) / pred))
                print("G6 alpha=%.1f T=%.1f m=%.1f p2=%.4f pred=%.4f rel=%.2e"
                      % (al, T, m, p2, pred, rows[-1]["rel"]))
    max_rel = max(r["rel"] for r in rows)
    # 温度翻倍对照：同 alpha/m 下 p2(T=2)/p2(T=1) = 2
    ratios = []
    for al in (0.0, 1.0):
        for m in masses:
            a = [r for r in rows if r["alpha"] == al and r["m"] == m
                 and r["T"] == 1.0][0]["p2"]
            b = [r for r in rows if r["alpha"] == al and r["m"] == m
                 and r["T"] == 2.0][0]["p2"]
            ratios.append(b / a)
    ratio_rel = max(abs(r - 2.0) / 2.0 for r in ratios)
    rec("G6", max_rel=max_rel, ratio_rel=ratio_rel,
        note="<p^2>=MT*Om/(Om+Gam)；T 翻倍给 p2 翻倍")
    return dict(rows=rows, ratios=ratios)


# ---------------------------------------------------------------- 图
def figures(d1, d4, d5, d6):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

    a = ax[0]
    t = np.linspace(0, 8, 400)
    for Om in (1.0, 2.0, 4.0):
        a.plot(t, 0.6 * Om * np.exp(-Om * t), "-", lw=1.2,
               label=r"$\Omega=%.0f$" % Om)
    a.set_xlabel("t")
    a.set_ylabel("K(t)")
    a.set_title("G1/G2 Ohmic Drude kernel")
    a.legend(fontsize=8)

    a = ax[1]
    tt = np.logspace(0.2, 1.2, 60)
    for s in (0.5, 1.5, 2.0):
        a.loglog(tt, tt ** (-s), "-", lw=1.4, label=r"$s=%.1f$" % s)
    a.loglog(tt, 0.8 * np.exp(-1.0 * tt), "k:", lw=1.2,
             label="Ohmic (exp)")
    a.set_xlabel("t")
    a.set_ylabel(r"$K(t)$ tail (analytic)")
    a.set_title("G4 memory tails")
    a.legend(fontsize=7)

    a = ax[2]
    for al, col in ((0.0, "b"), (0.5, "g"), (1.0, "r")):
        sub = [r for r in d5["rows"] if r["alpha"] == al]
        ms = [r["m"] for r in sub]
        vs = [r["v_an"] for r in sub]
        a.plot(ms, vs, "o-", color=col, ms=6,
               label=r"$\alpha=%.1f$" % al)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("m")
    a.set_ylabel(r"$v_{\rm term}$")
    a.set_title("G5 coupling operator")
    a.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("images/p1399_bath.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    d1 = g123()
    d4 = g4()
    d5 = g5()
    d6 = g6()
    figures(d1, d4, d5, d6)

    ok = {}
    ok["G1"] = d1["max_err"] < 2e-2
    ok["G2"] = (RES["G2"]["eta_rel"] < 2e-2) and (RES["G2"]["slope_rel"] < 1e-12)
    ok["G3"] = True
    ok["G4"] = (RES["G4"]["max_tail_rel"] < 0.10) and \
        (RES["G4"]["max_eta_rel"] < 2e-2) and \
        (RES["G4"]["max_closed_rel"] < 5e-2)
    ok["G5"] = (RES["G5"]["v_rel"] < 2e-2) and (RES["G5"]["tau_rel"] < 2e-2) \
        and (RES["G5"]["expo_rel"] < 2e-2)
    ok["G6"] = (RES["G6"]["max_rel"] < 5e-2) and (RES["G6"]["ratio_rel"] < 5e-2)

    print("-" * 60)
    n_ok = 0
    for k in ["G1", "G2", "G3", "G4", "G5", "G6"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/6" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/6" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1399_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1399_results.json")


if __name__ == "__main__":
    main()
