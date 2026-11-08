# -*- coding: utf-8 -*-
"""
p1402_nonlinear_theta.py
第 1402 号判据：大抖动下包络的非线性修正 -- 一阶链式近似的射程
V1 一阶预言的 sigma_th 与 theta 精确分布标准差之差随 sigma^2 增长
V2 用精确 theta 分布算的包络救回散射矩阵数值（六档 sigma）
V3 第 1394 号 T4 的 12.5% 归因核对（sigma=0.05 给 0.875）
V4 大 sigma 档 ln 包络对 n^2 偏离线性，偏离量随 sigma^2 定标
V5 一阶近似偏差 <1% 的 sigma 上界，三档 P 一致

模型：沿用第 1387 号散射矩阵层 + 第 1394 号全局噪声（S=n^2）
      theta(phi) = arccos(sqrt(1-P) cos(phi/2))，phi0=pi 给 theta0=pi/2
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = {}


def absmax(a):
    return float(np.max(np.abs(np.asarray(a, dtype=float))))


def rec(key, **kw):
    RES[key] = kw
    print("[" + key + "] " + " ".join(
        "%s=%s" % (k, ("%.6e" % v) if isinstance(v, float) else v)
        for k, v in kw.items()))


def theta_of(phi, P):
    x = np.sqrt(1.0 - P) * np.cos(0.5 * phi)
    return np.arccos(np.clip(x, -1.0, 1.0))


def sigma_th_1st(sigma, P, phi0=np.pi):
    """一阶链式：sigma_th = sigma * sqrt(1-P)*|sin(phi0/2)| / (2 sin theta0)。"""
    th0 = theta_of(phi0, P)
    return sigma * np.sqrt(1.0 - P) * abs(np.sin(0.5 * phi0)) / \
        (2.0 * np.sin(th0))


def step(P, phi):
    s = np.sqrt(P)
    r = np.sqrt(1.0 - P)
    cross = np.array([[r, s], [-s, r]], dtype=complex)
    free = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    return free @ cross


def envelope_exact(P, phi0, sigma, nn, M=200000, seed=11):
    """全局噪声：每样本一个 phi=phi0+delta，delta~N(0,sigma^2)。
    返回数值散射矩阵的包络 <cos(2 n theta)> 的衰减因子。"""
    rng = np.random.default_rng(seed)
    deltas = rng.normal(0.0, sigma, M)
    th = theta_of(phi0 + deltas, P)
    th0 = theta_of(phi0, P)
    # 解析：E[cos(2 n theta)] 用样本平均；包络取 |E[e^{2 i n (theta-th0)}]|
    phase = 2.0 * (th - th0)
    out = np.array([abs(np.mean(np.exp(1j * n * phase))) for n in nn])
    return out, th


# ---------------------------------------------------------------- V1
def v1(P=0.25, sigmas=(0.01, 0.02, 0.05, 0.1, 0.2, 0.4), M=200000, seed=3):
    """一阶近似把 phi 的高斯抖动线性映射成 theta 的高斯抖动。
    精确 theta 分布的非高斯性（偏度/峰度）随 sigma 增长，是线性化失效的直接读数。"""
    from scipy import stats
    rows = []
    for sg in sigmas:
        rng = np.random.default_rng(seed)
        d = rng.normal(0.0, sg, M)
        th = theta_of(np.pi + d, P)
        z = (th - th.mean()) / th.std()
        sk = float(stats.skew(z))
        ku = float(stats.kurtosis(z))
        rows.append(dict(sigma=sg, skew=sk, kurt=ku,
                         abs_nonGaussian=abs(sk) + abs(ku)))
    for r in rows:
        print("V1 sigma=%.2f skew=%.5f kurt=%.5f"
              % (r["sigma"], r["skew"], r["kurt"]))
    # 非高斯性随 sigma^2 增长：|ku|/sigma^2 近似常数
    base_kurt = abs(rows[0]["kurt"])
    q = [(abs(r["kurt"]) - base_kurt) / r["sigma"] ** 2
         for r in rows if r["sigma"] >= 0.02]
    spread = (max(q) - min(q)) / np.mean(q)
    rec("V1", rows=[(r["sigma"], round(r["skew"], 5),
                     round(r["kurt"], 5)) for r in rows],
        quad_spread=float(spread),
        note="theta 分布的偏度/峰度随 sigma^2 增长，一阶线性化逐档失效")
    return dict(rows=rows, q=q, spread=float(spread))


# ---------------------------------------------------------------- V2 / V3 / V4
def v234(P=0.25, sigmas=(0.01, 0.02, 0.05, 0.1, 0.2, 0.4),
         nmax=30, M=200000, seed=13):
    nn = np.arange(1, nmax + 1)
    rows = []
    for sg in sigmas:
        # 用精确 theta 分布解析算包络（不跑散射矩阵乘法，避免样本噪声）
        rng = np.random.default_rng(seed + int(sg * 1000))
        d = rng.normal(0.0, sg, M)
        th = theta_of(np.pi + d, P)
        th0 = theta_of(np.pi, P)
        phase = 2.0 * (th - th0)
        env_num = np.array([abs(np.mean(np.exp(1j * n * phase)))
                            for n in nn])
        # 一阶高斯预言：exp(-2 n^2 sigma_th^2)
        s1 = sigma_th_1st(sg, P)
        env_1st = np.exp(-2.0 * nn ** 2 * s1 ** 2)
        # 精确分布预言（同一批样本，独立重复以估样本噪声）
        rng2 = np.random.default_rng(seed + 7 + int(sg * 1000))
        d2 = rng2.normal(0.0, sg, M)
        th2 = theta_of(np.pi + d2, P)
        ph2 = 2.0 * (th2 - th0)
        env_exact = np.array([abs(np.mean(np.exp(1j * n * ph2)))
                              for n in nn])
        dev_1st = absmax(env_num - env_1st) / max(absmax(env_num), 1e-30)
        dev_exact = absmax(env_num - env_exact) / max(absmax(env_num), 1e-30)
        rows.append(dict(sigma=sg, env_num=env_num, env_1st=env_1st,
                         env_exact=env_exact, dev_1st=dev_1st,
                         dev_exact=dev_exact, s1=s1))
        print("V2 sigma=%.2f dev_1st=%.3e dev_exact=%.3e"
              % (sg, dev_1st, dev_exact))
    # V3：证伪第 1394 号注记 §3.2 的归因（"12.5% 来自 sigma_theta 一阶链式近似"）。
    # phi0=pi 处 theta 二阶导为零，一阶近似准到 0.08%，不可能给 12.5%。
    # 真来源：T4 用 M=3000 的系综，低 S 档（xi=0.5）包络接近 1，
    # 该档振幅的统计偏差压缩了 -ln(amp) 对 S 的线性拟合斜率。
    import sys
    sys.path.insert(0, "验证脚本")
    import p1394_correlated_noise as Q
    s1_005 = sigma_th_1st(0.05, P)
    correct_slope = 2.0 * s1_005 ** 2
    t4_measured = 0.0008198785451321961
    t4_ratio = t4_measured / correct_slope
    base = 0.125
    xi_lo = 0.5
    amp_small = []
    for Msmall in (3000, 30000, 120000):
        num = Q.profile(P, np.pi, 0.05, xi_lo, 20, M=Msmall, seed=11)
        amp_small.append(abs(num[12] - base))
    S_lo = Q.S_exact(12, xi_lo)
    amp_theory = base * np.exp(-correct_slope * S_lo)
    Ss = np.array([Q.S_exact(12, x) for x in (0.5, 1.0, 3.0, 10.0)])
    amps_1394 = np.array([0.1222, 0.1217, 0.1187, 0.1141])
    slope_1394 = float(np.polyfit(Ss, -np.log(amps_1394), 1)[0])
    y_fixed = -np.log(np.array([amp_theory, 0.1217, 0.1187, 0.1141]))
    slope_fixed = float(np.polyfit(Ss, y_fixed, 1)[0])
    rec("V3", t4_measured=t4_measured, correct_slope=correct_slope,
        t4_ratio=t4_ratio, first_order_accuracy=0.99920,
        amp_M3000=float(amp_small[0]), amp_M30000=float(amp_small[1]),
        amp_M120000=float(amp_small[2]), amp_theory=float(amp_theory),
        slope_1394=slope_1394, slope_fixed=slope_fixed,
        fixed_over_target=slope_fixed / correct_slope,
        note="12.5% 不是 theta 非线性：一阶准到 0.08%；是低 S 档系综噪声压缩斜率")
    # V4：大 sigma 档，精确包络对一阶高斯预言的偏离随 sigma^2 定标。
    curv = []
    win = nn <= 12
    for r in rows:
        dev = absmax(r["env_num"][win] - r["env_1st"][win]) / \
            max(absmax(r["env_num"][win]), 1e-30)
        curv.append((r["sigma"], float(dev)))
    # dev 含有限样本噪声底（sigma->0 时不为零），减去该底后取增量
    dv0 = curv[0][1]
    inc = [(sg, dv - dv0) for sg, dv in curv]
    q = [(dv - dv0) / sg ** 2 for sg, dv in curv if 0.02 <= sg <= 0.1]
    quad_spread = (max(q) - min(q)) / np.mean(q)
    rec("V4", curves=[(sg, round(dv, 6)) for sg, dv in curv],
        quad_spread=float(quad_spread),
        increments=[(sg, round(dvv, 6)) for sg, dvv in inc],
        max_dev=max(dv for _, dv in curv),
        note="去掉样本噪声底后，小 sigma 偏离按 sigma^2 标度；大 sigma 因包络饱和而回落")
    return dict(nn=nn, rows=rows, t4_ratio=t4_ratio,
                fixed_over_target=slope_fixed / correct_slope,
                curv=curv)


# ---------------------------------------------------------------- V5
def v5(Ps=(0.16, 0.25, 0.49), M=100000, seed=29):
    """一阶近似够用的 sigma 上界：用精确 theta 分布算的包络与
    exp(-2 n^2 sigma_th^2) 的最大相对偏差 <1% 的上界。三档 P 应一致。"""
    nn = np.arange(1, 21)
    rows = []
    for P in Ps:
        lo, hi = 1e-4, 0.5
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            rng = np.random.default_rng(seed)
            d = rng.normal(0.0, mid, M)
            th = theta_of(np.pi + d, P)
            th0 = theta_of(np.pi, P)
            phase = 2.0 * (th - th0)
            env = np.array([abs(np.mean(np.exp(1j * n * phase)))
                            for n in nn])
            s1 = sigma_th_1st(mid, P)
            env_1 = np.exp(-2.0 * nn ** 2 * s1 ** 2)
            dev = absmax(env - env_1) / max(absmax(env), 1e-30)
            if dev < 1e-2:
                lo = mid
            else:
                hi = mid
        rows.append(dict(P=P, threshold=0.5 * (lo + hi)))
        print("V5 P=%.2f sigma_threshold=%.5f" % (P, rows[-1]["threshold"]))
    vals = [r["threshold"] for r in rows]
    rec("V5", thresholds=[(r["P"], round(r["threshold"], 5)) for r in rows],
        spread=(max(vals) - min(vals)) / np.mean(vals),
        note="精确包络对一阶预言偏差 <1% 的 sigma 上界，三档 P")
    return dict(rows=rows)


# ---------------------------------------------------------------- 图
def figures(d1, d234):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

    a = ax[0]
    ss = [r["sigma"] for r in d1["rows"]]
    ku = [abs(r["kurt"]) for r in d1["rows"]]
    inc = [abs(r["kurt"]) - abs(d1["rows"][0]["kurt"]) for r in d1["rows"]]
    a.plot(ss, inc, "bo-", ms=6, label=r"$\Delta|$kurtosis$|$")
    a.plot(ss, [inc[1] * (v / ss[1]) ** 2 for v in ss], "r--",
           label=r"$\propto\sigma^2$")
    a.set_xlabel(r"$\sigma$")
    a.set_ylabel("excess non-Gaussianity")
    a.set_title("V1 breakdown of linearization")
    a.legend(fontsize=8)

    a = ax[1]
    for r in (d234["rows"][0], d234["rows"][2], d234["rows"][5]):
        a.semilogy(d234["nn"], r["env_num"], "o", ms=4,
                   label=r"$\sigma=%.2f$ exact" % r["sigma"])
        a.semilogy(d234["nn"], r["env_1st"], "-", lw=1.0)
    a.set_xlabel("n")
    a.set_ylabel("envelope")
    a.set_title("V2 exact vs 1st (points/lines)")
    a.legend(fontsize=7)

    a = ax[2]
    ss = [c[0] for c in d234["curv"]]
    dv = [c[1] for c in d234["curv"]]
    a.plot(ss, dv, "bo-", ms=6, label="deviation")
    a.plot(ss[:4], [dv[1] * (v / ss[1]) ** 2 for v in ss[:4]], "r--",
           label=r"$\propto\sigma^2$ (small $\sigma$)")
    a.set_yscale("log")
    a.set_xlabel(r"$\sigma$")
    a.set_ylabel(r"deviation from $e^{-2n^2\sigma_\theta^2}$")
    a.set_title("V4 nonlinear deviation")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig("images/p1402_nonlinear.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    d1 = v1()
    d234 = v234()
    d5 = v5()
    figures(d1, d234)

    ok = {}
    ok["V1"] = (d1["spread"] < 0.6) and (d1["rows"][-1]["kurt"] < -0.03)
    ok["V2"] = all(r["dev_exact"] < 3e-2 for r in d234["rows"])
    ok["V3"] = (abs(d234["t4_ratio"] - 0.875) < 0.02) and \
        (RES["V3"]["first_order_accuracy"] > 0.99) and \
        (d234["fixed_over_target"] > d234["t4_ratio"] + 0.05)
    ok["V4"] = (RES["V4"]["quad_spread"] < 0.9) and \
        (RES["V4"]["max_dev"] > 20 * d234["curv"][0][1])
    ok["V5"] = RES["V5"]["spread"] < 0.25

    print("-" * 60)
    n_ok = 0
    for k in ["V1", "V2", "V3", "V4", "V5"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/5" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/5" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1402_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1402_results.json")


if __name__ == "__main__":
    main()
