# -*- coding: utf-8 -*-
"""
p1397_pink_noise.py
第 1397 号判据：1/f 噪声下的退相干包络 -- 对数因子与反演的可辨识性
U1 噪声谱斜率 -1
U2 累积方差 S(n)/n^2 对 ln n 线性（长程）
U3 包络对 exp(-2 sigma_th^2 S_num)
U4 与白噪声（S=n）、全局（S=n^2）的区分
U5 长程区 -ln 振幅对 n^2 ln n 线性优于对 n

模型：每圈相位 phi_k = phi0 + delta_k，delta 为 FFT 合成的 1/f 噪声
      累积方差 S(n) = <(sum_{k<=n} delta_k)^2> / sigma^2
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


def step(P, phi):
    s = np.sqrt(P)
    r = np.sqrt(1.0 - P)
    cross = np.array([[r, s], [-s, r]], dtype=complex)
    free = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
    return free @ cross


def pink(n, rng):
    """FFT 合成的 1/f 噪声（频域幅度 1/sqrt(f)），归一化到 unit std。
    FFT 合成是周期的，累积和在长度末端强制闭合（T_n -> 0）；故生成 2n 长
    再截前 n 段，避开末端闭合。"""
    m = 2 * n
    w = rng.normal(size=m)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(m)
    amp = np.zeros_like(f)
    amp[1:] = 1.0 / np.sqrt(f[1:])
    d = np.fft.irfft(W * amp, m)[:n]
    sd = np.std(d)
    return d / sd if sd > 1e-300 else d


def sigma_th(P, phi0, sigma):
    th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
    return float(sigma * np.sqrt(1.0 - P) * abs(np.sin(0.5 * phi0)) /
                 (2.0 * np.sin(th0)))


def S_numeric(nmax, M, kind, xi=3.0, seed=3):
    """累积方差 S(n) = <(sum delta)^2>/sigma^2，delta 已归一到 unit std。"""
    rng = np.random.default_rng(seed)
    T = np.zeros((M, nmax + 1))
    for i in range(M):
        if kind == "pink":
            d = pink(nmax, rng)
        elif kind == "white":
            d = rng.normal(size=nmax)
        elif kind == "global":
            d = np.full(nmax, rng.normal())
        else:  # AR(1)
            a = np.exp(-1.0 / xi)
            b = np.sqrt(1.0 - a * a)
            d = np.zeros(nmax)
            d[0] = rng.normal()
            for k in range(1, nmax):
                d[k] = a * d[k - 1] + b * rng.normal()
        T[i, 1:] = np.cumsum(d)
    return T[:, 1:]


def S_spec(T):
    """从累积和数组返回 S(n)。"""
    return np.mean(T ** 2, axis=0)


# ---------------------------------------------------------------- U1
def u1(ns=(256, 512, 1024), M=400, seed=17):
    """1/f 噪声的实际功率谱斜率应为 -1（对合成结果本身校验，不是对白噪声）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        acc = np.zeros(n // 2 + 1)
        for _ in range(M):
            d = pink(n, rng)
            D = np.fft.rfft(d)
            acc += np.abs(D) ** 2
        f = np.fft.rfftfreq(n)
        m = (f > 2.0 / n) & (f < 0.4)
        sl = float(np.polyfit(np.log(f[m]), np.log(acc[m]), 1)[0])
        rows.append(dict(n=n, slope=sl))
        print("U1 n=%d slope=%.4f" % (n, sl))
    max_dev = max(abs(r["slope"] + 1.0) for r in rows)
    rec("U1", slopes=[(r["n"], round(r["slope"], 4)) for r in rows],
        max_dev=max_dev, note="1/f 合成噪声的功率谱斜率 -1")
    return dict(rows=rows, max_dev=max_dev)


# ---------------------------------------------------------------- U2
def u2(nmax=200, M=20000, seed=19):
    T = S_numeric(nmax, M, "pink", seed=seed)
    S = S_spec(T)
    nn = np.arange(1, nmax + 1)
    idx = nn >= 20
    # S/n^2 对 ln n 线性
    x = np.log(nn[idx])
    y = S[idx] / nn[idx] ** 2
    sl, ic = np.polyfit(x, y, 1)
    pred = sl * x + ic
    res = float(np.max(np.abs(y - pred)) / max(absmax(y), 1e-30))
    # 与白噪声、全局的 S 对比
    Sw = S_spec(S_numeric(nmax, M, "white", seed=seed))
    Sg = S_spec(S_numeric(nmax, M, "global", seed=seed))
    rec("U2", slope_ln=float(sl), intercept=float(ic), lin_res=res,
        S20=float(S[19]), S100=float(S[99]), S200=float(S[199]),
        white200=float(Sw[199]), global200=float(Sg[199]),
        note="S(n)/n^2 对 ln n 线性；S 在长程介于 n 与 n^2 之间")
    return dict(nn=nn, S=S, Sw=Sw, Sg=Sg, sl=float(sl), ic=float(ic),
                res=res)


# ---------------------------------------------------------------- U3 / U4
def u34(nmax=200, M=3000, P=0.25, phi0=np.pi, sigma=0.05, seed=23):
    """跑散射矩阵乘积，测包络；S 用同一批噪声的数值估计。"""
    rng = np.random.default_rng(seed)
    sth = sigma_th(P, phi0, sigma)
    th0 = np.arccos(np.sqrt(1.0 - P) * np.cos(0.5 * phi0))
    sth2 = 1.0 - (1.0 - P) * np.cos(0.5 * phi0) ** 2
    base = P / (2.0 * sth2)
    acc = np.zeros(nmax + 1)
    Tsum = np.zeros((nmax + 1))
    # 同批样本同时给出 S（单样本轨迹的振幅不用于 S，S 用大样本另算）
    for _ in range(M):
        d = pink(nmax, rng) * sigma
        U = np.eye(2, dtype=complex)
        for k in range(1, nmax + 1):
            U = step(P, phi0 + d[k - 1]) @ U
            acc[k] += abs(U[1, 0]) ** 2
    num = acc / M
    S = S_spec(S_numeric(nmax, 20000, "pink", seed=31))
    nn = np.arange(1, nmax + 1)
    an = P / sth2 * 0.5 * (1.0 - np.cos(2 * nn * th0) *
                           np.exp(-2.0 * sth ** 2 * S))
    got = num[1:nmax + 1]
    rel = absmax(got - an) / max(absmax(an), 1e-30)
    rec("U3", rel=rel, sigma_th=sth,
        note="包络对 exp(-2 sigma_th^2 S_num)")
    return dict(nn=nn, num=got, an=an, S=S, rel=rel, base=base,
                sth=sth, th0=th0)


def u4(nmax=200, M=20000, seed=41):
    """同一 sigma 下的 S 斜率：白、1/f、AR(1)、全局。"""
    out = {}
    for kind in ("white", "pink", "ar1", "global"):
        S = S_spec(S_numeric(nmax, M, kind, xi=3.0, seed=seed))
        nn = np.arange(1, nmax + 1)
        idx = nn >= 20
        sl = float(np.polyfit(np.log(nn[idx]), np.log(S[idx]), 1)[0])
        out[kind] = dict(S=S, slope=sl)
        print("U4 %-7s log-slope=%.3f" % (kind, sl))
    rec("U4", slopes={k: round(v["slope"], 3) for k, v in out.items()},
        note="白 1、全局 2、AR(1) 1、1/f 在 1 与 2 之间（约 1.5 至 2）")
    return out


# ---------------------------------------------------------------- U5
def u5(nmax=200, M=20000, seed=43):
    S = S_spec(S_numeric(nmax, M, "pink", seed=seed))
    nn = np.arange(1, nmax + 1).astype(float)
    idx = nn >= 30
    y = S
    # 候选：a n^2 ln n + b n^2；或 a n + b
    X1 = np.column_stack([nn[idx] ** 2 * np.log(nn[idx]), nn[idx] ** 2])
    c1, *_ = np.linalg.lstsq(X1, y[idx], rcond=None)
    r1 = float(np.std(y[idx] - X1 @ c1) / np.std(y[idx]))
    X2 = np.column_stack([nn[idx], np.ones(idx.sum())])
    c2, *_ = np.linalg.lstsq(X2, y[idx], rcond=None)
    r2 = float(np.std(y[idx] - X2 @ c2) / np.std(y[idx]))
    rec("U5", res_ln=r1, res_lin=r2, coef=c1.tolist(),
        note="S 对 n^2 ln n 的拟合优于对 n（残差比）")
    return dict(nn=nn, S=S, r1=r1, r2=r2, c1=c1)


# ---------------------------------------------------------------- 图
def figures(d2, d3, d4):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))

    a = ax[0]
    a.loglog(d2["nn"], d2["S"], "b-", lw=1.6, label="1/f")
    a.loglog(d2["nn"], d2["nn"].astype(float), "k:", lw=1.0, label="$n$")
    a.loglog(d2["nn"], d2["nn"].astype(float) ** 2, "k--", lw=0.8,
             label="$n^2$")
    a.loglog(d2["nn"], d2["nn"] ** 2 * (d2["sl"] * np.log(d2["nn"]) + d2["ic"]),
             "r-", lw=1.0, label=r"$n^2(\frac{1}{2}\ln n+c)$")
    a.set_xlabel("n")
    a.set_ylabel("S(n)")
    a.set_title("U2 accumulated variance")
    a.legend(fontsize=7)

    a = ax[1]
    a.plot(d3["nn"], d3["num"], "bo", ms=3, label="numerical")
    a.plot(d3["nn"], d3["an"], "r-", lw=1.0, label=r"$e^{-2\sigma_\theta^2S}$")
    a.set_xlabel("n")
    a.set_ylabel(r"$\langle|b_n|^2\rangle$")
    a.set_title("U3 envelope")
    a.legend(fontsize=7)

    a = ax[2]
    for kind, lab in (("white", "$n$"), ("pink", "1/f"),
                      ("ar1", "AR(1)"), ("global", "$n^2$")):
        a.loglog(d4[kind]["S"], "-", lw=1.2,
                 label="%s (%.2f)" % (lab, d4[kind]["slope"]))
    a.set_xlabel("n")
    a.set_ylabel("S(n)")
    a.set_title("U4 four noise kinds")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig("images/p1397_pink.png", dpi=150)
    plt.close(fig)


def main():
    print("=" * 60)
    d1 = u1()
    d2 = u2()
    d3 = u34()
    d4 = u4()
    d5 = u5()
    figures(d2, d3, d4)

    ok = {}
    ok["U1"] = d1["max_dev"] < 5e-2
    ok["U2"] = d2["res"] < 5e-2
    ok["U3"] = d3["rel"] < 5e-2
    ok["U4"] = (d4["white"]["slope"] < 1.2) and (d4["global"]["slope"] > 1.8) \
        and (1.2 < d4["pink"]["slope"] < 2.0)
    ok["U5"] = d5["r1"] < d5["r2"]

    print("-" * 60)
    n_ok = 0
    for k in ["U1", "U2", "U3", "U4", "U5"]:
        print("%s: %s" % (k, "PASS" if ok[k] else "FAIL"))
        n_ok += int(ok[k])
    print("TOTAL %d/5" % n_ok)

    RES["summary"] = {"pass": ok, "count": "%d/5" % n_ok}
    os.makedirs("_tools", exist_ok=True)
    with open("_tools/_p1397_results.json", "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=str)
    print("saved _tools/_p1397_results.json")


if __name__ == "__main__":
    main()
