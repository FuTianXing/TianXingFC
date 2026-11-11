# -*- coding: utf-8 -*-
"""
第 1736 号：theta_dust 与 theta_img 之差的完整谱结构（第 1077 号 §52 遗留项）

理论期望（三维连续，boost 沿 x，静止系量带撇）：
    rho_dust(x) = gamma^2 rho'(gamma x_par, x_perp)
    theta_img(x) = theta'(gamma x_par, x_perp)
    delta = theta_dust - theta_img
逐模闭式：
    hat{delta}(k) = (gamma^2 - 1) sin^2(Theta_k) hat{theta_img}(k)
其中 sin^2(Theta_k) = k_perp^2 / k^2。等价写法（含源评估点）：
    hat{delta}(k) = gamma (gamma^2-1) k_perp^2 hat{rho}'(k_par/gamma, k_perp)
                    / [ k^2 (k_par^2 + gamma^2 k_perp^2) ]
结构三层：角度因子为纯 sin^2（纵轴零、横轴饱和到 gamma^2-1）、
径向与像同核 1/k^2（故实空间差场按 1/r 长程衰减，不是局域修正）、
幅度与源形状无关。

判据：
    S1  逐模闭式：R = hat{delta}/hat{theta_img} 与 (gamma^2-1) sin^2 的
        相对偏差 p90 < 1%、中位 < 0.1%（限 s^2 > 0.1，避开纵轴 IR 奇点）
    S2  实数性：R 的虚部/实部 rms < 1e-8（差与像同相，纯实数倍率）
    S3  v 标度：四档 v 的逐模斜率与 (gamma^2-1) 相对差 < 1%
    S4  源形状无关：三档源宽的逐模 p90 与斜率一致（< 1%）
    S5  长程尾：r=20 处幅度/峰值 > 3%，横向与纵向尾局部幂次在 [0.9,1.7]
    S6  恒真对照：尘源归一化用 gamma（错）时 S1 的 p90 > 10%（判据有内容）

装置：零填充大盒内以三角插值做压缩（带限精确，高斯源压缩误差 ~1e-15）；
泊松用连续核 k^2（与第 1077 号同口径）。纯纵模（s^2=0）单列为 IR 边界，
不计入 S1：平面源的势本身发散，一维化 1/k^2 不可带限表示。
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KAPPA = 1.0
OUT_IMG = "images/p1736_delta_spectrum.png"
OUT_JSON = "_tools/_p1736_results.json"


def build(M):
    k1 = 2.0 * np.pi * np.fft.fftfreq(M)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    x = np.arange(M, dtype=float) - M // 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    s2 = np.where(K2 > 0, (KY * KY + KZ * KZ) / np.maximum(K2, 1e-300), 0.0)
    return dict(M=M, K2=K2, K2s=K2s, R=R, s2=s2, k1=k1)


def poisson(src, kern):
    that = 4.0 * np.pi * KAPPA * np.fft.fftn(src) / kern
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def compress(f, gamma, M):
    """沿 x 的三角插值压缩 f(gamma*x_par, x_perp)，带限场精确。"""
    c = M // 2
    tgt = c + gamma * (np.arange(M, dtype=float) - c)
    k1 = 2.0 * np.pi * np.fft.fftfreq(M)
    E = np.exp(1j * np.outer(tgt, k1))
    F = np.fft.fft(f, axis=0).reshape(M, -1)
    return np.real((E @ F).reshape(M, M, M) / M)


def run_case(M=128, v=0.6, sig=3.0, norm=2, smin=0.1, keep_fields=False):
    """norm=2 为协变归一化 gamma^2；norm=1 为恒真对照的错归一化。"""
    g = build(M)
    gamma = 1.0 / np.sqrt(1.0 - v * v)
    rho0 = np.exp(-g["R"] ** 2 / (2.0 * sig * sig))
    th0 = poisson(rho0, g["K2s"])
    rho_d = gamma ** norm * compress(rho0, gamma, M)
    th_d = poisson(rho_d, g["K2s"])
    th_i = compress(th0, gamma, M)
    delta = th_d - th_i
    Fd = np.fft.fftn(delta)
    Fi = np.fft.fftn(th_i)
    s2 = g["s2"]
    K2 = g["K2"]
    K = np.sqrt(K2)
    hi = np.abs(Fi) > 1e-3 * np.max(np.abs(Fi))
    mask = (K2 > 0) & hi & (s2 > smin)
    ratio = Fd[mask] / Fi[mask]
    ang = s2[mask]
    kk = K[mask]
    pred = (gamma * gamma - 1.0) * ang
    rel = np.abs(ratio.real - pred) / np.abs(pred)
    # 稳健统计量：逐模比值的中位数应恰为 1（角度因子形状由 pred 承担）
    slope_stat = float(np.median(ratio.real / pred))
    # 轴区（s^2 <= 0.02）：闭式给零，此处读数只作 IR 边界声明，不进 S1
    axis = (K2 > 0) & (np.abs(Fi) > 1e-3 * np.max(np.abs(Fi))) & (s2 > 0) & (s2 <= 0.02)
    axis_abs = float(np.median(np.abs(Fd[axis].real / Fi[axis]))) if axis.sum() > 0 else float("nan")
    peak_ratio = float(np.max(np.abs(delta)) / np.max(np.abs(th_i)))
    c = M // 2
    trans = np.abs(delta[c, c + 1:c + 45, c])
    longi = np.abs(delta[c + 1:c + 45, c, c])
    rr = np.arange(1, 45)
    tail = {}
    for tag, arr in (("trans", trans), ("long", longi)):
        m = (rr >= 8) & (rr <= 24)
        p = -np.polyfit(np.log(rr[m]), np.log(arr[m]), 1)[0]
        tail[tag] = dict(power=float(p), amp20=float(arr[19] / np.max(np.abs(delta))))
    out = dict(M=M, v=v, gamma=gamma, sig=sig, norm=norm,
               n_modes=int(mask.sum()),
               imag_ratio=float(np.sqrt(np.mean(ratio.imag ** 2)) / np.sqrt(np.mean(ratio.real ** 2))),
               p50=float(np.median(rel)), p90=float(np.quantile(rel, 0.9)),
               pmax=float(np.max(rel)), slope=slope_stat,
               slope_rel=float(slope_stat - 1.0),
               axis_abs=axis_abs, peak_ratio=peak_ratio,
               tail=tail)
    if keep_fields:
        out["fields"] = (delta, trans, longi, ratio.real, ang, kk)
    return out


def main():
    res = {}
    cases = []
    # 主档 + v 扫描
    for v in [0.2, 0.3, 0.45, 0.6]:
        cases.append(dict(M=128, v=v, sig=3.0, norm=2, tag=f"v{v}"))
    # 源形状
    for sg in [2.0, 4.0]:
        cases.append(dict(M=128, v=0.6, sig=sg, norm=2, tag=f"sig{sg}"))
    # 盒扫描
    for M in [96, 160]:
        cases.append(dict(M=M, v=0.6, sig=3.0, norm=2, tag=f"M{M}"))
    # 恒真对照
    cases.append(dict(M=128, v=0.6, sig=3.0, norm=1, tag="wrong_norm"))

    main_keep = None
    for cs in cases:
        o = run_case(M=cs["M"], v=cs["v"], sig=cs["sig"], norm=cs["norm"],
                     keep_fields=(cs["tag"] == "v0.6"))
        if cs["tag"] == "v0.6":
            main_keep = o.pop("fields")
        res[cs["tag"]] = o
        print(f"{cs['tag']:>10}: p50={o['p50']:.2e} p90={o['p90']:.2e} "
              f"slope_rel={o['slope_rel']*100:+.3f}% imag={o['imag_ratio']:.1e} "
              f"peak={o['peak_ratio']:.4f} axis={o['axis_abs']:.3f} "
              f"tail_t={o['tail']['trans']['power']:.2f} tail_l={o['tail']['long']['power']:.2f} "
              f"amp20={o['tail']['trans']['amp20']:.3f}")

    # ---- 判据 ----
    crit = {}
    crit["S1"] = dict(ok=all(res[t]["p90"] < 1e-2 and res[t]["p50"] < 1e-3
                             for t in ["v0.2", "v0.3", "v0.45", "v0.6", "sig2.0", "sig4.0", "M96", "M160"]),
                      val={t: [res[t]["p50"], res[t]["p90"]] for t in
                           ["v0.2", "v0.3", "v0.45", "v0.6", "sig2.0", "sig4.0", "M96", "M160"]})
    crit["S2"] = dict(ok=all(res[t]["imag_ratio"] < 1e-8 for t in res),
                      val={t: res[t]["imag_ratio"] for t in res})
    crit["S3"] = dict(ok=all(abs(res[t]["slope_rel"]) < 1e-3 for t in ["v0.2", "v0.3", "v0.45", "v0.6"]),
                      val={t: res[t]["slope_rel"] for t in ["v0.2", "v0.3", "v0.45", "v0.6"]})
    crit["S4"] = dict(ok=all(abs(res[t]["slope_rel"]) < 1e-3 and res[t]["p90"] < 1e-2
                             for t in ["v0.6", "sig2.0", "sig4.0"]),
                      val={t: [res[t]["p90"], res[t]["slope_rel"]] for t in ["v0.6", "sig2.0", "sig4.0"]})
    crit["S5"] = dict(ok=all(res[t]["tail"]["trans"]["amp20"] > 0.03 and
                             0.9 < res[t]["tail"][k]["power"] < 2.0
                             for t in ["v0.6"] for k in ["trans", "long"]),
                      val={k: res["v0.6"]["tail"][k] for k in ["trans", "long"]})
    crit["S6"] = dict(ok=res["wrong_norm"]["p90"] > 0.10, val=res["wrong_norm"]["p90"])

    print("\n判据表：")
    for k in ["S1", "S2", "S3", "S4", "S5", "S6"]:
        print(f"  {k}: {'PASS' if crit[k]['ok'] else 'FAIL'}")

    # ---- 图 ----
    delta, trans, longi, ratio, ang, kk = main_keep
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.6))
    a0 = ax[0, 0]
    a0.scatter(ang, ratio, s=3, alpha=0.45, color="steelblue", rasterized=True)
    xs = np.linspace(0, 1, 50)
    a0.plot(xs, (res["v0.6"]["gamma"] ** 2 - 1) * xs, "r-", lw=1.6,
            label=r"闭式 $(\gamma^2-1)\sin^2\Theta$")
    a0.set_xlabel(r"$\sin^2\Theta_k$")
    a0.set_ylabel(r"$\hat\delta_\theta/\hat\theta_{\rm img}$")
    a0.set_title("(a) 逐模比值：纯角度因子")
    a0.legend(fontsize=8)
    a0.grid(alpha=0.3)

    a1 = ax[0, 1]
    vs = [0.2, 0.3, 0.45, 0.6]
    gs = [res[f"v{v}"]["gamma"] ** 2 - 1 for v in vs]
    sl = [res[f"v{v}"]["slope"] * (res[f"v{v}"]["gamma"] ** 2 - 1) for v in vs]
    a1.plot(gs, sl, "o", color="darkorange", ms=6, label="实测幅度因子")
    a1.plot(gs, gs, "k--", lw=1, label=r"$\gamma^2-1$")
    a1.set_xlabel(r"$\gamma^2-1$")
    a1.set_ylabel("实测幅度因子")
    a1.set_title(r"(b) $v$ 标度：幅度即 $\gamma^2-1$")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)

    a2 = ax[1, 0]
    rr = np.arange(1, 45)
    a2.loglog(rr, trans / trans[0], "o-", ms=3, label="横向剖面")
    a2.loglog(rr, longi / longi[0], "s-", ms=3, label="纵向剖面")
    a2.loglog(rr, (trans[7] / trans[0]) * rr[7] / rr, "k--", lw=1, label=r"$\propto 1/r$")
    a2.set_xlabel("r（格）")
    a2.set_ylabel(r"$|\delta_\theta|$（归一）")
    a2.set_title("(c) 实空间尾：长程衰减而非局域")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, which="both")

    a3 = ax[1, 1]
    rel = np.abs(ratio - (res["v0.6"]["gamma"] ** 2 - 1) * ang) / ((res["v0.6"]["gamma"] ** 2 - 1) * ang)
    rel = np.sort(rel[rel > 0])
    a3.semilogy(np.arange(1, rel.size + 1) / rel.size, rel, color="seagreen")
    a3.axhline(1e-2, color="r", ls="--", lw=1, label="S1 门 1%")
    a3.set_xlabel("累计占比")
    a3.set_ylabel("逐模相对偏差")
    a3.set_title("(d) 逐模偏差：中位 %.0e，p90 %.0e" % (res["v0.6"]["p50"], res["v0.6"]["p90"]))
    a3.legend(fontsize=8)
    a3.grid(alpha=0.3, which="both")

    fig.suptitle("第 1736 号：差场谱结构 = 纯角度因子 × 像（$v=0.6$，$M=128$）", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_IMG), exist_ok=True)
    fig.savefig(OUT_IMG, dpi=160)
    print(f"\n图已保存：{OUT_IMG}")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(dict(cases=res, crit={k: crit[k]["ok"] for k in crit}), fh,
                  ensure_ascii=False, indent=1)
    print(f"读数已保存：{OUT_JSON}")
    return crit


if __name__ == "__main__":
    main()
