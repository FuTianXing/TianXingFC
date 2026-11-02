"""第1250号：二维正演对表——层状场身份、归一自然涌现与欠定警告。

判据 Y1 至 Y3（Y4 为回填）：
  Y1 层状场 D=rho((i+2j)%24) 的 fft2 斜线支撑采样 / 288 = t_seq（全 24 支逐位）
  Y2 归一自然涌现：1/288 vs 1/24
  Y3 欠定警告：G_a 分层场同样命中；其层均值与 rho 相关 0.99 != 1
"""

import json
import os
import numpy as np

NX, NY = 24, 12
NTOT = NX * NY
TOL = 1e-14


def load_tseq():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1155_results.json"), encoding="utf-8") as f:
        return np.array(json.load(f)["t_seq"], dtype=float)


def rho_profile():
    return NX * np.fft.ifft(load_tseq()).real


def grids():
    ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return ii, jj


def sample_support(H):
    return np.array([abs(H[d, d % NY]) for d in range(NX)])


def smoke():
    out = {}
    rho = rho_profile()
    out["S1 rho 非负实"] = (bool(np.all(rho > 0)) and
                        float(np.max(np.abs(rho.imag if np.iscomplexobj(rho) else 0))),
                        bool(np.all(rho > 0)))
    out["S2 Ntot"] = (NTOT, NTOT == 288)
    return out


def q1():
    t = load_tseq()
    rho = rho_profile()
    ii, jj = grids()
    D = rho[(ii + 2 * jj) % NX]
    H = np.fft.fft2(D)
    tp = sample_support(H) / NTOT
    dev = float(np.max(np.abs(tp - t)))
    # 恒真对照：支撑错取 (d,d)（qy 不折叠）
    tp_bad = np.array([abs(H[d, min(d, NY - 1)]) for d in range(NX)]) / NTOT
    dev_bad = float(np.max(np.abs(tp_bad - t)))
    ok = dev < TOL and dev_bad > 1e-3
    return dict(dev=dev, dev_bad=dev_bad), ok


def q2():
    t = load_tseq()
    rho = rho_profile()
    ii, jj = grids()
    D = rho[(ii + 2 * jj) % NX]
    H = np.fft.fft2(D)
    tp288 = sample_support(H) / NTOT
    tp24 = sample_support(H) / NX
    dev288 = float(np.max(np.abs(tp288 - t)))
    dev24 = float(np.max(np.abs(tp24 - t)))
    ok = dev288 < TOL and dev24 > 0.1
    return dict(dev288=dev288, dev24=dev24), ok


def q3():
    U0 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "_tools", "_p1124_U0cache.npy"))
    ii, jj = grids()
    sig = (ii + 2 * jj) % NX
    v2 = np.array([(U0 % 1.0)[sig == s].mean() for s in range(NX)])
    Ga = 1 - np.cos(2 * np.pi * np.roll(v2, 16))
    t = load_tseq()
    rho = rho_profile()
    # G_a 分层场（自身归一 alpha）同样命中
    DG = Ga[(ii + 2 * jj) % NX]
    tpG = sample_support(np.fft.fft2(DG) * 0 + np.fft.fft2(DG))  # abs below
    tpG = sample_support(np.fft.fft2(DG))
    a = float(np.sum(tpG[1:9] * t[1:9]) / np.sum(tpG[1:9] ** 2))
    devG = float(np.max(np.abs(a * tpG[1:9] - t[1:9]) / t[1:9]))
    corr = float(np.corrcoef(Ga, rho)[0, 1])
    ok = devG < TOL and 0.95 < corr < 0.999
    return dict(devG=devG, alpha=round(a, 6), corr=round(corr, 4)), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    t = load_tseq()
    rho = rho_profile()
    ii, jj = grids()
    D = rho[(ii + 2 * jj) % NX]
    tp = sample_support(np.fft.fft2(D)) / NTOT
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.bar(np.arange(NX) - 0.2, t, width=0.4, color="#2b6cb0", label="$t_{\\rm seq}$（实测）")
    ax.bar(np.arange(NX) + 0.2, tp, width=0.4, color="#c53030",
           label="层状场正演 $/288$")
    ax.set_yscale("log")
    ax.set_xlabel("$d$")
    ax.set_ylabel("$t_d$")
    ax.set_title("Y1：$(1,2)$ 分层层状场的支撑采样逐位闭合")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1250号-层状场正演.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["Y1"] = dict(data=q1r, ok=ok1)
    print(f"\n== Y1 ==\n  全 24 支最大偏差 {q1r['dev']:.2e}（支撑错取对照 {q1r['dev_bad']:.3f}）")

    q2r, ok2 = q2()
    rep["Y2"] = dict(data=q2r, ok=ok2)
    print(f"\n== Y2 ==\n  1/288 偏差 {q2r['dev288']:.2e}  1/24 偏差 {q2r['dev24']:.3f}")

    q3r, ok3 = q3()
    rep["Y3"] = dict(data=q3r, ok=ok3)
    print(f"\n== Y3 ==\n  G_a 分层场命中（alpha={q3r['alpha']}，偏差 {q3r['devG']:.2e}）"
          f" 层均值 vs rho 相关 {q3r['corr']}")

    total = sum([ok1, ok2, ok3])
    rep["total"] = f"{total}/3"
    print(f"\n判据 {total}/3（Y4 为回填）")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1250_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
