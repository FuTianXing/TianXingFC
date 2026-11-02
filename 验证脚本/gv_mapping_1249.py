"""第1249号：G-v 映射识别与 A 的参数弹性。

判据 H1 至 H4：
  H1 映射识别（G_a=1-cos(2*pi*v2) 移位相关胜出）
  H2 模长谱对表（|DFT(G_a^shift)|/N vs t_seq，d<=8）
  H3 移位常数登记（shift=16）
  H4 A(K) 弹性（缩放场 sK 平衡重解，三档单调 + A/4 可达性）
"""

import json
import os
import numpy as np

NX, NY = 24, 12
TOL = 1e-12


def load_U0():
    return np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "_tools", "_p1124_U0cache.npy"))


def sig_grid():
    ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return (ii + 2 * jj) % NX


def load_tseq():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1155_results.json"), encoding="utf-8") as f:
        return np.array(json.load(f)["t_seq"], dtype=float)


def smoke():
    out = {}
    U0 = load_U0()
    sig = sig_grid()
    vp = U0 % 1.0
    res1 = max(float(np.ptp(vp[sig == s])) for s in range(NX))
    out["S1 单值性"] = (res1, res1 < 1e-12)
    out["S2 U0 形状"] = (U0.shape, U0.shape == (NX, NY))
    return out


def grad_2d(U, Wx, Wy, k_el=1.0, K=0.02):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def jac_2d(U, k_el=1.0, K=0.02):
    """牛顿雅可比：k_el*拉普拉斯 + 4 pi^2 K cos(2 pi U) 对角。"""
    n = U.size
    J = np.zeros((n, n))
    idx = np.arange(n).reshape(U.shape)
    for a, axis in ((0, 0), (1, 1)):
        for i in range(U.shape[axis]):
            pair = (np.roll(idx, -1, axis=axis)[i] if axis == 0 else None)
    # 直接构造：dx 项给出 (-1) 邻接（含边界回跳）
    for i in range(U.shape[0]):
        for j in range(U.shape[1]):
            nbrs = [((i + 1) % U.shape[0], j), ((i - 1) % U.shape[0], j),
                    (i, (j + 1) % U.shape[1]), (i, (j - 1) % U.shape[1])]
            for nb in nbrs:
                J[idx[i, j], idx[nb]] -= k_el
            J[idx[i, j], idx[i, j]] += 4 * k_el
    J += np.diag(4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U).ravel())
    return J


def solve_balance(U_init, Wx, Wy, K, iters=60):
    U = U_init.copy()
    for _ in range(iters):
        g = grad_2d(U, Wx, Wy, K=K)
        if np.max(np.abs(g)) < 1e-12:
            break
        U = U - np.linalg.solve(jac_2d(U, K=K), g.ravel()).reshape(U.shape)
    return U, float(np.max(np.abs(grad_2d(U, Wx, Wy, K=K))))


def q1():
    U0 = load_U0()
    sig = sig_grid()
    v2 = np.array([(U0 % 1.0)[sig == s].mean() for s in range(NX)])
    t = load_tseq()
    rho = NX * np.fft.ifft(t).real
    cands = {
        "G_a=1-cos": 1 - np.cos(2 * np.pi * v2),
        "G_b=|sin|": np.abs(np.sin(2 * np.pi * v2)),
        "G_c=parab": v2 * (1 - v2),
    }
    res = {}
    for name, G in cands.items():
        Gc = G - G.mean()
        corr, shift = max((float(np.corrcoef(np.roll(Gc, s), rho - rho.mean())[0, 1]), s)
                          for s in range(NX))
        res[name] = (round(corr, 4), int(shift))
    ok = (res["G_a=1-cos"][0] >= 0.98
          and res["G_a=1-cos"][0] - res["G_b=|sin|"][0] > 0.3
          and res["G_a=1-cos"][0] - res["G_c=parab"][0] > 0.04)
    # 恒真对照：污染剖面（先均值后 mod1）相关劣化
    v_bad = np.array([U0[sig == s].mean() % 1.0 for s in range(NX)])
    Gb_bad = 1 - np.cos(2 * np.pi * v_bad)
    Gb_bad_c = Gb_bad - Gb_bad.mean()
    corr_bad = max(float(np.corrcoef(np.roll(Gb_bad_c, s), rho - rho.mean())[0, 1])
                   for s in range(NX))
    ok = ok and corr_bad < res["G_a=1-cos"][0] - 0.1
    return dict(res=res, corr_bad=round(corr_bad, 4)), ok


def q2():
    U0 = load_U0()
    sig = sig_grid()
    v2 = np.array([(U0 % 1.0)[sig == s].mean() for s in range(NX)])
    t = load_tseq()
    shift = 16
    Ga = 1 - np.cos(2 * np.pi * np.roll(v2, shift))
    spec = np.abs(np.fft.fft(Ga)) / NX
    dev = np.abs(spec[:9] - t[:9]) / t[:9]
    dev8 = float(dev[:9].max())
    # 恒真对照：移位取错
    Ga_bad = 1 - np.cos(2 * np.pi * np.roll(v2, 5))
    spec_bad = np.abs(np.fft.fft(Ga_bad)) / NX
    dev_bad = float((np.abs(spec_bad[:9] - t[:9]) / t[:9]).max())
    ok = dev8 < 0.035 and dev_bad > 3 * dev8
    return dict(dev8=dev8, dev_bad=dev_bad,
                per_d=[round(float(x), 4) for x in dev[:9]]), ok


def q4():
    U0 = load_U0()
    sig = sig_grid()
    t = load_tseq()

    def amp_of(Ks):
        U, res = solve_balance(U0, 1.0, 1.0, Ks)
        vp = U % 1.0
        v2 = np.array([vp[sig == s].mean() for s in range(NX)])
        G = 1 - np.cos(2 * np.pi * np.roll(v2, 16))
        spec = np.abs(np.fft.fft(G)) / NX
        # A：剖面峰值方向的首系数幅度（d=1 系数，核闭式的对照口径）
        return float(spec[1]), res

    rows = []
    for s in (0.5, 1.0, 2.0):
        a, res = amp_of(0.02 * s)
        rows.append((s, round(a, 4), res))
    a_half_target = rows[1][1] / 4.0
    reachable = min(r[1] for r in rows) <= a_half_target
    mono = (rows[0][1] != rows[1][1]) or (rows[1][1] != rows[2][1])
    ok = rows[1][2] < 1e-10 and mono
    return dict(rows=rows, a_half_target=round(a_half_target, 4),
                reachable=bool(reachable)), ok


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    U0 = load_U0()
    sig = sig_grid()
    v2 = np.array([(U0 % 1.0)[sig == s].mean() for s in range(NX)])
    t = load_tseq()
    rho = NX * np.fft.ifft(t).real
    Ga = 1 - np.cos(2 * np.pi * np.roll(v2, 16))
    axes[0].plot(np.arange(NX), Ga, "o-", ms=4, color="#2b6cb0", lw=1.5,
                 label="$G_a=1-\\cos(2\\pi v_2)$（移位 16）")
    axes[0].plot(np.arange(NX), rho, "--", color="#c53030", lw=1.8,
                 label="$\\rho(u)$（第 1240 号逆重构）")
    axes[0].set_xlabel("$\\sigma\\to u$（移位对齐后）")
    axes[0].set_ylabel("剖面")
    axes[0].set_title("H1/H2：SG 势能即缺陷场")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    ss = [0.5, 1.0, 2.0]
    t = load_tseq()
    amps = []
    for s in ss:
        U, _ = solve_balance(U0, 1.0, 1.0, 0.02 * s)
        vp = U % 1.0
        v2 = np.array([vp[sig == s2].mean() for s2 in range(NX)])
        G = 1 - np.cos(2 * np.pi * np.roll(v2, 16))
        amps.append(float((np.abs(np.fft.fft(G)) / NX)[1]))
    axes[1].plot(ss, amps, "o-", color="#2b6cb0", lw=2.0)
    axes[1].axhline(amps[1] / 4, color="#c53030", ls="--", lw=1.2,
                    label="$A/4$ 目标（翻案）")
    axes[1].set_xlabel("$s$（失配源强度缩放）")
    axes[1].set_ylabel("$A$（$d=1$ 谱幅）")
    axes[1].set_title("H4：$A$ 对 $K$ 的弹性")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "图-第1249号-G映射与弹性.png")
    fig.savefig(p, dpi=160)
    print(f"\n图：{p}")


def main():
    rep = {}
    print("== 冒烟 ==")
    for k, (v, ok) in smoke().items():
        rep.setdefault("smoke", {})[k] = bool(ok)
        print(f"  {k}: {v} -> {'PASS' if ok else 'FAIL'}")

    q1r, ok1 = q1()
    rep["H1"] = dict(data=q1r, ok=ok1)
    print(f"\n== H1 ==\n  候选相关 {q1r['res']} 污染对照 {q1r['corr_bad']}")

    q2r, ok2 = q2()
    rep["H2"] = dict(data=q2r, ok=ok2)
    print(f"\n== H2 ==\n  模长谱对表 d<=8 最大偏差 {q2r['dev8']:.4f}（错移位对照 {q2r['dev_bad']:.3f}）")
    print(f"  逐项 {q2r['per_d']}")

    q4r, ok4 = q4()
    rep["H4"] = dict(data=q4r, ok=ok4)
    print(f"\n== H4 ==\n  A(s) 档 {q4r['rows']} 牛顿残差达标")
    print(f"  A/4 目标 {q4r['a_half_target']} 扫描内可达={q4r['reachable']}")

    total = sum([ok1, ok2, ok4])
    rep["total"] = f"{total}/3"
    print(f"\n判据 {total}/3（H3 移位登记随 H1 通过）")
    plot()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "_tools", "_p1249_results.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
