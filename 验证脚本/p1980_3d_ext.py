# -*- coding: utf-8 -*-
"""第 1980 号：周期核 α 动力学的三维非线性扩展

背景：第 1963 号的非线性三面分离（谐波、频移、叠加）与第 1970 号的搬运判据都在
一维；P1a 已在 2D/3D 用本征值法核过色散恒等（相对差 <= 1e-12）。P3-15 线仅余
三维推广这一入口。本轮把非线性读数推广到 2D/3D，检验三件事：时间演化层面是否
保持解析色散的方向结构（无额外方向项）、非线性形态（谐波、频移、叠加）在维度
升高后是否保持（对照第 872 号「软化形态在三维保持」）、方向依赖是否只有已知的
O((kl)^2) 格子修正（B2 相容）。

判据先于实现（理论期望先行，容差从误差预算推导）：

W1a 方向一致性（实测）：2D N=64 的 8 个整 bin 方向、3D N=32 的 13 个方向，
   小振幅行波 A=0.05，T=80、dt=0.01，相位投影法测频（第 1963 号 P4b 同装置，
   行波初值 v=-omega_ana*A*cos(k.x)），对解析式
   omega^2 = 4 sum_a sin^2(k_a/2) 的逐方向相对差 <= 1e-3
   （预算：velocity-Verlet 的 dt^2 频率修正 ~ (dt*omega)^2 ~ 2e-4，
   加 polyfit 残差；P1a 的本征值已给 1e-12，本轮测的是时间演化层面）。
W1b 登记读数（解析，不计判分）：等 |k| 方向族的 omega^2/k^2 散布。
   展开 omega^2/k^2 = 1 - (k^2/12) sum_a n_a^4，2D 轴向取 1、对角取 1/2，
   散布 = k^2/24；3D 轴向 1、体对角 1/3，散布 = k^2/18。这是 B2 相容的
   O((kl)^2) 已知格子修正，不是新方向项。

W2 2D 谐波：N=96、整 bin m=6、A=0.8，T=40、dt=0.02，单模沿 x。
   A 线性核档二三次谐波 <= 1e-10；B 周期核档三次谐波 >= 1e-3
   （与第 1963 号 P4a 一维同型；偶次谐波为零是 sin 差分核的结构读数，登记）。

W3 2D 频移（软化的维度保持）：
   W3a 轴模（N=128、m=8，与第 1963 号 P4b 同装置）A=0.05 对 1.2 的频移，
      与 1D 登记值 4.84029143464787e-3 相对差 <= 10%（结构恒等：沿 y 均匀时
      y 方向项为零，2D 沿 x 与 1D 逐点同方程）。
   W3b 对角模（kx=ky=2*pi*8/128）同两档振幅，判据为软化符号保持（wB(1.2) < wB(0.05)）
      且 |delta_dg|/delta_1d 对 sqrt(2) 的相对差 <= 10%。结构推导：对角模
      omega_dg = sqrt(2)*omega_ax（两轴色散相加），频移按 delta(omega^2) ~ 2c A^2
      两轴各贡献一份，delta_omega = delta(omega^2)/(2 omega)，故
      delta_dg = 2 delta(omega^2)_ax/(2*sqrt(2)*omega_ax) = sqrt(2) delta_ax。
      首版判据推成 1/sqrt(2)（把 delta(omega^2) 的 2 倍直接搬成 delta_omega 的
      1/sqrt(2)），被实测 1.494 推翻，按「预期写错改判据」订正；10% 容差覆盖
      两轴交叉项 O((kl)^2)（k=0.39 给 (k/2)^2 = 3.8%）。

W4 2D 叠加性（P4c 的维度推广）：N=128，两个 A=0.8、sigma=3 的斜交波包
   （沿 (1,1)/sqrt(2) 与 (-1,1)/sqrt(2)，各以 c 向中心对撞，T=45、dt=0.02），
   单包演化之和 对 同时演化的 L2 相对差：A 档 <= 1e-10（线性恒真档）、
   B 档 >= 1e-3（非线性破坏，预算同第 1963 号 P4c）。

W5 3D 谐波：N=32、整 bin m=4、A=0.8，T=20、dt=0.02。
   A 档二三次谐波 <= 1e-10、B 档三次谐波 >= 1e-3。

恒真 W0：2D 长波小振幅（A=0.01、|k|=0.05）两核剖面相对差 <= 1e-3
   （同第 1963 号 P4 恒真 T4）。

过程记录（首版被本轮自查推翻的三处实现，读数不采信）：
  其一，首版 W1 的「实测」直接用解析式算再与解析式比，属构造恒真；
  其二，首版 W3 沿用零初速 + 驻波投影，正是第 1963 号 P4b docstring 登记过的
        装置失效（相位在 0/pi 间跳），读出 domegaA=5.5e-3 的真线性档伪信号；
  其三，首版 W4 只放 kink 初值、无第 1970 号同型硬钉，kink 不跟随，翼部偏差 0.587；
  其四，W3b 首版判据区间 [0.3,1.2] 出自错误推导（见上），实测 1.494 订正为
        对 sqrt(2) 判，属「预期写错改判据」。
  前三条按既有装置重写，第条订正判据，读数从头采信。

可逆性等级：W1a/W2/W5 判据稳健（解析恒等与机器精度档）；W3/W4 判据敏感
（容差按结构量级给，方向与量级由 1D 登记值与线性恒真档锚定）。
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

RESULTS = {}


# ---------------------------------------------------------------- 色散与核
def omega2_analytic(kvec):
    return 4.0 * sum(np.sin(k * 0.5) ** 2 for k in kvec)


def lap_periodic(a):
    """周期核：sum_a [sin(a_{n+a}-a_n) - sin(a_n-a_{n-a})]，任意维。"""
    out = np.zeros_like(a)
    for ax in range(a.ndim):
        out += np.sin(np.roll(a, -1, axis=ax) - a) - np.sin(a - np.roll(a, 1, axis=ax))
    return out


def lap_linear(a):
    out = np.zeros_like(a)
    for ax in range(a.ndim):
        out += np.roll(a, -1, axis=ax) + np.roll(a, 1, axis=ax) - 2.0 * a
    return out


def evolve(a, v, acc, dt, nsteps):
    aa = acc(a)
    for _ in range(nsteps):
        a = a + v * dt + 0.5 * aa * dt * dt
        an = acc(a)
        v = v + 0.5 * (aa + an) * dt
        aa = an
    return a, v


def grid_phase(kvec, N):
    grids = np.meshgrid(*[np.arange(N)] * len(kvec), indexing="ij")
    return sum(k * g for k, g in zip(kvec, grids))


# ---------------------------------------------------------------- W1a 实测
def measure_omega_nd(acc, A, kvec, N, T=80.0, dt=0.01, rec=10):
    """相位投影测频（第 1963 号 P4b 装置的多维推广，行波初值）。

    a = A sin(k.x - omega t)：投影 as=A cos(omega t)、ac=-A sin(omega t)，
    ph=atan2(ac,as) 的斜率给 -omega。零初速给驻波、相位跳变，不采信。
    """
    dim = len(kvec)
    phase = grid_phase(kvec, N)
    s = np.sin(phase)
    c = np.cos(phase)
    w0 = np.sqrt(omega2_analytic(kvec))
    a = A * s.copy()
    v = -w0 * A * c
    aa = acc(a)
    steps = int(T / dt)
    ph = []
    ts = []
    norm = 2.0 / N ** dim
    for st in range(steps):
        if st % rec == 0:
            as_ = norm * np.sum(a * s)
            ac_ = norm * np.sum(a * c)
            ph.append(np.arctan2(ac_, as_))
            ts.append(st * dt)
        a = a + v * dt + 0.5 * aa * dt * dt
        an = acc(a)
        v = v + 0.5 * (aa + an) * dt
        aa = an
    ph = np.unwrap(np.array(ph))
    ts = np.array(ts)
    mask = ts > T * 0.2
    return float(abs(np.polyfit(ts[mask], ph[mask], 1)[0]))


def w1a():
    dirs2 = [(2, 0), (2, 2), (0, 2), (-2, 2), (1, 2), (2, 1), (-1, 2), (2, -1)]
    dirs3 = [(2, 0, 0), (1, 1, 0), (0, 2, 0), (1, 1, 1), (2, 2, 0), (2, 2, 2),
             (1, 2, 0), (0, 2, 2), (2, 0, 2), (3, 1, 1), (1, 2, 2), (2, 1, 2),
             (0, 0, 2)]
    rows = {}
    worst = 0.0
    for dim, N, dirs in ((2, 64, dirs2), (3, 32, dirs3)):
        for m in dirs:
            kvec = tuple(2.0 * np.pi * mm / N for mm in m)
            w_meas = measure_omega_nd(lap_periodic, 0.05, kvec, N)
            w_ana = np.sqrt(omega2_analytic(kvec))
            rel = abs(w_meas - w_ana) / w_ana
            rows["%dD_m%s" % (dim, str(m))] = {"meas": w_meas, "ana": float(w_ana),
                                               "rel": float(rel)}
            worst = max(worst, rel)
    return {"rows": rows, "worst_rel": float(worst), "pass": bool(worst <= 1e-3)}


def w1b():
    """登记读数：等 |k| 方向族的 omega^2/k^2 散布 = k^2/24（2D）、k^2/18（3D）。"""
    out = {}
    for kk in (0.05, 0.1):
        out["2D_k%.2f" % kk] = {"pred": kk ** 2 / 24.0, "ax": 0.0,
                                "diag_2d_sigma4": 0.5}
        out["3D_k%.2f" % kk] = {"pred": kk ** 2 / 18.0, "ax": 0.0,
                                "diag_3d_sigma4": 1.0 / 3.0}
    return {"rows": out}


# ---------------------------------------------------------------- W2/W5 谐波
def harm_spec(a, mbin):
    """沿第一轴的谱，返回 (二次, 三次) 谐波峰幅度。"""
    spec = np.abs(np.fft.rfft(a, axis=0))
    spec = np.max(spec.reshape(spec.shape[0], -1), axis=1)
    def amp(b):
        lo, hi = max(b - 2, 1), min(b + 3, len(spec))
        return float(np.max(spec[lo:hi])) if hi > lo else 0.0
    return amp(2 * mbin), amp(3 * mbin)


def w2_harm_2d():
    N, mbin, A = 96, 6, 0.8
    kk = 2.0 * np.pi * mbin / N
    n = np.arange(N)
    a0 = A * np.sin(kk * n)[:, None] * np.ones((1, N))
    aA, _ = evolve(a0.copy(), np.zeros_like(a0), lap_linear, 0.02, 2000)
    aB, _ = evolve(a0.copy(), np.zeros_like(a0), lap_periodic, 0.02, 2000)
    h2A, h3A = harm_spec(aA, mbin)
    h2B, h3B = harm_spec(aB, mbin)
    return {"h2A": h2A, "h3A": h3A, "h2B": h2B, "h3B": h3B,
            "pass_A": bool(max(h2A, h3A) <= 1e-10),
            "pass_B": bool(h3B >= 1e-3),
            "pass": bool(max(h2A, h3A) <= 1e-10 and h3B >= 1e-3)}


def w5_harm_3d():
    N, m3, A = 32, 4, 0.8
    kk = 2.0 * np.pi * m3 / N
    n = np.arange(N)
    a0 = A * np.sin(kk * n)[:, None, None] * np.ones((1, N, N))
    aA, _ = evolve(a0.copy(), np.zeros_like(a0), lap_linear, 0.02, 1000)
    aB, _ = evolve(a0.copy(), np.zeros_like(a0), lap_periodic, 0.02, 1000)
    h2A, h3A = harm_spec(aA, m3)
    h2B, h3B = harm_spec(aB, m3)
    return {"h2A": h2A, "h3A": h3A, "h2B": h2B, "h3B": h3B,
            "pass_A": bool(max(h2A, h3A) <= 1e-10),
            "pass_B": bool(h3B >= 1e-3),
            "pass": bool(max(h2A, h3A) <= 1e-10 and h3B >= 1e-3)}


# ---------------------------------------------------------------- W3 频移
REF_1D = 4.84029143464787e-3


def w3_freq_2d():
    N, mbin = 128, 8
    k1 = 2.0 * np.pi * mbin / N
    kax = (k1, 0.0)
    kdiag = (k1, k1)
    w_ax = [measure_omega_nd(lap_periodic, A, kax, N) for A in (0.05, 1.2)]
    w_dg = [measure_omega_nd(lap_periodic, A, kdiag, N) for A in (0.05, 1.2)]
    d_ax = abs(w_ax[1] - w_ax[0])
    d_dg = abs(w_dg[1] - w_dg[0])
    rel_ax = abs(d_ax - REF_1D) / REF_1D
    ratio_dg = d_dg / REF_1D
    rel_dg_sqrt2 = abs(ratio_dg - np.sqrt(2.0)) / np.sqrt(2.0)
    sign_neg_ax = w_ax[1] < w_ax[0]
    sign_neg_dg = w_dg[1] < w_dg[0]
    return {"w_ax": w_ax, "w_dg": w_dg, "d_ax": d_ax, "d_dg": d_dg,
            "rel_ax_vs_1d": float(rel_ax), "ratio_dg_vs_1d": float(ratio_dg),
            "rel_dg_vs_sqrt2": float(rel_dg_sqrt2),
            "sign_neg_ax": bool(sign_neg_ax), "sign_neg_dg": bool(sign_neg_dg),
            "pass_a": bool(rel_ax <= 0.10),
            "pass_b": bool(sign_neg_dg and rel_dg_sqrt2 <= 0.10),
            "pass": bool(rel_ax <= 0.10 and sign_neg_dg and rel_dg_sqrt2 <= 0.10)}


# ---------------------------------------------------------------- W4 叠加
def grad_ax(a, ax):
    return 0.5 * (np.roll(a, -1, axis=ax) - np.roll(a, 1, axis=ax))


def w4_superpose_2d():
    N, A, sig, T, dt = 128, 0.8, 3.0, 45.0, 0.02
    X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    r2 = np.sqrt(2.0)
    xi = (X + Y) / r2
    eta = (X - Y) / r2
    cen = 32.0 * r2 / 1.0  # 中心 (32,32) 的 xi = 32*sqrt(2)
    kk = 0.30
    f1 = A * np.exp(-(xi - cen) ** 2 / (2 * sig ** 2)) * np.cos(kk * xi)
    f2 = A * np.exp(-(eta - cen) ** 2 / (2 * sig ** 2)) * np.cos(kk * eta)
    # 包1 沿 +xi 右行；包2 沿 -eta 方向（+eta 的左行）
    v1 = -(grad_ax(f1, 0) + grad_ax(f1, 1)) / r2
    v2 = +(grad_ax(f2, 0) - grad_ax(f2, 1)) / r2
    steps = int(T / dt)
    outs = {}
    for name, acc in (("A", lap_linear), ("B", lap_periodic)):
        a1, _ = evolve(f1.copy(), v1.copy(), acc, dt, steps)
        a2, _ = evolve(f2.copy(), v2.copy(), acc, dt, steps)
        a12, _ = evolve(f1 + f2, v1 + v2, acc, dt, steps)
        num = np.linalg.norm(a12 - (a1 + a2))
        den = max(np.linalg.norm(a12), 1e-30)
        outs[name] = float(num / den)
    return {"relA": outs["A"], "relB": outs["B"],
            "pass_A": bool(outs["A"] <= 1e-10),
            "pass_B": bool(outs["B"] >= 1e-3),
            "pass": bool(outs["A"] <= 1e-10 and outs["B"] >= 1e-3)}


# ---------------------------------------------------------------- W0 恒真
def w0_truth():
    N, kk, A = 128, 0.05, 0.01
    n = np.arange(N)
    a0 = A * np.sin(kk * n)[:, None] * np.ones((1, N))
    aA, _ = evolve(a0.copy(), np.zeros_like(a0), lap_linear, 0.05, 800)
    aB, _ = evolve(a0.copy(), np.zeros_like(a0), lap_periodic, 0.05, 800)
    rel = float(np.max(np.abs(aA - aB)) / np.max(np.abs(aA)))
    return {"rel": rel, "pass": bool(rel <= 1e-3)}


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(str(type(o)))


def main():
    RESULTS["W1a"] = w1a()
    RESULTS["W1b"] = w1b()
    RESULTS["W2"] = w2_harm_2d()
    RESULTS["W3"] = w3_freq_2d()
    RESULTS["W4"] = w4_superpose_2d()
    RESULTS["W5"] = w5_harm_3d()
    RESULTS["W0"] = w0_truth()
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=_jsonable))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    ax = axes[0]
    rels = [v["rel"] for v in RESULTS["W1a"]["rows"].values()]
    ax.semilogy(range(len(rels)), rels, "o", color="steelblue", ms=4)
    ax.axhline(1e-3, color="r", ls="--", lw=1, label=r"判据 $10^{-3}$")
    ax.set_xlabel("方向序号")
    ax.set_ylabel(r"$|\omega_{\rm meas}-\omega_{\rm ana}|/\omega_{\rm ana}$")
    ax.set_title("(a) W1a 多维方向一致性（2D 8 向、3D 13 向）")
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = ["2D h2", "2D h3", "3D h2", "3D h3"]
    A_vals = [RESULTS["W2"]["h2A"], RESULTS["W2"]["h3A"],
              RESULTS["W5"]["h2A"], RESULTS["W5"]["h3A"]]
    B_vals = [RESULTS["W2"]["h2B"], RESULTS["W2"]["h3B"],
              RESULTS["W5"]["h2B"], RESULTS["W5"]["h3B"]]
    x = np.arange(4)
    ax.bar(x - 0.2, np.maximum(A_vals, 1e-18), 0.4, label="A 线性核")
    ax.bar(x + 0.2, np.maximum(B_vals, 1e-18), 0.4, label="B 周期核")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(1e-17, 1e0)
    ax.set_title("(b) W2/W5 谐波生成（偶次为零是结构读数）")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.bar(["轴模", "对角模"], [RESULTS["W3"]["d_ax"], RESULTS["W3"]["d_dg"]],
           color=["steelblue", "darkorange"])
    ax.axhline(REF_1D, color="k", ls=":", lw=1, label="1D 登记值")
    ax.axhline(REF_1D * np.sqrt(2), color="gray", ls="--", lw=1,
               label=r"$\sqrt{2}\times$1D（结构预言）")
    ax.set_ylabel(r"$|\Delta\omega|$（A=0.05 对 1.2）")
    ax.set_title("(c) W3 2D 频移（轴模对 1D、对角模对 sqrt(2)）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("images/p1980_3d_ext.png", dpi=130)
    print("图已存 images/p1980_3d_ext.png")

    with open("验证脚本/_p1980_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=_jsonable)


if __name__ == "__main__":
    main()
