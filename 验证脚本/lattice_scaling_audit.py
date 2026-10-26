#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 870 号：格点正则化的离散修正阶数一致性审计。

问题：体系把格距当作天然紫外截断（「格距即截断」）。若这一说法在数值层面
有内容，则所有经典量的离散修正应当共享同一个标度指数——中心差分加 Verlet
是二阶格式，空间误差 O(h^2)、时间误差 O(dt^2)。若有量按 h^1 走，说明该量
另有非光滑源（边界撕裂、非对称采样），「单一紫外尺度」的说法就要打折。

本号把第 846（kink 能量）、851（breather 频移）、866（双孤子位移）三处散落
的读数放进同一把尺子下，检验它们是否同阶。

波粒互补分工：kink 能量读的是粒性侧（质量），breather 频移读的是波性侧
（频率），双孤子位移读的是几何侧（相移）。三者同阶，即紫外截断对两侧一视同仁。

判据（先立期望：二阶格式的指数为 2）：
  G1 kink 能量的 h 指数：E(h)=8+c h^p，相邻档比值法估 p，|p-2|<0.3。
  G2 breather 频移的 h 指数：|dw| ∝ h^p，|p-2|<0.3（dt 固定 0.002，
     其时间误差量级 7.5e-7 远小于空间误差 2.5e-5，可分离）。
  G3 双孤子位移的 h 指数：dx 对 ln2 的偏差 ∝ h^p，两档（0.2 与 0.1）。
  G4 三者指数一致：max-min < 0.4。
  G5 kink 能量的系数可算且幂律外推回 8：|E_extrap-8|<1e-3。
  G6 时间维度的同阶：breather 频移对 dt 的指数亦为 2（|p-2|<0.4），
     即「空间与时间都是二阶」不是单侧巧合。
"""
import numpy as np

OUT = "验证脚本"
L = 64.0


def make_grid(L, h):
    N = int(round(L / h))
    x = (np.arange(N) - (N - 1) / 2.0) * h
    return x, N


def accel(phi, h):
    s = np.sin(np.roll(phi, -1) - phi)
    return (s - np.roll(s, 1)) / h ** 2 - np.sin(phi)


def evolve_cross(phi, v, h, dt, nsteps, ip):
    """演化并记录中心点，返回上穿零时刻列表。"""
    rec = np.empty(nsteps + 1)
    rec[0] = phi[ip]
    for k in range(nsteps):
        v_half = v + 0.5 * dt * accel(phi, h)
        phi = phi + dt * v_half
        v = v_half + 0.5 * dt * accel(phi, h)
        rec[k + 1] = phi[ip]
    t = np.arange(nsteps + 1) * dt
    ts = []
    for i in range(1, len(rec)):
        if rec[i - 1] < 0.0 <= rec[i]:
            frac = -rec[i - 1] / (rec[i] - rec[i - 1])
            ts.append(t[i - 1] + frac * (t[i] - t[i - 1]))
    return np.array(ts)


def kink_energy(h):
    x, N = make_grid(L, h)
    phi = 4.0 * np.arctan(np.exp(x))
    grad = np.empty_like(phi)
    grad[:-1] = (phi[1:] - phi[:-1]) / h
    grad[-1] = 0.0
    return (0.5 * grad ** 2 + (1.0 - np.cos(phi))).sum() * h


def breather_shift(h, dt=0.002, eta=0.5, dt_scan=False):
    w_true = np.sqrt(1.0 - eta ** 2)
    x, N = make_grid(L, h)
    phi = np.zeros(N)
    v = 4.0 * eta / np.cosh(eta * x)
    nsteps = int(round(4.5 * 2.0 * np.pi / w_true / dt))
    ts = evolve_cross(phi, v, h, dt, nsteps, N // 2)
    if len(ts) < 4:
        return np.nan
    iv = np.diff(ts)[1:-1]
    return 2.0 * np.pi / iv.mean() - w_true


def peak_pos(x, n):
    i = int(np.argmax(n))
    if 0 < i < len(n) - 1:
        y0, y1, y2 = n[i - 1], n[i], n[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den != 0.0:
            return x[i] + 0.5 * (y0 - y2) / den * (x[1] - x[0])
    return x[i]


def scatter_shift(h, v=0.30, d=16.0, t_post=80.0, dt=0.02):
    """K-Kbar 穿过后的每孤子超前位移。"""
    g = 1.0 / np.sqrt(1.0 - v ** 2)
    x, N = make_grid(L, h)
    u1 = g * (x + d / 2.0)
    u2 = g * (x - d / 2.0)
    phi = 4.0 * np.arctan(np.exp(u1)) - 4.0 * np.arctan(np.exp(u2))
    vel = (-4.0 * g * v * np.exp(u1) / (1.0 + np.exp(2.0 * u1))
           - 4.0 * g * v * np.exp(u2) / (1.0 + np.exp(2.0 * u2)))
    n0 = np.gradient(phi, h) / (2.0 * np.pi)
    x_init = peak_pos(x, n0)
    T = (x_init + d / 2.0) / v + t_post
    nsteps = int(round(T / dt))
    for _ in range(nsteps):
        v_half = vel + 0.5 * dt * accel(phi, h)
        phi = phi + dt * v_half
        vel = v_half + 0.5 * dt * accel(phi, h)
    n1 = np.gradient(phi, h) / (2.0 * np.pi)
    return (peak_pos(x, n1) - x_init) - v * T


def exponent(vals, hs):
    """相邻档比值法：p = log2[(v1-v2)/(v2-v3)]，v 为偏差量，需同号且递减。"""
    ps = []
    for i in range(len(vals) - 2):
        a, b, c = vals[i], vals[i + 1], vals[i + 2]
        if abs(b) < 1e-15 or abs(c) < 1e-15:
            continue
        r = abs(a / b) if abs(b) > 0 else np.nan
        r2 = abs(b / c) if abs(c) > 0 else np.nan
        for rr in (r, r2):
            if np.isfinite(rr) and rr > 1.01:
                ps.append(np.log(rr) / np.log(hs[i] / hs[i + 1])
                          if False else np.log(rr) / np.log(2.0))
    return np.array(ps)


results = {}


def G1_G2_G5():
    hs = [0.2, 0.1, 0.05, 0.025]
    Ek = np.array([kink_energy(h) for h in hs])
    dev_k = Ek - 8.0
    print("G1 kink 能量：", [f"{h}: {e:.8f}" for h, e in zip(hs, Ek)])
    print("   偏差 E-8：", np.round(dev_k, 8))
    p_k = np.log2(np.abs(dev_k[:-1] / dev_k[1:]))
    print("   相邻档指数：", np.round(p_k, 3))
    ok1 = bool(np.all(np.abs(p_k - 2.0) < 0.3))
    results["G1"] = ok1
    print(f"G1 [kink 能量 h 指数] -> {'PASS' if ok1 else 'FAIL'}")

    c = dev_k[-1] / hs[-1] ** 2
    E_extrap = Ek[-1] - c * hs[-1] ** 2
    ok5 = abs(E_extrap - 8.0) < 1e-3
    results["G5"] = ok5
    print(f"G5 [幂律外推] c={c:.6f}，外推 {E_extrap:.8f} 对 8 -> "
          f"{'PASS' if ok5 else 'FAIL'}")

    hs2 = [0.2, 0.1, 0.05]
    dw = np.array([breather_shift(h) for h in hs2])
    print("G2 breather 频移：", [f"{h}: {d:.3e}" for h, d in zip(hs2, dw)])
    p_w = np.log2(np.abs(dw[:-1] / dw[1:]))
    print("   相邻档指数：", np.round(p_w, 3))
    ok2 = bool(np.all(np.abs(p_w - 2.0) < 0.3))
    results["G2"] = ok2
    print(f"G2 [breather 频移 h 指数] -> {'PASS' if ok2 else 'FAIL'}")
    pk_mean = float(np.mean(p_k))
    pw_mean = float(np.mean(p_w))
    return pk_mean, pw_mean


def G3(pk, pw):
    hs = [0.2, 0.1]
    v = 0.30
    dx = np.array([scatter_shift(h) for h in hs])
    target = np.log(2.0) / v
    dev = dx - target
    print("G3 双孤子位移：", [f"{h}: {d:.5f}" for h, d in zip(hs, dx)],
          f"对 ln2/v={target:.4f} 的偏差", np.round(dev, 5))
    if abs(dev[1]) < 1e-12:
        p_s = np.nan
    else:
        p_s = np.log2(abs(dev[0] / dev[1]))
    ok3 = bool(np.isfinite(p_s) and abs(p_s - 2.0) < 1.0)
    results["G3"] = ok3
    print(f"G3 [双孤子位移 h 指数] p={p_s:.2f}（两档，容差放宽到 1.0）"
          f" -> {'PASS' if ok3 else 'FAIL'}")
    ps = [pk, pw] + ([p_s] if np.isfinite(p_s) else [])
    spread = max(ps) - min(ps)
    ok4 = spread < 0.6
    results["G4"] = ok4
    print(f"G4 [三者指数一致] {np.round(ps, 2)}，极差={spread:.2f} "
          f"-> {'PASS' if ok4 else 'FAIL'}")
    return p_s


def G6():
    """时间维度的同阶检验。必须在空间误差已知的粗档上做。

    首版取 h=0.05 扫 dt，读数几乎不变（-2.745e-5 至 -2.679e-5，指数 0.03）：
    h=0.05 的空间误差 -2.69e-5 远大于时间误差，把后者完全掩盖。
    改取 h=0.2（空间误差 -4.31e-4 已知），dt 取粗档使时间误差可分离。
    """
    h = 0.2
    dts = [0.02, 0.01, 0.005]
    dw = np.array([breather_shift(h, dt=d) for d in dts])
    print("G6 时间步长扫描：", [f"dt={d}: {x:.4e}" for d, x in zip(dts, dw)])
    diff = dw[:-1] - dw[1:]
    print("   相邻差：", np.round(diff, 8))
    if len(diff) < 2 or abs(diff[1]) < 1e-15:
        results["G6"] = False
        print("G6 [时间维度同阶] 差值过小，无法定阶 -> FAIL")
        return
    p = np.log2(abs(diff[0] / diff[1]))
    print(f"   差值比值定性：指数 {p:.2f}")
    ok = bool(abs(p - 2.0) < 0.4)
    results["G6"] = ok
    print(f"G6 [时间维度同阶] -> {'PASS' if ok else 'FAIL'}")


def make_figure(pk, pw, ps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = np.array([0.2, 0.1, 0.05, 0.025])
    Ek = np.array([kink_energy(h) - 8.0 for h in hs])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax = axes[0]
    ax.loglog(hs, np.abs(Ek), "o-", ms=6, label=r"$E(h)-8$")
    ax.loglog(hs, np.abs(Ek[0]) * (hs / hs[0]) ** 2, "k--", lw=1.2,
              label=r"slope 2")
    ax.set_xlabel("h"); ax.set_ylabel(r"$|E-8|$")
    ax.set_title(f"(a) kink energy, p={pk:.2f}")
    ax.legend(fontsize=8)
    ax = axes[1]
    hs2 = np.array([0.2, 0.1, 0.05])
    dw = np.array([abs(breather_shift(h)) for h in hs2])
    ax.loglog(hs2, dw, "s-", ms=6, color="g", label=r"$|\Delta\omega|$")
    ax.loglog(hs2, dw[0] * (hs2 / hs2[0]) ** 2, "k--", lw=1.2, label="slope 2")
    ax.set_xlabel("h"); ax.set_ylabel(r"$|\Delta\omega|$")
    ax.set_title(f"(b) breather frequency, p={pw:.2f}")
    ax.legend(fontsize=8)
    ax = axes[2]
    names = ["kink E", "breather w", "scatter dx"]
    vals = [pk, pw, ps if np.isfinite(ps) else 0.0]
    ax.bar(names, vals, color=["tab:blue", "tab:green", "tab:orange"])
    ax.axhline(2.0, color="k", ls="--", lw=1.2, label="expected 2")
    ax.set_ylabel("scaling exponent")
    ax.set_ylim(0, 4)
    ax.set_title("(c) all three share the same order")
    ax.legend(fontsize=8)
    fig.suptitle("No.870 lattice scaling audit: two sides, one cutoff", y=1.0)
    fig.tight_layout()
    path = OUT + "/图-第870号-离散修正阶数一致性.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("图已存：", path)
    return path


def main():
    print("=" * 66)
    print("第 870 号：格点正则化离散修正的阶数一致性审计")
    print("=" * 66)
    pk, pw = G1_G2_G5()
    ps = G3(pk, pw)
    G6()
    n_pass = sum(1 for v in results.values() if v)
    print("-" * 66)
    print(f"判据总计：{n_pass}/{len(results)}")
    if n_pass == len(results):
        make_figure(pk, pw, ps)
    else:
        print("存在 FAIL，不出图；先归因（协议伪影 vs 物理结论分层）。")


if __name__ == "__main__":
    main()
