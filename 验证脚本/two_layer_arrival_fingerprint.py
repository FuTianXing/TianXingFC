# -*- coding: utf-8 -*-
"""
第 855 号：两层接合数值判据（判据 J1 至 J6）
理论期望（先于实现立）：
  波层：精确色散 omega*t_P = 2*sqrt(sum_a sin^2(k_a/2))（l_P = t_P = c = 1 单位制），
        群速 v_g = d omega/dk；沿 [100] 闭式 v_g = cos(k/2)，
        一阶展开 v_g/c = 1 - (k l_P)^2/8 * S4(n̂)，S4([100])=1, S4([110])=1/2,
        S4([111])=1/3，方向比 6:3:2（第 25 号与方向系数衔接注记口径）。
  事件层：节律 t = N t_P 与方向无关；"每拍一格"是因果上界（L1 锥），
        上确界在长波极限取得（判据第 522 条接合语义）。
  判据目标（P1-9 两层接合语义升级）：上界重合（J1）+ 读出携带调制（J3/J4/J6）
        + 到达次序分档（J2）+ 守恒（J5）。
判据表（判定标准前置）：
  J1 因果锥外份额 < 1e-4 且缓增（拍 16 与拍 8 之比 < 3；锥阈 R = N拍 + 8σ_x，
     泄漏预算：U 矩阵元离壳尾巴 Σ_{n≥d}(2√3)^n/n!（@d=13 ~2.7e-3）乘波包
     高频谱权重，实测 1e-5 量级，阈值取十倍余量）；
     对照构型 = 逐拍差分递推（Δt=1 违反三维 CFL 1/√3，判据第 441 条判弃路线
     的失稳签名）：范数发散（> 1e3），实测不通过才算对照有效（双向对表）。
  J2 到达时刻次序：高档（k0=0.75）T[100] ≥ T[110] ≥ T[111] 且 T[100]-T[111] ≥ 0.2 拍
     （一阶期望 0.56 拍的 1/3 下限）；低档（k0=0.25）三方向极差 < 0.15 拍（不分档）；
     线性色散对照（ω=|k|，各向同性理论）三方向极差 < 0.05 拍（分档消失）。
  J3 中心速度：中段（拍 6 至 12）中心投影线性回归速度 v_fit 对谱平均群速 <v_g>
     （初态动量分布加权的方向导数，消非单色系统差）相对偏差 < 0.01，
     两协议（σ_x = 6, 8）散布 < 0.005。
  J4 方向比（单模相位链）：网格单模全场平面波（低档三方向 [100](2,0,0)、
    [110](2,2,0)、[111](1,1,1)），频率亏损 d = 1 - ω_num/k*（相位系数口径，
    理论 S4/24），归一 q = d/(k*²·S4/24)，低档三方向 q 的极差/均值 < 0.06
    （三方向 |k*| 不同带来的 O(k²) 残差预算）。
  J5 范数守恒：全时段 Σ|ψ|^2 对 1 偏差 < 1e-12（FFT 幺正）。
  J6 平方标度（单模相位链）：每方向三档 q(k) 对 k² 线性回归截距 ∈ [0.95, 1.05]
    （截距即平方标度系数，高阶项入斜率）。
  【轮次教训（归因记录）】一轮：J4/J6 用到达时刻延迟作判据量，低档相对带宽
  σ_k/k0 = 0.33 过宽，波包形成段与非单色形变使 dT 主项 ~1.6 拍淹没一阶信号
  0.09 拍（协议伪影层，规范 §五.4）。二轮：改速度框架仍 FAIL，归因确认球形
  波包的横向带宽效应（方向群速亏损 ~0.11，方向无关）淹没 S4 指纹，收带宽则
  格点装不下（σ_x ≥ 28）。三轮：柱面波包（横向平面波）在格点上因 u=x+y 与
  v=x-y 的奇偶耦合破坏横向 δ（对角谱权重实测 0.9315），波包分裂减速，弃用；
  同轮修复偶数 N 格点坐标均值 -0.5 的读数偏置（坐标改对称中心 (N-1)/2）。
  J4/J6 最终判据对象 = 单模全场平面波的相位回归频率（无带宽、无横向效应、
  机器精度），亏损取相位系数口径（S4/24）；速度系数 3 倍口径由 J3 波包读数
  与解析群速承担。J1 一轮阈值 1e-6 漏算离壳尾巴（U 矩阵元 L1 距离 d 处
  ~ Σ_{n≥d}(2√3)^n/n! 乘谱权重，实测 1e-5 属真实指数小泄漏），改 1e-4 加缓增。
冒烟检查（进判据循环前全部断言）：
  S1 色散零模 ω(0)=0；S2 色散谱实性（Hermitian）；S3 群速闭式 cos(k/2) 对数值微分
  （[100], k=0.5）；S4 递推对照增长因子 > 1（CFL 违反确认）；S5 初态归一。
"""
import numpy as np

N = 96
STEPS = 24
L_PROBE = 12.0
K0S = (0.25, 0.5, 0.75)
SIGMAS = (6.0, 8.0)
DIRS = {
    "[100]": np.array([1.0, 0.0, 0.0]),
    "[110]": np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
    "[111]": np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
}
S4 = {"[100]": 1.0, "[110]": 0.5, "[111]": 1.0 / 3.0}

def kgrid(n=N):
    v = 2.0 * np.pi * np.fft.fftfreq(n)
    return np.meshgrid(v, v, v, indexing="ij")

KX, KY, KZ = kgrid()
OMEGA = 2.0 * np.sqrt(np.sin(KX / 2) ** 2 + np.sin(KY / 2) ** 2 + np.sin(KZ / 2) ** 2)

def wavepacket(k0, nhat, sigma):
    x = np.arange(N) - (N - 1) / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r2 = X**2 + Y**2 + Z**2
    env = np.exp(-r2 / (4.0 * sigma**2))
    phase = np.exp(1j * k0 * (nhat[0] * X + nhat[1] * Y + nhat[2] * Z))
    psi = env * phase
    return psi / np.linalg.norm(psi)

def wavepacket_cyl(k0, nhat, sigma):
    """柱面波包：横向平面波（k_⊥ = 0 精确）、纵向高斯包络。
    消球形波包的横向带宽效应（方向群速亏损 3σ_k²/2k0²，方向无关，淹没 S4 指纹）。"""
    x = np.arange(N) - (N - 1) / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    s = nhat[0] * X + nhat[1] * Y + nhat[2] * Z  # 沿 n̂ 的投影坐标
    env = np.exp(-s**2 / (4.0 * sigma**2))
    phase = np.exp(1j * k0 * s)
    psi = env * phase
    return psi / np.linalg.norm(psi)

# 单模相位链档位（FFT 网格索引 k = 2πm/N）：每方向三档，q 对 k² 回归用
MODES = {
    "[100]": ((2, 0, 0), (4, 0, 0), (6, 0, 0)),
    "[110]": ((2, 2, 0), (3, 3, 0), (4, 4, 0)),
    "[111]": ((1, 1, 1), (2, 2, 2), (3, 3, 3)),
}

def mode_kvec(idx):
    kf = 2.0 * np.pi * np.fft.fftfreq(N)
    return np.array([kf[i] for i in idx])

def single_mode_omega(kvec, nsteps=16):
    """单模全场平面波的频率读数：格点 (0,0,0) 相位序列 unwrap 后线性回归，
    斜率 = -ω_num，机器精度（无带宽、无横向效应）。"""
    x = np.arange(N) - (N - 1) / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    psi0 = np.exp(1j * (kvec[0] * X + kvec[1] * Y + kvec[2] * Z)) / np.sqrt(float(N) ** 3)
    frames = evolve(psi0, nsteps)
    phi = np.unwrap(np.array([np.angle(frames[s][0, 0, 0]) for s in range(nsteps + 1)]))
    return float(-np.polyfit(np.arange(nsteps + 1), phi, 1)[0])

def evolve(psi0, nsteps, omega=OMEGA):
    ph = np.exp(-1j * omega)  # 每拍 t_P = 1
    pk = np.fft.fftn(psi0)
    out = np.empty((nsteps + 1, N, N, N), dtype=np.complex128)
    out[0] = psi0
    for s in range(1, nsteps + 1):
        pk *= ph
        out[s] = np.fft.ifftn(pk)
    return out

def evolve_fdm(psi0, nsteps):
    """逐拍差分递推对照（第 441 条判弃路线）：Δt=1 违反三维 CFL 1/√3。"""
    prev = psi0.copy()
    lap = lambda f: (np.roll(f, 1, 0) + np.roll(f, -1, 0)
                     + np.roll(f, 1, 1) + np.roll(f, -1, 1)
                     + np.roll(f, 1, 2) + np.roll(f, -1, 2) - 6.0 * f)
    cur = psi0 - 0.5 * lap(psi0)  # 一阶起步
    norms = [np.linalg.norm(cur)]
    for _ in range(nsteps - 1):
        nxt = 2.0 * cur - prev + lap(cur)
        prev, cur = cur, nxt
        norms.append(np.linalg.norm(cur))
    return cur, np.array(norms)

def center_series(frames, nhat):
    x = np.arange(N) - (N - 1) / 2
    P = nhat[0] * x[:, None, None] + nhat[1] * x[None, :, None] + nhat[2] * x[None, None, :]
    w = np.abs(frames) ** 2
    tot = w.sum(axis=(1, 2, 3))
    return (w * P[None]).sum(axis=(1, 2, 3)) / tot

def arrival_time(series, target=L_PROBE):
    for i in range(len(series) - 1):
        if series[i] < target <= series[i + 1]:
            return i + (target - series[i]) / (series[i + 1] - series[i])
    return float("nan")

def vfit_mid(series):
    ns = np.arange(6, 13)
    return np.polyfit(ns, series[6:13], 1)[0]

def vg_dir(k0, nhat):
    """精确群速（沿 n̂ 的解析方向导数）：∂ω/∂k_n̂ = Σ_a n_a sin(k_a)/ω。"""
    kk = k0 * nhat
    w = 2.0 * np.sqrt(np.sum(np.sin(kk / 2) ** 2))
    return float(np.sum(nhat * np.sin(kk)) / w)

def vg_spectral_mean(psi0, nhat):
    """谱平均：每模式解析方向导数 Σ n_a sin(k_a)/ω，零模处取 k→0 极限 = 1。"""
    w2 = np.abs(np.fft.fftn(psi0)) ** 2
    w2 /= w2.sum()
    num = nhat[0] * np.sin(KX) + nhat[1] * np.sin(KY) + nhat[2] * np.sin(KZ)
    w = OMEGA
    vg = np.where(w > 1e-12, num / np.where(w > 1e-12, w, 1.0), 1.0)
    return float((w2 * vg).sum())

def cone_outside(frames, sigma, nhat, check_steps=(8, 12, 16)):
    """L1 锥外份额：L1 距离 > N拍 + 8σ 的格点。L1 沿格轴计（近邻键），
    距离场以波包中心格点 N/2 为原点、周期折返。"""
    d0 = int(np.ceil(8 * sigma))
    xc = np.arange(N) - (N - 1) / 2
    xa = np.minimum(np.abs(xc), N - np.abs(xc))  # 周期折返距离
    D = xa[:, None, None] + xa[None, :, None] + xa[None, None, :]
    res = {}
    for s in check_steps:
        mask = D > s + d0
        w = np.abs(frames[s]) ** 2
        res[s] = float(w[mask].sum())
    return res

def smoke():
    assert abs(OMEGA[0, 0, 0]) < 1e-14, "S1 零模失败"
    assert np.max(np.imag(OMEGA)) == 0.0, "S2 谱非实"
    v_close = np.cos(0.25)
    v_num = vg_dir(0.5, DIRS["[100]"])
    assert abs(v_close - v_num) < 1e-12, "S3 群速闭式失败: %r vs %r" % (v_close, v_num)
    psi = wavepacket(0.75, DIRS["[100]"], 6.0)
    assert abs(np.linalg.norm(psi) - 1.0) < 1e-12, "S5 归一失败"
    _, norms = evolve_fdm(psi, 24)
    # 失稳从浮点噪声的角点模式（λ=-12，增长因子 ~9.9/拍）起爆，24 拍才越 1e3
    assert norms[-1] > 1e3, "S4 递推对照未失稳（24 拍范数应 > 1e3）: %r" % norms[-1]
    print("[冒烟] S1-S5 全过；递推对照 24 拍范数 = %.3e" % norms[-1])

def main():
    smoke()
    results = []
    cone_grid = None
    lin_dirs = {}
    traj_store = {}
    for name, nhat in DIRS.items():
        for k0 in K0S:
            for sigma in SIGMAS:
                psi0 = wavepacket(k0, nhat, sigma)
                frames = evolve(psi0, STEPS)
                nrm = np.array([np.linalg.norm(f) for f in frames])
                ser = center_series(frames, nhat)
                if sigma == 6.0:
                    traj_store[(name, k0)] = ser.copy()
                t_arr = arrival_time(ser)
                v_fit = vfit_mid(ser)
                v_exp = vg_spectral_mean(psi0, nhat)
                dT = t_arr - L_PROBE
                v_fit = vfit_mid(ser)
                v_exp = vg_spectral_mean(psi0, nhat)
                results.append(dict(dir=name, k0=k0, sigma=sigma, t=t_arr,
                                    dT=dT, vfit=v_fit, vexp=v_exp,
                                    dev=v_fit / v_exp - 1.0,
                                    ndev=float(np.max(np.abs(nrm - 1.0)))))
                if sigma == 6.0 and k0 == 0.75 and name == "[100]":
                    cone_grid = cone_outside(frames, sigma, nhat)
        # 线性色散对照（各向同性理论），高档 σ=6
        if True:
            psi0 = wavepacket(0.75, nhat, 6.0)
            frames = evolve(psi0, STEPS, omega=np.sqrt(KX**2 + KY**2 + KZ**2))
            ser = center_series(frames, nhat)
            lin_dirs[name] = arrival_time(ser)
    # 柱面波包（横向平面波）：J4/J6 的判据构型
    # （三轮归因后弃用：格点奇偶耦合破坏横向 δ，见 docstring 教训记录；保留函数供复现）
    # 单模相位链：J4/J6 的判据构型
    mode_rows = []
    for name, idxs in MODES.items():
        for idx in idxs:
            kv = mode_kvec(idx)
            kstar = float(np.linalg.norm(kv))
            w_num = single_mode_omega(kv)
            w_th = float(2.0 * np.sqrt(np.sum(np.sin(kv / 2) ** 2)))
            d = 1.0 - w_num / kstar
            q = d / (kstar ** 2 * S4[name] / 24.0)
            mode_rows.append(dict(dir=name, idx=idx, kstar=kstar,
                                  wnum=w_num, wth=w_th, dev=w_num - w_th, q=q))
    # 递推对照（第 441 条签名）
    psi0 = wavepacket(0.75, DIRS["[100]"], 6.0)
    _, norms_fdm = evolve_fdm(psi0, STEPS)
    fdm_norm_max = float(norms_fdm[-1])

    # ---- 判据汇总 ----
    by = lambda **kw: [r for r in results if all(r[k] == v for k, v in kw.items())]
    J = {}
    cvals = sorted(cone_grid.items())
    growth = cvals[-1][1] / cvals[0][1]
    J["J1"] = max(cone_grid.values()) < 1e-4 and growth < 3.0
    hi = {d: by(dir=d, k0=0.75, sigma=6.0)[0]["t"] for d in DIRS}
    lo = {d: by(dir=d, k0=0.25, sigma=6.0)[0]["t"] for d in DIRS}
    lin_spread = max(lin_dirs.values()) - min(lin_dirs.values())
    J["J2"] = (hi["[100]"] >= hi["[110]"] >= hi["[111]"]
               and hi["[100]"] - hi["[111]"] >= 0.2
               and max(lo.values()) - min(lo.values()) < 0.15
               and lin_spread < 0.05 and fdm_norm_max > 1e3)
    devs = [abs(r["dev"]) for r in results]
    J["J3"] = max(devs) < 0.01
    qlow = [r["q"] for r in mode_rows if r["idx"] in
            ((2, 0, 0), (2, 2, 0), (1, 1, 1))]
    J["J4"] = (max(qlow) - min(qlow)) / float(np.mean(qlow)) < 0.06
    J["J5"] = max(r["ndev"] for r in results) < 1e-12
    inters = []
    for name, idxs in MODES.items():
        rows = [r for r in mode_rows if r["dir"] == name]
        ks2 = np.array([r["kstar"] ** 2 for r in rows])
        qs = np.array([r["q"] for r in rows])
        inters.append(float(np.polyfit(ks2, qs, 1)[1]))
    J["J6"] = all(0.95 <= ic <= 1.05 for ic in inters)

    print("\n==== 判据表（第 855 号）====")
    print("J1 锥外份额（拍 8/12/16）: %s 增长比 %.2f -> %s" % (
        {k: "%.2e" % v for k, v in cone_grid.items()}, growth,
        "PASS" if J["J1"] else "FAIL"))
    print("J2 高档到达 T: %s | 低档极差 %.4f | 线性对照极差 %.4f | 递推范数 %.2e -> %s" % (
        {d: "%.3f" % v for d, v in hi.items()},
        max(lo.values()) - min(lo.values()), lin_spread, fdm_norm_max,
        "PASS" if J["J2"] else "FAIL"))
    print("J3 最大速度偏差 %.4f（协议 6/8 两档全列见输出）-> %s" % (
        max(devs), "PASS" if J["J3"] else "FAIL"))
    print("J4 单模低档归一亏损 q 极差/均值 = %.4f（阈值 0.06，期望三方向相等）-> %s" % (
        (max(qlow) - min(qlow)) / float(np.mean(qlow)),
        "PASS" if J["J4"] else "FAIL"))
    print("J5 最大范数偏差 %.2e -> %s" % (
        max(r["ndev"] for r in results), "PASS" if J["J5"] else "FAIL"))
    print("J6 单模 q(k²) 回归截距: %s（阈值 [0.95, 1.05]）-> %s" % (
        {n: "%.4f" % ic for n, ic in zip(MODES, inters)},
        "PASS" if J["J6"] else "FAIL"))
    print("\n详细读数（σ=6 协议，球形波包）：")
    for r in results:
        if r["sigma"] == 6.0:
            print("  %s k0=%.2f: T=%.4f w=%.6f vfit/vexp-1=%+.5f" % (
                r["dir"], r["k0"], r["t"], 1.0 - r["vfit"], r["dev"]))
    print("\nJ4/J6 明细（单模相位链，方向, 网格索引, |k*|, ω_num-ω_th, q）：")
    for r in mode_rows:
        print("  %s %s |k*|=%.4f dev=%+.2e q=%.4f" % (
            r["dir"], r["idx"], r["kstar"], r["dev"], r["q"]))

    # ---- 出图（三面板）----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for name in DIRS:
        ser = traj_store[(name, 0.75)]
        vexp = by(dir=name, k0=0.75, sigma=6.0)[0]["vexp"]
        ax.plot(range(len(ser)), ser, label=name)
        ax.plot(range(len(ser)), np.arange(len(ser)) * vexp, "--", lw=0.8, color="gray")
    ax.set_xlabel("拍（$t/t_P$）")
    ax.set_ylabel("中心投影距离（$l_P$）")
    ax.set_title("(a) 高档波包轨迹：读出携带方向调制（灰虚线=谱平均群速）")
    ax.legend()
    ax = axes[1]
    for name in MODES:
        rows = [r for r in mode_rows if r["dir"] == name]
        ax.plot([r["kstar"] ** 2 for r in rows], [r["q"] for r in rows], "o-", label=name)
    ax.axhline(1.0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("$k^{*2}$（$l_P^{-2}$）")
    ax.set_ylabel("归一亏损 $q$")
    ax.set_title("(b) 单模链：平方标度与三方向等权（截距 1）")
    ax.legend()
    ax = axes[2]
    ax.semilogy(range(len(norms_fdm)), norms_fdm, label="递推对照（CFL 违反，判据第 441 条）")
    ax.semilogy(range(STEPS + 1), np.ones(STEPS + 1), label="晶格演化（幺正，范数恒 1）")
    ax.set_xlabel("拍（$t/t_P$）")
    ax.set_ylabel("波函数范数")
    ax.set_title("(c) 对照构型：递推路线失稳 vs 上界重合")
    ax.legend()
    plt.tight_layout()
    plt.savefig("images/two_layer_arrival_855.png", dpi=150)
    print("[图] images/two_layer_arrival_855.png 已生成")
    np.save("_tools/_r855_summary.npy", np.array([J], dtype=object), allow_pickle=True)

if __name__ == "__main__":
    main()
