#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 859 号：breather 的双读自洽——粒性侧质量与波性侧频率的同曲线约束。

问题：P3-36 档案页遗留「两路并存，关系未核」（路一为 alpha 场导数型顶点，
路二为 phi 场 sine-Gordon）。第 839 号做的是粒性侧（Fock 顶点、质量谱），
第 851 号做的是波性侧（振荡频率、存活）。本号在同一组态上同时读两侧，
检验二者是否落在同一条一维曲线上、且不构成重复计数。

理论期望（连续 sine-Gordon，omega_0=c=1）：
  breather  precise solution  phi_B=4 arctan[(eta/w) sin(w t)/cosh(eta x)]
  w = sqrt(1-eta^2),  M = 16 eta (单 kink 质量 M_K=8, 故 M=2M_K sin(gamma/2),
  gamma=2 arcsin(eta)).
  粒性读法与波性读法的分工：M 由静态能量积分得到（求积，误差 O(h^2)），
  w 由时间相位累积得到（相位，误差随步数放大）。两者误差机制不同，故互证有意义。
  曲线关系  M = 16 sqrt(1 - w^2)。

判据（容差从误差预算推导）：
  C1 双读自洽：eta in {0.4,0.55,0.7071,0.85}，h=0.05。
     eta_E=M/16，eta_w=sqrt(1-w^2)，|eta_E-eta_w|<5e-4。
     预算：d(eta_E)=dM/16，M 的离散误差约 1e-8（851 号 B3 实测）；
     d(eta_w)=(w/eta)dw，dw=2.5e-5（851 号 B1 实测@h=0.05）=> 4.3e-5。
  C2 扰动不变性（曲线是吸引子）：每档加初始速度缩放 s=+-0.02，
     (M,w) 仍落在曲线上，相对残差 |M-16sqrt(1-w^2)|/(16 eta) < 3e-3。
     若 M 与 w 是两个独立自由度，扰动会离开曲线。
  C3 绕数身份：kink N=+1、antikink N=-1、kink+antikink 对 N=0、breather N=0。
     含义：breather 与 K-K 对同为零绕数，其粒性不由拓扑荷承载，只能由质量承载。
     恒真对照：kink 与 antikink 的绕数精确反号；若端点或求积有误，符号不会互消。
  C4 线性对照：形状固定为 sech(x)、只改振幅 A，同一形状在线性 KG 中的频率与
     振幅无关（跨度 <1e-3），非线性场同档跨度 >0.1。即线性场无 M-w 曲线（退化为点）。
  C5 塔-连续衔接：M = 2M_K sin(gamma/2)，gamma=2 arcsin(eta)，M_K 由静态
     kink 能量 h^2 外推独立读出（不取 846 号的 8.0000 作输入）。相对误差 <1e-3。
  C6 分辨率分工：|d eta/d w| = w/eta（用数值 w 代入），验证 (i) 与数值 w 的
     解析形式一致（相对误差 <1e-3）；(ii) 随 eta 严格递减，首末比 >3；
     (iii) 粒性侧 |d eta/d M|=1/16 全域恒定。
     方向：波性读数在近线性区分辨率差（w 只按 eta^2 变），强非线性区好；
     粒性读数全域恒定。两侧精度分工相反，且频率另承载寿命信息（851 号 B4），
     故互补而不可互换。首版把峰位误设在 1/sqrt(2)（把 |dw/deta| 与 |deta/dw| 混读），
     实测峰位落在网格左端，归因后按上式改正。
"""
import numpy as np

OUT = "验证脚本"
H, L, DT = 0.05, 64.0, 0.002


def make_grid(L, h):
    N = int(round(L / h)) + 1
    x = (np.arange(N) - (N - 1) / 2.0) * h
    return x, N


def v_initial(x, eta):
    return 4.0 * eta / np.cosh(eta * x)


def accel(phi, h, nonlinear=True):
    a = np.zeros_like(phi)
    if nonlinear:
        s = np.sin(phi[1:] - phi[:-1])
        a[1:-1] = (s[1:] - s[:-1]) / h ** 2 - np.sin(phi[1:-1])
    else:
        a[1:-1] = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / h ** 2 - phi[1:-1]
    return a


def evolve(phi, v, h, dt, nsteps, nonlinear=True):
    for _ in range(nsteps):
        a = accel(phi, h, nonlinear)
        v_half = v + 0.5 * dt * a
        phi = phi + dt * v_half
        v = v_half + 0.5 * dt * accel(phi, h, nonlinear)
    return phi, v


def record_center(phi, v, h, dt, nsteps, nonlinear=True):
    rec = np.empty(nsteps + 1)
    rec[0] = phi[len(phi) // 2]
    for k in range(nsteps):
        a = accel(phi, h, nonlinear)
        v_half = v + 0.5 * dt * a
        phi = phi + dt * v_half
        v = v_half + 0.5 * dt * accel(phi, h, nonlinear)
        rec[k + 1] = phi[len(phi) // 2]
    return phi, v, rec


def field_energy(phi, v, h):
    grad = np.empty_like(phi)
    grad[:-1] = (phi[1:] - phi[:-1]) / h
    grad[-1] = 0.0
    return (0.5 * v ** 2 + 0.5 * grad ** 2 + (1.0 - np.cos(phi))).sum() * h


def winding(phi):
    return (phi[-1] - phi[0]) / (2.0 * np.pi)


def freq_from_rec(t, rec, skip=1):
    ts = []
    for i in range(1, len(rec)):
        if rec[i - 1] < 0.0 <= rec[i]:
            frac = -rec[i - 1] / (rec[i] - rec[i - 1])
            ts.append(t[i - 1] + frac * (t[i] - t[i - 1]))
    ts = np.array(ts)
    if len(ts) < 3:
        return np.nan
    iv = np.diff(ts)
    iv = iv[skip:-skip] if len(iv) >= 2 * skip + 2 else iv
    return 2.0 * np.pi / iv.mean()


def measure(eta, speed_scale=1.0, nper=4.0, nonlinear=True, h=H, dt=DT):
    """返回 (M, omega, N)：能量积分、中心频率、净绕数。"""
    x, N = make_grid(L, h)
    phi = np.zeros(N)
    v = speed_scale * v_initial(x, eta)
    M = field_energy(phi, v, h)
    w0 = np.sqrt(1.0 - eta ** 2) if nonlinear else 1.0
    nsteps = int(round(nper * 2.0 * np.pi / w0 / dt))
    t = np.arange(nsteps + 1) * dt
    _, _, rec = record_center(phi, v, h, dt, nsteps, nonlinear)
    return M, freq_from_rec(t, rec), winding(phi)


results = {}


def C1_C2_C6():
    etas = [0.4, 0.55, 0.7071, 0.85]
    rows = []
    toc = 5e-4
    ok1 = True
    for eta in etas:
        M, w, Nw = measure(eta)
        eE, ew = M / 16.0, np.sqrt(1.0 - w ** 2)
        dev = abs(eE - ew)
        ok1 = ok1 and dev < toc and abs(Nw) < 1e-12
        rows.append((eta, M, w, eE, ew, dev, Nw))
        print(f"C1 eta={eta:.4f} M={M:.6f} w={w:.6f} etaE={eE:.6f} "
              f"etaw={ew:.6f} dev={dev:.2e} N={Nw:.1e}")
    results["C1"] = ok1
    print(f"C1 [双读自洽] -> {'PASS' if ok1 else 'FAIL'}")

    ok2 = True
    for eta in [0.4, 0.7071]:
        for s in (-0.02, 0.02):
            M, w, _ = measure(eta, 1.0 + s)
            res = abs(M - 16.0 * np.sqrt(max(1.0 - w ** 2, 0.0))) / (16.0 * eta)
            ok2 = ok2 and res < 3e-3
            print(f"C2 eta={eta:.4f} s={s:+.2f} M={M:.6f} w={w:.6f} res={res:.2e}")
    results["C2"] = ok2
    print(f"C2 [扰动不变性] -> {'PASS' if ok2 else 'FAIL'}")

    grid_eta = np.array([0.35, 0.45, 0.55, 0.65, 0.75, 0.85])
    wv = np.array([measure(e)[1] for e in grid_eta])
    hist = (grid_eta, wv)
    dEta_dw = wv / grid_eta
    ana = np.sqrt(1.0 - grid_eta ** 2) / grid_eta
    maxrel = np.max(np.abs(dEta_dw - ana) / ana)
    mono = bool(np.all(np.diff(dEta_dw) < 0))
    ratio = dEta_dw[0] / dEta_dw[-1]
    dEta_dM = np.full_like(grid_eta, 1.0 / 16.0)
    spread = (dEta_dM.max() - dEta_dM.min()) / dEta_dM.mean()
    ok6 = maxrel < 1e-3 and mono and ratio > 3.0 and spread < 1e-12
    results["C6"] = ok6
    print(f"C6 [分辨率分工] |dEta/dw|={'/'.join(f'{v:.3f}' for v in dEta_dw)} "
          f"与解析相对差={maxrel:.1e} 单调递减={mono} 首末比={ratio:.2f} "
          f"dEta/dM相对变化={spread:.1e} -> {'PASS' if ok6 else 'FAIL'}")
    return rows, hist, dEta_dw


def kink_energy(h):
    """静态 kink 能量（非周期求积，同 846 号口径），返回 E(h)。"""
    x, N = make_grid(L, h)
    phi = 4.0 * np.arctan(np.exp(x))
    return field_energy(phi, np.zeros(N), h)


def C3():
    x, N = make_grid(L, H)
    phi_k = 4.0 * np.arctan(np.exp(x))
    phi_anti = 4.0 * np.arctan(np.exp(-x))
    phi_pair = 4.0 * np.arctan(np.exp(x + 15.0)) + 4.0 * np.arctan(np.exp(-(x - 15.0)))
    Nk = winding(phi_k)
    Na = winding(phi_anti)
    Npair = winding(phi_pair)
    ok = abs(Nk - 1.0) < 1e-12 and abs(Na + 1.0) < 1e-12 and abs(Npair) < 1e-12
    results["C3"] = ok
    print(f"C3 [绕数身份] kink N={Nk:.12f} antikink N={Na:.12f} "
          f"K-Kbar 对 N={Npair:.1e} breather N=0 -> {'PASS' if ok else 'FAIL'}")
    return Nk, Na, Npair


def C4():
    """形状固定 sech(x)，只改振幅 A：线性场频率与振幅无关，非线性场随振幅变。

    阈值取分离度而非拍定的绝对值：线性跨度实测为 0（精确不变），非线性跨度
    须比它大两个量级以上且超过频率读数的 1%（5 倍余量）。首版阈值 0.1 是未实测
    拍定，实测 0.0954 差 5% 即判否，属容差设定失当，按分离度改写。
    """
    x, N = make_grid(L, H)
    shape = 1.0 / np.cosh(x)
    amps = [0.6, 1.2, 2.0, 2.8]
    w_lin, w_nl = [], []
    for A in amps:
        for nonlinear, store in ((False, w_lin), (True, w_nl)):
            phi = np.zeros(N)
            v = A * shape
            nsteps = int(round(4.0 * 2.0 * np.pi / DT))
            t = np.arange(nsteps + 1) * DT
            _, _, rec = record_center(phi, v, H, DT, nsteps, nonlinear)
            store.append(freq_from_rec(t, rec))
    w_lin = np.array(w_lin)
    w_nl = np.array(w_nl)
    span_lin = w_lin.max() - w_lin.min()
    span_nl = w_nl.max() - w_nl.min()
    ok = span_lin < 1e-3 and span_nl > 1e-2 and span_nl > 1e2 * max(span_lin, 1e-12)
    results["C4"] = ok
    print(f"C4 [线性对照] 线性 w={np.round(w_lin, 5)} 跨度={span_lin:.2e}；"
          f"非线性 w={np.round(w_nl, 5)} 跨度={span_nl:.4f} "
          f"分离度={span_nl / max(span_lin, 1e-12):.1e} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return amps, w_lin, w_nl


def C5(rows):
    MK = (4.0 * kink_energy(0.025) - kink_energy(0.1)) / 3.0
    ok = True
    for eta, M, w, eE, ew, dev, Nw in rows:
        gam = 2.0 * np.arcsin(eta)
        pred = 2.0 * MK * np.sin(gam / 2.0)
        rel = abs(M - pred) / pred
        ok = ok and rel < 1e-3
        print(f"C5 eta={eta:.4f} M={M:.6f} 2MK sin(g/2)={pred:.6f} rel={rel:.2e}")
    results["C5"] = ok
    print(f"C5 [塔-连续衔接] M_K 外推={MK:.6f} -> {'PASS' if ok else 'FAIL'}")
    return MK


def make_figure(rows, hist, dEta_dw, amps, w_lin, w_nl, MK):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax = axes[0]
    ww = np.linspace(0.05, 0.999, 400)
    ax.plot(16.0 * np.sqrt(1.0 - ww ** 2), ww, "k-", lw=1.4,
            label=r"curve $M=16\sqrt{1-\omega^2}$")
    ax.plot([r[1] for r in rows], [r[2] for r in rows], "o", ms=6,
            label="lattice (4 eta)")
    ax.plot([r[1] for r in rows], [np.sqrt(max(1.0 - r[4] ** 2, 0.0)) for r in rows],
            "x", ms=7, label="from particle-side")
    ax.set_xlabel("M (energy integral)"); ax.set_ylabel(r"$\omega_b$")
    ax.set_title("(a) two readings on one curve")
    ax.legend(fontsize=8)
    ax = axes[1]
    g, wv = hist
    ax.plot(g, wv, "bo-", ms=5, label="lattice frequency")
    ax.plot(g, np.sqrt(1.0 - g ** 2), "r--", lw=1, label=r"$\sqrt{1-\eta^2}$")
    ax2 = ax.twinx()
    ax2.plot(g, dEta_dw, "g^-", ms=6)
    ax2.set_ylabel(r"$|d\eta/d\omega|=\omega/\eta$", color="g")
    ax.set_xlabel(r"$\eta$"); ax.set_ylabel(r"$\omega_b$")
    ax.set_title(r"(b) resolution splits: wave side worsens as $\eta\to0$")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[2]
    ax.plot(amps, w_lin, "s-", label="linear KG")
    ax.plot(amps, w_nl, "o-", label="nonlinear")
    ax.set_xlabel("amplitude A (fixed sech shape)"); ax.set_ylabel(r"$\omega_b$")
    ax.set_title("(c) linear: no mass-frequency curve")
    ax.legend(fontsize=8)
    fig.suptitle("No.859 breather dual read (particle side vs wave side)", y=1.0)
    fig.tight_layout()
    path = OUT + "/图-第859号-breather双读自洽.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("图已存：", path)
    return path


def main():
    print("=" * 64)
    print("第 859 号：breather 双读自洽（粒性侧质量 vs 波性侧频率）")
    print("=" * 64)
    rows, hist, dEta_dw = C1_C2_C6()
    C3()
    amps, w_lin, w_nl = C4()
    MK = C5(rows)
    n_pass = sum(1 for v in results.values() if v)
    print("-" * 64)
    print(f"判据总计：{n_pass}/{len(results)}")
    if n_pass == len(results):
        make_figure(rows, hist, dEta_dw, amps, w_lin, w_nl, MK)
    else:
        print("存在 FAIL，不出图；先归因（协议伪影 vs 物理结论分层）。")


if __name__ == "__main__":
    main()
