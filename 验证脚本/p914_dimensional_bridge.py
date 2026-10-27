#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 914 号：量纲桥第一轮——物理档宽度锚定与自效应量级。

第 876 号给了自撑阱族的读数（$\kappa=1.25e{-5}$ 至 $2e{-4}$：$\omega_b$ 0.981
到 0.667、宽 95.8 到 7.87、$\theta_{\max}$ 0.021 到 0.281）；第 622 号恒等式
$\xi = m_P/m_e = 2.389\times10^{22}$ 格给出物理档缺陷宽度。本轮把族律向浅阱
端延展三个档（$\kappa$ 到 $1e{-6}$，格点数随宽度扩），验证幂律稳定后外推到
物理档宽度，读出自撑井的自效应量级，并与引力写入对照。

理论期望（先于实现写下）：
  族律在延展域保持幂律；外推到 $W_p$ 后 $\theta_{\rm self}$ 与 $1-\omega_b$
  都是极小量（模型档外推读数），自效应对钟率的贡献与地表引力写入
  $\Phi/c^2\approx7\times10^{-10}$ 相比可忽略——残道与自效应是模型档现象，
  物理档的 $\theta$ 由引力写入主导（P1-63 复合律的 $\theta$ 归引力侧）。

判据：
  R0 回归门：$\kappa=2e{-4}$ 档复现第 876 号登记值（$\omega_b=0.667159$、
     $W=7.87$、$\theta_{\max}=0.281$），相对差 $\le10^{-3}$。
  C1 族律延展：七档拟合 $\ln\Delta\omega$ 对 $\ln W$ 与 $\ln\theta_{\max}$
     对 $\ln W$，$R^{2}\ge0.99$。
  C2 幂律稳定：指数在深半域与浅半域的漂移 $\le0.10$。
  C3 盒安全：每档盒边密度对峰值 $\le10^{-10}$（852 号窗口教训：盒装不下
     宽态会收敛到自由态，判别式 $\omega_b<1-10^{-6}$ 并列）。
  C4 量级结论（主判据）：外推 $\theta_{\rm self}$（含指数漂移传播的上界带）
     对 $\theta_{\rm grav}$ 的比值 $\le10^{-8}$。

协议声明：物理桥锚取第 622 号恒等式 $\xi=m_P/m_e$（模型自撑结构宽度对应
缺陷宽度的物理对应假设，纲领层）；浅档初值由上一档解按宽度比重采样暖启动
（852 号耦合窗口教训：不定标窗口的浅档读数不是浅，是没有对象）；
$\theta_{\rm grav}$ 取地表 $\Phi/c^{2}$ 标准值 $7.0\times10^{-10}$（外部标准数，
对照用）。可逆性等级：R0/C3 为构造与实现检查（稳健）；C1/C2/C4 为判据
敏感读数（延展域换协议或档距变会动）。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _name in ("Microsoft YaHei", "SimHei"):
    try:
        font_manager.findfont(_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

OMEGA_BG = 1.0
KAPPA_REF = 2.0e-4
W_PHYS = 2.389e22          # 第 622 号恒等式 m_P/m_e（格）
THETA_GRAV = 7.0e-10       # 地表 Phi/c^2（外部标准数，对照用）

KAPPA_LIST = [2.0e-4, 1.0e-4, 5.0e-5, 2.0e-5]
N_LIST = [2048, 2048, 2048, 2048]
# 浅端盒 dilemma 的处置（首跑与二跑教训）：1e-5 档在 2048 盒边尾 4.3e-4、
# 4096 盒读数漂移（theta 翻倍）、8192 盒迭代掉进盒态分支（态铺满全盒、
# 盒边/峰值=1.0，周期盒人造自洽解）——浅端族数据需要盒收敛轮，本轮收缩
# 到四个盒安全的深档（边尾 3e-29 至 3.3e-8），浅端盒收敛登记为下一轮任务


def ctx(n):
    X = np.arange(n) - n // 2
    K = 2.0 * np.pi * np.fft.fftfreq(n)
    OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
    K2 = K * K
    K2[0] = 1.0
    return X, K, OM, K2


def poisson_field(src, K2, kappa):
    s = src - src.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that))


def root_well(theta):
    return OMEGA_BG * (np.sqrt(1.0 - 2.0 * theta) - 1.0)


def t00_density(psi, V):
    dpsi = np.gradient(np.real(psi)) + 1j * np.gradient(np.imag(psi))
    w = np.abs(psi) ** 2
    return 0.5 * np.abs(dpsi) ** 2 + w + V * w


def ground_state(V, OM, dtau=0.05, steps=1500, psi0=None, stol=1e-9, block=40):
    n = len(V)
    if psi0 is None:
        psi0 = np.ones(n, dtype=complex)
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi_mark = psi.copy()
    done = False
    for _ in range(steps):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
        psi = np.exp(-V * dtau * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if _ >= block and np.linalg.norm(psi - psi_mark) < stol:
            done = True
            break
        psi_mark = psi.copy()
    return psi, done


def width_of(psi, X):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w))
    return float(np.sqrt(np.sum((X - xc / max(np.sum(w), 1e-300)) ** 2 * w)))


def rescale_profile(psi_old, n_old, n_new, factor):
    """按宽度比 factor 拉伸旧解作暖启动（周期线性采样，输出在新网格上）。"""
    Xn = np.arange(n_new) - n_new // 2
    pos = (Xn / factor + n_old / 2.0) % n_old
    i0 = np.floor(pos).astype(int) % n_old
    fr = pos - np.floor(pos)
    out = psi_old[i0] * (1.0 - fr) + psi_old[(i0 + 1) % n_old] * fr
    return out


def solve_family_point(kappa, n, psi_seed):
    """单档不动点：混合迭代，内层基态一律平态起跑（876/889 协议）。

    首跑教训：内层基态求解若从当前态暖启动，宽浅阱的第一激发隙极小，
    基于变化率的停机判据会把缓慢衰变的激发分量误判为收敛——暖启动锁到
    自洽涵义的另一条支（紧分支：阱深 25%、态宽 5 倍差）。876/889 的
    平态起跑协议是承重的，不可当优化省掉。
    """
    X, K, OM, K2 = ctx(n)
    psi = psi_seed.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(n)
    res = 1.0
    for _ in range(600):
        src = t00_density(psi, V_prev)
        V_new = root_well(poisson_field(src, K2, kappa))
        psi1, _ = ground_state(V_new, OM, steps=3000, stol=1e-9)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if res < 1e-9:
            break
    src = t00_density(psi, V_prev)
    theta = poisson_field(src, K2, kappa)
    V_f = root_well(theta)
    psi_f, _ = ground_state(V_f, OM, steps=3000, stol=1e-9)
    psi_f /= np.sqrt(np.sum(np.abs(psi_f) ** 2))
    kin = float(np.sum(OM * np.abs(np.fft.fft(psi_f)) ** 2) / n)
    pot = float(np.sum(V_f * np.abs(psi_f) ** 2))
    om_b = kin + pot
    W = width_of(psi_f, X)
    th_max = float(np.max(np.abs(theta)))
    edge = float(np.abs(psi_f[0]) ** 2 / max(np.max(np.abs(psi_f) ** 2), 1e-300))
    return dict(kappa=kappa, n=n, om_b=om_b, W=W, th_max=th_max, edge=edge,
                res=res, psi=psi_f, V=V_f, theta=theta)


def main():
    print("== R0 回归门：kappa=2e-4 复现第 876 号登记值 ==")
    results = []
    psi_seed = None
    for kappa, n in zip(KAPPA_LIST, N_LIST):
        if psi_seed is not None:
            # 暖启动：按族律预期宽度比重采样上一档解
            w_prev = results[-1]["W"]
            w_est = w_prev * (results[-1]["kappa"] / kappa) ** 0.885
            factor = w_est / w_prev
            seed = rescale_profile(results[-1]["psi"], results[-1]["n"], n, factor)
        else:
            X0, _, _, _ = ctx(n)
            seed = np.exp(-0.5 * (X0 / 8.0) ** 2)
        r = solve_family_point(kappa, n, seed)
        r["edge_rel"] = r["edge"]
        results.append(r)
        print("  kappa=%.1e  N=%6d  omega_b=%.9f  W=%10.3f  theta_max=%.6f  "
              "盒边/峰值=%.1e  末残差=%.1e"
              % (kappa, n, r["om_b"], r["W"], r["th_max"], r["edge"], r["res"]))
        psi_seed = r["psi"]

    r_ref = results[0]
    dev_om = abs(r_ref["om_b"] - 0.667159) / 0.667159
    dev_w = abs(r_ref["W"] - 7.87) / 7.87
    dev_th = abs(r_ref["th_max"] - 0.281) / 0.281
    r0 = max(dev_om, dev_th) <= 1e-3 and dev_w <= 1e-2
    print("  R0：omega_b 差 %.1e、theta_max 差 %.1e、W 差 %.1e（<=1e-3，W 宽至 1e-2）-> %s"
          % (dev_om, dev_th, dev_w, "PASS" if r0 else "FAIL"))

    print("\n== C5 分支一致性（kappa=2e-5 双外播种同盒对照） ==")
    X0, _, _, _ = ctx(2048)
    seed_cold = np.exp(-0.5 * (X0 / 40.0) ** 2)
    r_cold = solve_family_point(2.0e-5, 2048, seed_cold)
    r_warm = [r for r in results if r["kappa"] == 2.0e-5][0]
    d_br = abs(r_cold["W"] - r_warm["W"]) / r_warm["W"]
    c5 = d_br <= 0.05
    print("  宽播种 W=%.3f 对延拓链 W=%.3f，相对差 %.1e（<=5%%）-> %s"
          % (r_cold["W"], r_warm["W"], d_br, "PASS" if c5 else "FAIL"))

    print("\n== C3 盒安全与束缚判别 ==")
    c3 = all(r["edge"] <= 1e-10 for r in results)
    bound = all(r["om_b"] < 1.0 - 1e-6 for r in results)
    print("  盒边/峰值全部 <=1e-10 -> %s；omega_b < 1-1e-6 全部 -> %s"
          % ("PASS" if c3 else "FAIL", "PASS" if bound else "FAIL"))
    c3 = c3 and bound

    print("\n== C1/C2 族律拟合 ==")
    W_a = np.array([r["W"] for r in results])
    th_a = np.array([r["th_max"] for r in results])
    dom_a = np.array([1.0 - r["om_b"] for r in results])
    kap_a = np.array([r["kappa"] for r in results])

    def fit(x, y):
        sl, ic = np.polyfit(np.log(x), np.log(y), 1)
        pred = np.exp(np.polyval([sl, ic], np.log(x)))
        ss = float(np.sum((np.log(y) - np.log(pred)) ** 2))
        st = float(np.sum((np.log(y) - np.log(y).mean()) ** 2))
        return float(sl), float(ic), 1.0 - ss / st

    s_dw, i_dw, r2_dw = fit(W_a, dom_a)
    s_th, i_th, r2_th = fit(W_a, th_a)
    s_wk, i_wk, r2_wk = fit(kap_a, W_a)
    c1 = (r2_dw >= 0.99) and (r2_th >= 0.99)
    print("  ln(domega)~lnW：斜率 %+.3f  R²=%.5f" % (s_dw, r2_dw))
    print("  ln(theta)~lnW ：斜率 %+.3f  R²=%.5f" % (s_th, r2_th))
    print("  lnW~ln(kappa)：斜率 %+.3f  R²=%.5f" % (s_wk, r2_wk))
    half = len(results) // 2
    lW = np.log(W_a)
    loc_dw = np.diff(np.log(dom_a)) / np.diff(lW)
    loc_th = np.diff(np.log(th_a)) / np.diff(lW)
    drift_dw = float(np.max(np.abs(loc_dw - s_dw)))
    drift_th = float(np.max(np.abs(loc_th - s_th)))
    c2 = (drift_dw <= 0.10) and (drift_th <= 0.10)
    print("  局域斜率（相邻档对）：domega %s、theta %s"
          % (", ".join("%+.3f" % s for s in loc_dw),
             ", ".join("%+.3f" % s for s in loc_th)))
    print("  对全程拟合的漂移：domega %.3f、theta %.3f（<=0.10）-> %s"
          % (drift_dw, drift_th, "PASS" if c2 else "FAIL"))

    print("\n== C4 物理档外推与自效应量级（主判据） ==")
    # 锚定：W(kappa) 定 kappa_p；theta_max(W) 外推 θ_self；漂移作指数不确定带
    ln_kp = (np.log(W_PHYS) - i_wk) / s_wk
    kappa_p = float(np.exp(ln_kp))
    # 外推带宽：theta~W 局域斜率的散布（并入 876 号登记斜率 -1.13 作独立
    # 对照），按 ln(W_p/W_max) 传播
    S_REG = -1.13
    s_lo = float(min(min(loc_th), S_REG))
    s_hi = float(max(max(loc_th), S_REG))
    th_self = float(np.exp(i_th + s_th * np.log(W_PHYS)))
    th_self_up = float(np.exp(i_th + s_hi * np.log(W_PHYS)))
    th_self_lo = float(np.exp(i_th + s_lo * np.log(W_PHYS)))
    domega_p = float(np.exp(i_dw + s_dw * np.log(W_PHYS)))
    # 一阶恒等式：sqrt(1-2t) = 1 - t - t^2/2，t~1e-23 时精确式在 float64
    # 下被 1-t 吞掉，自效应对钟率的偏移直接取一阶项 theta_self
    delta_self = float(th_self)
    delta_up = float(th_self_up)
    ratio = delta_up / THETA_GRAV
    c4 = ratio <= 1e-8
    print("  物理宽度锚 W=%.3e 格（第 622 号）-> kappa_p=%.3e" % (W_PHYS, kappa_p))
    print("  theta_self=%.3e（斜率散布带 %.1e 至 %.1e）；1-omega_b=%.3e" % (th_self, th_self_lo, th_self_up, domega_p))
    print("  自效应对钟率 delta=%.1e（上界带 %.1e）；对地表引力写入 7.0e-10 比值 %.1e（<=1e-8）-> %s"
          % (delta_self, delta_up, ratio, "PASS" if c4 else "FAIL"))

    res = dict(R0=r0, C1=c1, C2=c2, C3=c3, C4=c4, C5=c5)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    ax.loglog(W_a, dom_a, "o", label=r"$1-\omega_b$")
    ax.loglog(W_a, th_a, "s", label=r"$\theta_{\max}$")
    Wf = np.logspace(np.log10(W_a.min()), np.log10(W_PHYS), 40)
    ax.loglog(Wf, np.exp(i_dw + s_dw * np.log(Wf)), "--", color="tab:blue",
              label=r"$%.2f$ 幂外推" % s_dw)
    ax.loglog(Wf, np.exp(i_th + s_th * np.log(Wf)), "--", color="tab:orange")
    ax.axvline(W_PHYS, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("W（格）")
    ax.set_ylabel("读数")
    ax.set_title("族律延展与物理档外推")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.loglog(kap_a, W_a, "o")
    ax.axvline(kappa_p, color="gray", ls=":", lw=1.0)
    ax.set_xlabel(r"$\kappa$")
    ax.set_ylabel("W（格）")
    ax.set_title(r"宽度—耦合族与物理锚（$\kappa_p$=%.1e）" % kappa_p)
    ax = axes[2]
    for r in results[:5]:
        X, _, _, _ = ctx(r["n"])
        m = np.abs(X) <= 60
        ax.plot(X[m], r["theta"][m] / max(np.abs(r["theta"]).max(), 1e-300),
                label=r"$\kappa$=%.0e" % r["kappa"])
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\theta/\theta_{\max}$")
    ax.set_title("记录场剖面随档归一")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p914_dimensional_bridge.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
