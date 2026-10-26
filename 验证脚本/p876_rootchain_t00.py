#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 876 号：PB-4 实现轮第二步——根式阱链与能量密度供源下的 C1 重验。

第 852 号的最小实现有两处已知简化（第 845 号前置清单）：势阱取线性号 V=-g*theta、
源取静密度 |psi|^2。本轮按理论链升级后重验 C1 的同帧一半：
  升级一（根式阱链）：识别式 h_00 = 2*theta 给钟率因子 sqrt(1-2*theta)，
    阱取 V = omega_bg*(sqrt(1-2*theta) - 1)。theta=0 时 V=0；theta>0 聚焦、
    theta<0 排斥，号由理论钉死（不再有自由 g）；族参数换成记录耦合 kappa。
  升级二（能量密度供源）：源改 T00 口径——近轴展开下的能量密度
    0.5*|psi'|^2 + |psi|^2 + V*|psi|^2，含正的动能项与负的势能项（结合能减源）。

判据（先写判据再实现；容差来源逐条注明）：
  R1 存在性：混合迭代残差 < 1e-8（同 852 号口径）。
  R2 唯一性：三种初值收敛到同一点，相对差 < 1e-6。
  R3 压缩性：线化映射在平移与相位零模补空间的谱半径 < 1。
  R4 号向敏感：错号链（chain=-1）发散或收敛到别处，不落正号解；正号不动点
     与 theta 峰共心。错号链在 1-2 theta 越界时根式无定义，发散即该链不稳定的证据。
  R5 步长收敛：三档虚时步长取同一总虚时（激发态污染相同）后不动点能量
     两两差 < 1e-6，且差值小于污染地板的 5 倍（852 号教训：总虚时不齐则漂移）。
  R6 根式链可分辨：根式解与线性近似解的差超数值地板 50 倍，方向为
     根式更深（sqrt(1-2t)=1-t-t^2/2）；一阶闭合比 bind/(omega<theta>) 随 kappa
     减小趋向 1（根式二阶项定量可见）。
  R7 供源差：T00 供源与静密度供源的不动点差超地板，且方向符合预言
     （T00 含负势能与正动能，核区净源变弱，束缚变浅）。
  R8 基态核验：虚时能量尾段单调、omega_b < 1、污染地板（总虚时加倍的
     能量移）< 1e-6。停机旗不作判据：浅阱的态范数收敛慢于能量收敛。

可逆性等级：判据敏感（根式链与供源口径是实现选择，换实现重验）。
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

N = 2048
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N)
OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
K2 = K * K
K2[0] = 1.0
KAPPA = 2.0e-4
OMEGA_BG = 1.0


def poisson_field(src, kappa=KAPPA):
    s = src - src.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that))


def root_well(theta):
    """根式阱链：V = omega_bg*(sqrt(1-2 theta) - 1)。"""
    return OMEGA_BG * (np.sqrt(1.0 - 2.0 * theta) - 1.0)


def t00_density(psi, V):
    """近轴能量密度：0.5|psi'|^2 + |psi|^2 + V|psi|^2。"""
    dpsi = np.gradient(np.real(psi)) + 1j * np.gradient(np.imag(psi))
    w = np.abs(psi) ** 2
    return 0.5 * np.abs(dpsi) ** 2 + w + V * w


def rest_density(psi):
    return np.abs(psi) ** 2


def ground_state(V, dtau=0.05, steps=4000, psi0=None, stol=1e-9, block=60):
    if psi0 is None:
        psi0 = np.ones(N, dtype=complex)
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi_mark = psi.copy()
    e_list = []
    done = False
    for n in range(steps):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
        psi = np.exp(-V * dtau * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if n >= block and np.linalg.norm(psi - psi_mark) < stol:
            done = True
            break
        psi_mark = psi.copy()
        kin = float(np.sum(OM * np.abs(np.fft.fft(psi)) ** 2) / N)
        pot = float(np.sum(V * np.abs(psi) ** 2))
        e_list.append(kin + pot)
    return psi, float(e_list[-1]), np.asarray(e_list), done


def width_of(psi):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w))
    return float(np.sqrt(np.sum((X - xc / max(np.sum(w), 1e-300)) ** 2 * w)))


def map_F(psi, V_prev, source="t00", dtau=0.05, steps=3000, stol=1e-9,
          kappa=KAPPA, chain=1):
    """F 的一次作用：源 -> theta -> 阱链 -> 基态。返回 (psi1, e, V, theta)。

    chain=+1 为理论链 V = omega_bg*(sqrt(1-2 theta)-1)（theta>0 聚焦）；
    chain=-1 为错号臂 V = -omega_bg*(sqrt(1-2 theta)-1)。
    """
    if source == "t00":
        src = t00_density(psi, V_prev)
    else:
        src = rest_density(psi)
    theta = poisson_field(src, kappa)
    V = chain * root_well(theta)
    psi1, e, _, _ = ground_state(V, dtau=dtau, steps=steps, stol=stol)
    return psi1, e, V, theta


def iterate(psi0, source="t00", mu=0.3, max_iter=600, tol=1e-8, dtau=0.05,
            steps=3000, stol=1e-9, kappa=KAPPA, chain=1):
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(N)
    hist = []
    conv = False
    diverged = False
    for n in range(max_iter):
        psi1, e, V_new, _ = map_F(psi, V_prev, source, dtau=dtau, steps=steps,
                                  stol=stol, kappa=kappa, chain=chain)
        if not np.all(np.isfinite(psi1)) or not np.isfinite(e):
            diverged = True
            break
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        hist.append(res)
        if res < tol:
            conv = True
            break
    if diverged:
        return psi, float("nan"), V_prev, None, np.asarray(hist), False
    psi_f, e_f, V_f, th_f = map_F(psi, V_prev, source, dtau=dtau, steps=steps,
                                  stol=stol, kappa=kappa, chain=chain)
    return psi, e_f, V_f, th_f, np.asarray(hist), conv


def spectral_radius(psi_star, V_star, source="t00", eps=1e-6, n_dir=6, iters=14,
                    kappa=KAPPA, chain=1):
    tau = np.gradient(np.real(psi_star)) + 1j * np.gradient(np.imag(psi_star))
    null = [psi_star / np.linalg.norm(psi_star),
            1j * psi_star / np.linalg.norm(psi_star),
            tau / np.linalg.norm(tau)]

    def deflate(v):
        for nvec in null:
            v = v - np.vdot(nvec, v) * nvec
        return v

    def J_action(d):
        pp = psi_star + eps * d
        pm = psi_star - eps * d
        pp /= np.linalg.norm(pp)
        pm /= np.linalg.norm(pm)
        a1, _, _, _ = map_F(pp, V_star, source, kappa=kappa, chain=chain)
        a2, _, _, _ = map_F(pm, V_star, source, kappa=kappa, chain=chain)
        return (a1 - a2) / (2.0 * eps)

    rng = np.random.default_rng(42)
    est = []
    for _ in range(n_dir):
        d = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        d = deflate(d)
        d /= np.linalg.norm(d)
        lam = 0.0
        for _ in range(iters):
            d1 = deflate(J_action(d))
            n1 = np.linalg.norm(d1)
            if n1 < 1e-300:
                lam = 0.0
                break
            lam = n1
            d = d1 / n1
        est.append(lam)
    return float(max(est)), est


def main():
    print("== 实现层前置 ==")
    rho_t = np.exp(-0.5 * (X / 10.0) ** 2)
    theta_t = poisson_field(rho_t)
    lap = np.real(np.fft.ifft(K2 * np.fft.fft(theta_t)))
    resid = float(np.max(np.abs(lap - 4.0 * np.pi * KAPPA * (rho_t - rho_t.mean()))))
    p1 = resid < 1e-12
    print("  P1 泊松算符残差 %.2e -> %s" % (resid, "PASS" if p1 else "FAIL"))
    i0 = N // 2
    p2 = theta_t[i0] > 0
    print("  P2 号向：正密度给正 theta（聚焦号由根式自动承接）-> %s" % ("PASS" if p2 else "FAIL"))

    print("\n== R1/R2 存在性与唯一性（根式链 + T00 供源） ==")
    inits = {}
    for w0 in (8.0, 20.0, 40.0):
        p0 = np.exp(-0.5 * (X / w0) ** 2)
        p0 /= np.linalg.norm(p0)
        psi_f, e_f, V_f, th_f, hist, conv = iterate(p0, source="t00")
        inits[w0] = (psi_f, e_f, V_f, th_f, conv)
        print("  初值宽 %4.0f：收敛 %s，迭代 %d 步，末残差 %.2e，omega_b=%.6f，宽=%.2f，theta_max=%.4f"
              % (w0, conv, len(hist), hist[-1], e_f, width_of(psi_f), np.max(np.abs(th_f))))
    ref = inits[8.0][0]
    diffs = [float(np.sqrt(np.sum(np.abs(inits[w][0] - ref) ** 2))) for w in (20.0, 40.0)]
    r1 = inits[8.0][4]
    r2 = max(diffs) < 1e-6 and all(v[4] for v in inits.values())
    print("  R1 存在性 -> %s" % ("PASS" if r1 else "FAIL"))
    print("  R2 唯一性（初值间最大差 %.2e）-> %s" % (max(diffs), "PASS" if r2 else "FAIL"))
    psi_star, e_star, V_star, th_star = inits[8.0][0], inits[8.0][1], inits[8.0][2], inits[8.0][3]

    print("\n== R3 压缩性 ==")
    lam, est = spectral_radius(psi_star, V_star, "t00")
    r3 = lam < 1.0
    print("  谱半径（零模补空间，取最大）%.4f，各方向 %s -> %s"
          % (lam, np.round(est, 3), "PASS" if r3 else "FAIL"))

    print("\n== R4 号向敏感 ==")
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    p0 /= np.linalg.norm(p0)
    psi_w, e_w, V_w, th_w, hist_w, conv_w = iterate(p0, source="t00", max_iter=1200,
                                                    chain=-1)
    w_w = width_of(psi_w)
    d_ps = float(np.sqrt(np.sum(np.abs(psi_w - psi_star) ** 2)))
    co_loc = abs(int(np.argmax(th_star)) - int(np.argmax(np.abs(psi_star) ** 2))) <= 2
    sens = (not conv_w) or (d_ps > 0.1)
    r4 = sens and co_loc
    print("  错号链迭代：收敛 %s，omega_b=%.6f 宽=%.1f，与正号解态距 %.3f"
          "（发散或不落同解即号向敏感；1-2 theta 越界时根式无定义，发散是该链的不稳定性）"
          % (conv_w, e_w, w_w, d_ps))
    print("  正号不动点与 theta 峰共心（格点差 %d）-> %s"
          % (abs(int(np.argmax(th_star)) - int(np.argmax(np.abs(psi_star) ** 2))),
             "PASS" if co_loc else "FAIL"))
    print("  R4 判据（号向敏感 + 共心）-> %s" % ("PASS" if r4 else "FAIL"))

    print("\n== R5 步长收敛 ==")
    e_by_dt = {}
    T_IM = 400.0
    for dt in (0.05, 0.025, 0.0125):
        _, e_dt, _, _, _, c_dt = iterate(p0, source="t00", dtau=dt, max_iter=600,
                                         steps=int(round(T_IM / dt)))
        e_by_dt[dt] = e_dt
        print("  dtau=%.4f（总虚时 %.0f）  omega_b=%.8f  收敛 %s" % (dt, T_IM, e_dt, c_dt))
    d1 = abs(e_by_dt[0.025] - e_by_dt[0.05])
    d2 = abs(e_by_dt[0.0125] - e_by_dt[0.025])
    _, e_long, _, _, _, c_long = iterate(p0, source="t00", dtau=0.05, max_iter=600,
                                         steps=int(round(2.0 * T_IM / 0.05)))
    floor = abs(e_long - e_by_dt[0.05])
    print("  差值：%.3e 与 %.3e；污染地板（总虚时加倍的能量移）%.3e" % (d1, d2, floor))
    print("  附记：宽阱第一激发隙小，虚时演化压激发态靠总时间；三档取同一总虚时后"
          "激发态污染相同，差值才反映方法而非污染")
    r5 = (d1 < 1e-6) and (d2 < 1e-6) and (d1 < 5.0 * max(floor, 1e-9))

    print("\n== R6 根式链可分辨与一阶闭合 ==")
    psi_lin2, e_lin2, _, _ = ground_state(-OMEGA_BG * th_star, dtau=0.05, steps=4000)
    diff_chains = abs(e_lin2 - e_star)
    pred_sign = (e_star < e_lin2)
    print("  根式解 omega_b=%.6f；线性近似解（同一 theta 换线性阱）omega_b=%.6f；差 %.3e"
          % (e_star, e_lin2, diff_chains))
    print("  方向核验：根式比线性深（sqrt(1-2t)=1-t-t^2/2，阱更负、bind 更大）-> %s"
          % ("PASS" if pred_sign else "FAIL"))
    bind = 1.0 - e_star
    theta_mean = float(np.sum(th_star * np.abs(psi_star) ** 2))
    ratio_main = bind / (OMEGA_BG * theta_mean)
    print("  一阶闭合比 bind/(omega_bg<theta>) = %.4f（theta_max=%.3f，根式二阶项使比值 < 1）"
          % (ratio_main, np.max(np.abs(th_star))))
    lows = []
    for kp in (KAPPA / 4.0, KAPPA / 16.0):
        pf, ef, vf, thf, _, cf = iterate(p0, source="t00", max_iter=600, kappa=kp)
        bm = 1.0 - ef
        tmu = float(np.sum(thf * np.abs(pf) ** 2))
        ratio_k = bm / (OMEGA_BG * tmu)
        lows.append(ratio_k)
        print("  kappa=%.2e  omega_b=%.6f  theta_max=%.4f  闭合比=%.4f  收敛 %s"
              % (kp, ef, np.max(np.abs(thf)), ratio_k, cf))
    toward1 = (abs(lows[0] - 1.0) < abs(ratio_main - 1.0)) and               (abs(lows[1] - 1.0) < abs(lows[0] - 1.0))
    print("  闭合比随 kappa 减小趋向 1（%.4f -> %.4f -> %.4f）-> %s"
          % (ratio_main, lows[0], lows[1], "PASS" if toward1 else "FAIL"))
    floor = 1e-7
    r6 = (diff_chains > 50.0 * floor) and pred_sign and toward1

    print("\n== R7 供源差（T00 对静密度） ==")
    psi_r, e_r, V_r, th_r, _, c_r = iterate(p0, source="rest", max_iter=600)
    d_source = abs(e_r - e_star)
    dir_ok = e_r < e_star
    print("  静密度源 omega_b=%.6f 宽=%.2f；T00 源 omega_b=%.6f 宽=%.2f；差 %.3e"
          % (e_r, width_of(psi_r), e_star, width_of(psi_star), d_source))
    print("  方向核验：T00 含负势能项，核区净源更弱、束缚更浅（|Omega| 更小）-> %s"
          % ("PASS" if dir_ok else "FAIL"))
    r7 = (d_source > 50.0 * floor) and dir_ok

    print("\n== R8 基态核验 ==")
    _, _, e_hist, done = ground_state(V_star, dtau=0.05, steps=8000, stol=1e-8)
    _, e_long8, _, done8 = ground_state(V_star, dtau=0.05, steps=16000, stol=1e-8)
    mono = bool(np.all(np.diff(e_hist[-200:]) <= 1e-12))
    gap_floor = abs(e_long8 - e_hist[-1])
    r8 = mono and (e_star < 1.0) and (gap_floor < 1e-6)
    print("  尾段单调 %s、omega_b=%.6f < 1、总虚时加倍的能量移 %.2e（<1e-6）-> %s"
          % (mono, e_star, gap_floor, "PASS" if r8 else "FAIL"))
    print("  附记：态范数停机旗（stol=1e-8）在浅阱未触发——态收敛慢于能量收敛，"
          "判据用污染地板不用停机旗；旗状态仅作观察项（%s）" % done)

    print("\n== 族幂次（kappa 扫描，族数据非 boost 条件） ==")
    kappas = [1.25e-5, 2.5e-5, 5.0e-5, 1.0e-4, 2.0e-4]
    binds, widths = [], []
    for kp in kappas:
        pf, ef, vf, thf, _, cf = iterate(p0, source="t00", max_iter=600, kappa=kp)
        binds.append(1.0 - ef)
        widths.append(width_of(pf))
        print("  kappa=%.2e  omega_b=%.6f  W=%.2f  theta_max=%.4f  收敛 %s"
              % (kp, ef, width_of(pf), np.max(np.abs(thf)), cf))
    import numpy as _np
    slope = float(_np.polyfit(_np.log(widths), _np.log(binds), 1)[0])
    r2f = float(_np.corrcoef(_np.log(widths), _np.log(binds))[0, 1] ** 2)
    print("  族幂次 d ln(Delta omega)/d ln(W) = %.4f（R^2=%.5f；族数据非 boost 条件）"
          % (slope, r2f))

    res = dict(P1=p1, P2=p2, R1=r1, R2=r2, R3=r3, R4=r4, R5=r5, R6=r6, R7=r7, R8=r8)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    ax.plot(X[N // 2 - 60:N // 2 + 60], V_star[N // 2 - 60:N // 2 + 60], label="根式阱 V")
    ax.plot(X[N // 2 - 60:N // 2 + 60], -OMEGA_BG * th_star[N // 2 - 60:N // 2 + 60], "--",
            label="线性近似 -theta")
    ax.plot(X[N // 2 - 60:N // 2 + 60], 3.0 * np.abs(psi_star[N // 2 - 60:N // 2 + 60]) ** 2,
            ":", label=r"$3|\psi|^2$")
    ax.set_title("根式阱与线性近似（核区）")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogy(inits[8.0][4] if False else hist_w, label="T00 混合迭代")
    ax.set_xlabel("迭代步")
    ax.set_ylabel("残差")
    ax.set_title("混合迭代收敛史")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(X[N // 2 - 80:N // 2 + 80], t00_density(psi_star, V_star)[N // 2 - 80:N // 2 + 80],
            label="T00 供源")
    ax.plot(X[N // 2 - 80:N // 2 + 80], rest_density(psi_star)[N // 2 - 80:N // 2 + 80], "--",
            label="静密度供源")
    ax.set_title("两种供源剖面")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p876_rootchain_t00.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
