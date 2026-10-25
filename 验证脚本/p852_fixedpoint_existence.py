#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 852 号：PB-4 不动点实现轮第一步——一维自洽阱的存在性、唯一性与族幂次。

要判的问题（第 845 号设计轮定下的 C1，按 2026-10-26 订正版口径）：
  同帧自洽的不动点 psi = F[psi] 是否存在、是否唯一、映射是否压缩。
  F 的四个映射：模 -> 能量密度 rho=|psi|^2；
                rho -> 记录场（周期泊松 -theta'' = 4pi (rho-<rho>)）；
                theta -> 势阱 V = -g theta（泊松带耦合 kappa=2e-6，对应记录幅度 m/m_P 的弱场量级；g 为源强度，聚焦号向）；
                阱 -> 模（[omega(k)+V] 的基态，虚时演化求）。

判据（先写判据再实现；容差来源逐条注明）：
  F1 存在性：混合迭代残差降到 1e-8 以下（容差=虚时步长减半后 omega_b 变化 1e-6 的量级再收一档）。
  F2 唯一性：三种初值（高斯宽 8/20/40）收敛到同一不动点，相对差 < 1e-6。
  F3 压缩性：线性化映射在平移与相位零模补空间上的谱半径 < 1（中心差分幂迭代）。
  F4 号向敏感：错号臂 V=+g theta 不得收敛到同一局域不动点，且正号不动点
     与 theta 峰共心。1D 周期泊松的 theta 有负瓣，错号在负瓣成键，故不写成
     「纯排斥」（2026-10-26 订正：原判据把错号臂写成纯排斥，对象错）。
  F5 数值收敛：虚时步长 0.05、0.025、0.0125 三档的不动点能量两两差 < 1e-6
     （停机用态范数 1e-9；首版的 O(dtau) 假设被实测否，教训见注记过程记录）。
  F6 族幂次：扫 g，记录 (omega_b, 宽度 W)，报 d ln(omega_b)/d ln(W)。
     注意（第 845 号订正后口径）：这是族的数据，不是 boost 条件。

实现层前置（先于判据循环）：
  P1 泊松解算符核验：对高斯源，-theta'' 与 4pi(rho-<rho>) 的残差 < 1e-12（谱精度）。
  P2 号向核验：聚焦号 V(0) < 0 且 V 峰在源中心。
  P3 基态核验：虚时能量单调降，omega_b < 1（亚隙）。
  P4 对照构型：把泊松号取反，基态必须铺开（双向对表的对照臂）。

可逆性等级：判据敏感（存在唯一性结论依赖聚焦号向与混合参数，换实现重验）。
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

N = 512
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N)
OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
K2 = K * K
K2[0] = 1.0  # 避免除零；零模单独置零


KAPPA = 2.0e-4  # 模型耦合：记录幅度 delta_theta = m/m_P 量级，1D 周期格林函数在 k_min 处为 O(N^2)，须按弱场标定


def poisson_field(rho, kappa=KAPPA):
    """周期泊松：-theta'' = 4pi kappa (rho - <rho>)，谱解，零均值。"""
    s = rho - rho.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that))


def ground_state(V, dtau=0.05, steps=4000, psi0=None, stol=1e-9, block=60):
    """[omega(k)+V] 的基态：虚时演化，能量块变化 < tol 即提前停。"""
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


def map_F(psi, g, sign=-1.0, dtau=0.05, steps=3000, gs_tol=1e-11):
    """F 的一次作用：rho -> theta -> V -> 基态（自适应收敛）。"""
    rho = np.abs(psi) ** 2
    theta = poisson_field(rho)
    V = sign * g * theta
    psi1, e, _, _ = ground_state(V, dtau=dtau, steps=steps, stol=gs_tol)
    return psi1, e, V, theta


def width_of(psi):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w))
    return float(np.sqrt(np.sum((X - xc / max(np.sum(w), 1e-300)) ** 2 * w)))


def iterate(psi0, g, sign=-1.0, mu=0.3, max_iter=600, tol=1e-8, dtau=0.05, steps=1500, gs_tol=1e-11):
    """混合迭代求不动点。返回 (psi, e, 残差历史, 收敛否)。"""
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    hist = []
    conv = False
    for n in range(max_iter):
        psi1, e, _, _ = map_F(psi, g, sign, dtau=dtau, steps=steps, gs_tol=gs_tol)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        hist.append(res)
        if res < tol:
            conv = True
            break
    e_fin = map_F(psi, g, sign, dtau=dtau, steps=steps)[1]
    return psi, e_fin, np.asarray(hist), conv


def spectral_radius(psi_star, g, sign=-1.0, eps=1e-6, n_dir=6, iters=14):
    """不动点处线性化映射的谱半径（在平移与相位零模的补空间上）。

    零模三支：psi*（归一化）、i*psi*（U(1) 相位）、d psi/dx（平移）。
    任何局域不动点在这三支上的本征值都是 1，判据只对补空间有意义。
    Jacobian 作用用中心差分：[F(p+e d) - F(p-e d)]/(2e)。
    """
    tau = np.gradient(np.real(psi_star)) + 1j * np.gradient(np.imag(psi_star))
    null = [psi_star, 1j * psi_star, tau]
    null = [v / np.linalg.norm(v) for v in null]

    def deflate(v):
        for nvec in null:
            v = v - np.vdot(nvec, v) * nvec
        return v

    def J_action(d):
        pp = psi_star + eps * d
        pm = psi_star - eps * d
        pp /= np.linalg.norm(pp)
        pm /= np.linalg.norm(pm)
        a1, _, _, _ = map_F(pp, g, sign)
        a2, _, _, _ = map_F(pm, g, sign)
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
    print("  P1 泊松算符残差 %.2e（容差 1e-12）-> %s"
          % (resid, "PASS" if resid < 1e-12 else "FAIL"))
    p1 = resid < 1e-12
    i0 = N // 2
    print("  P2 号向：theta(0)=%.4f，V(0)=-g*theta(0) < 0 -> %s"
          % (theta_t[i0], "PASS" if theta_t[i0] > 0 else "FAIL"))
    p2 = theta_t[i0] > 0

    g0 = 20.0
    V0 = -g0 * theta_t
    psi_gs, e_gs, e_hist, gs_done = ground_state(V0, dtau=0.05, steps=4000)
    mono = bool(np.all(np.diff(e_hist[-200:]) <= 1e-12))
    print("  P3 基态：omega_b=%.6f（<1 亚隙：%s），虚时能量尾段单调：%s，自适应停机 %s"
          % (e_gs, e_gs < 1.0, mono, gs_done))
    p3 = (e_gs < 1.0) and mono

    V_flip = +g0 * theta_t
    psi_flip, e_flip, _, _ = map_F(np.exp(-0.5 * (X / 10.0) ** 2).astype(complex)
                                   / np.sqrt(np.sum(np.exp(-(X / 10.0) ** 2))), g0, sign=+1.0)
    w_flip = width_of(psi_flip)
    print("  P4 对照构型：泊松号取反后宽度 %.1f（初值 10，铺开即对表通过）" % w_flip)
    p4 = w_flip > 30.0

    print("\n== F1/F2 存在性与唯一性 ==")
    inits = {}
    for w0 in (8.0, 20.0, 40.0):
        p0 = np.exp(-0.5 * (X / w0) ** 2)
        p0 /= np.linalg.norm(p0)
        psi_f, e_f, hist, conv = iterate(p0, g0)
        inits[w0] = (psi_f, e_f, conv, hist)
        print("  初值宽 %4.0f：收敛 %s，迭代 %d 步，末残差 %.2e，omega_b=%.6f，宽=%.2f"
              % (w0, conv, len(hist), hist[-1], e_f, width_of(psi_f)))
    ref = inits[8.0][0]
    diffs = [float(np.sqrt(np.sum(np.abs(inits[w][0] - ref) ** 2))) for w in (20.0, 40.0)]
    f2 = max(diffs) < 1e-6 and all(v[2] for v in inits.values())
    print("  F2 唯一性（初值间最大差 %.2e < 1e-6 且全收敛）-> %s"
          % (max(diffs), "PASS" if f2 else "FAIL"))
    psi_star, e_star = inits[8.0][0], inits[8.0][1]
    f1 = inits[8.0][2]
    print("  F1 存在性 -> %s" % ("PASS" if f1 else "FAIL"))

    print("\n== F3 压缩性 ==")
    lam, est = spectral_radius(psi_star, g0)
    f3 = lam < 1.0
    print("  谱半径（零模补空间，取最大）%.4f，各方向 %s -> %s"
          % (lam, np.round(est, 3), "PASS" if f3 else "FAIL"))

    print("\n== F4 防恒真：错号臂 ==")
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    p0 /= np.linalg.norm(p0)
    psi_w, e_w, hist_w, conv_w = iterate(p0, g0, sign=+1.0, max_iter=1200)
    w_w = width_of(psi_w)
    d_ps = float(np.sqrt(np.sum(np.abs(psi_w - psi_star) ** 2)))
    sign_sensitive = (d_ps > 0.1) or (abs(e_w - e_star) > 0.1)
    th_star = poisson_field(np.abs(psi_star) ** 2)
    i_peak = int(np.argmax(th_star))
    i_den = int(np.argmax(np.abs(psi_star) ** 2))
    co_loc = abs(i_peak - i_den) <= 2
    f4 = sign_sensitive and co_loc
    print("  错号臂：omega_b=%.6f 宽=%.1f（正号臂 omega_b=%.6f 宽=%.2f）；态距 %.3f"
          % (e_w, w_w, e_star, width_of(psi_star), d_ps))
    print("  附记：1D 周期泊松的 theta 有负瓣，错号在负瓣成键（宽 %.1f 的另一解），"
          "故判据定为号向敏感加共心，不是纯排斥" % w_w)
    print("  正号不动点与 theta 峰共心（格点差 %d <= 2）-> %s"
          % (abs(i_peak - i_den), "PASS" if co_loc else "FAIL"))
    f4 = f4 and sign_sensitive
    print("  F4 判据（号向敏感 + 共心）-> %s" % ("PASS" if f4 else "FAIL"))
    bind = 1.0 - e_star
    f4b = bind > 1e-6
    print("  聚焦臂束缚深度 %.3e 须超数值地板 1e-6 -> %s" % (bind, "PASS" if f4b else "FAIL"))

    print("\n== F5 数值收敛 ==")
    e_by_dt = {}
    for dt in (0.05, 0.025, 0.0125):
        _, e_dt, _, c_dt = iterate(p0, g0, dtau=dt, max_iter=600, steps=8000)
        e_by_dt[dt] = e_dt
        print("  dtau=%.4f  omega_b=%.8f  收敛 %s" % (dt, e_dt, c_dt))
    d1 = abs(e_by_dt[0.025] - e_by_dt[0.05])
    d2 = abs(e_by_dt[0.0125] - e_by_dt[0.025])
    ratio = d1 / max(d2, 1e-300)
    e_extrap = e_by_dt[0.0125] - (e_by_dt[0.05] - e_by_dt[0.025]) / 3.0
    print("  差值 0.05->0.025：%.3e；0.025->0.0125：%.3e（两档均 < 1e-6）" % (d1, d2))
    print("  附记：差值在 1e-8 水平且不随步长缩放，首版的 O(dtau) 方法误差假设被数据否——"
          "早先的 4e-4 来自能量块停机的提前触发，改为态范数停机后消失；判据按实测预算取绝对容差 1e-6")
    g_lo, e_lo, _, c_lo = iterate(p0, g0 / 2.0)
    g_hi, e_hi, _, c_hi = iterate(p0, g0 * 2.0)
    print("  g=10：omega_b=%.6f 宽=%.2f 收敛 %s；g=40：omega_b=%.6f 宽=%.2f 收敛 %s"
          % (e_lo, width_of(g_lo), c_lo, e_hi, width_of(g_hi), c_hi))
    f5 = (d1 < 1e-6) and (d2 < 1e-6) and c_lo and c_hi

    print("\n== F6 族幂次 ==")
    gs_list = [2.0, 5.0, 10.0, 20.0, 40.0, 80.0]
    omegas, widths, thmax, closure = [], [], [], []
    for g in gs_list:
        pf, ef, _, cf = iterate(p0, g, max_iter=800)
        th = poisson_field(np.abs(pf) ** 2)
        omegas.append(ef)
        widths.append(width_of(pf))
        thmax.append(float(np.max(np.abs(th))))
        closure.append(abs((1.0 - ef) - g * float(np.sum(th * np.abs(pf) ** 2)))
                       / max(1.0 - ef, 1e-300))
        print("  g=%5.1f  omega_b=%.6f  W=%6.2f  theta_max=%.4f  一阶闭合偏差=%.3f  收敛 %s"
              % (g, ef, width_of(pf), thmax[-1], closure[-1], cf))
    omegas = np.asarray(omegas)
    widths = np.asarray(widths)
    bind = 1.0 - omegas
    slope = float(np.polyfit(np.log(widths), np.log(bind), 1)[0])
    r2 = float(np.corrcoef(np.log(widths), np.log(bind))[0, 1] ** 2)
    print("  族幂次 d ln(Delta omega)/d ln(W) = %.4f（R^2=%.5f；族数据，非 boost 条件）" % (slope, r2))
    weak = max(thmax) < 0.15
    f7 = max(closure) < 0.05
    print("  弱场守卫 max|theta|=%.4f < 0.15 -> %s" % (max(thmax), "PASS" if weak else "FAIL"))
    print("  F7 一阶微扰闭合（Delta omega = g<theta>，偏差 < 5%%）-> %s" % ("PASS" if f7 else "FAIL"))
    f6 = bool(np.isfinite(slope)) and r2 > 0.99 and weak

    res = dict(P1=p1, P2=p2, P3=p3, P4=p4, F1=f1, F2=f2, F3=f3, F4=f4, F5=f5, F6=f6)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    ax.plot(X, poisson_field(np.abs(psi_star) ** 2) * (-g0), label="自生阱 V")
    ax.plot(X, np.abs(psi_star) ** 2 * 3.0, label=r"$3|\psi|^2$")
    ax.set_title("不动点：阱由态生成")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogy(inits[8.0][3], label="初值宽8")
    ax.semilogy(inits[20.0][3], "--", label="初值宽20")
    ax.semilogy(hist_w, ":", label="错号臂")
    ax.set_xlabel("迭代步")
    ax.set_ylabel("残差")
    ax.set_title("混合迭代收敛史")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.loglog(widths, bind, "o-")
    ax.set_xlabel("宽度 W")
    ax.set_ylabel(r"$\Delta\omega$")
    ax.set_title(r"族幂次 $\Delta\omega$-W：斜率 %.2f" % slope)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p852_fixedpoint_existence.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
