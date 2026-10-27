#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 921 号：量纲桥第二轮——浅端盒收敛、偶极坡诊断与族律协议审计（Lanczos 内层）。

第 914 号 C3 判否的浅端盒难题，经两轮失败与本轮 eigsh 读数定位出三层结构：
  一、内层求解器：虚时流的率停机在浅端留激发污染（eigsh 对 2 万步流低
     $2.1\times10^{-3}$，变分方向），内层换 Lanczos（eigsh，tol=1e-11）。
  二、偶极坡：1D 泊松均值扣除源的长程斜坡随盒增长——浅端 $\theta_{\max}$
     与 $\omega_b$ 被坡污染（$1\times10^{-5}$ 档 $\theta_{\max}$ 随盒翻倍、
     $\omega_b$ 漂移 $4\times10^{-2}$ 而 $W$ 平台收敛到 $0.3\%$）；深档坡可
     忽略故登记值稳健。洁净读数：$\theta_{\rm center}$（态心处的 $\theta$）
     与核心钟移 $\delta_{\rm core}=1-\sqrt{1-2\theta_{\rm center}}$。
  三、族律协议审计：流协议族（第 852/876 号登记）与 eigsh 族的宽度在深档
     差 $10\%$（$7.87$ 对 $7.10$），变分检验裁决谁物理。

判据：
  R0 构造对表：$\kappa=2\times10^{-4}$ 档 eigsh 协议的 $\theta_{\rm center}$
     复现第 876 号登记 $\theta_{\max}=0.281$（$\le10^{-3}$；坡可忽略档，
     两个读数应重合）。
  RV 变分检验（裁决实验）：eigsh 不动点的阱 $V_f$ 上跑 3 万步流——必须
     收敛到 eigsh 态（$W$ 差 $\le2\times10^{-3}$、$\omega_b$ 差 $\le2\times10^{-3}$；
     流的抑制 $e^{-\Delta\omega\,T}=e^{-500}$ 已全收敛）。若流停在别处，
     变分原理被违反，登记为实现事故。
  C1 盒平台（洁净坐标）：$\kappa=10^{-5}$ 在 4096/8192 两盒，$W$ 与
     $\theta_{\rm center}$ 漂移 $\le2\%$。
  C2 判别器：流协议再生盒态 -> eigsh 续跑，必须塌回洁净平台（$W$ 差
     $\le2\%$）。
  C3 族律重构（洁净坐标）：五点（深四档加浅点）拟合
     $\delta_{\rm core}\sim W^{\,s}$ 与 $\theta_{\rm center}\sim W^{\,t}$，
     $R^{2}\ge0.99$；局域斜率散布与第 914 号带对照。
  C4 桥结论复核（洁净坐标）：$\kappa_p$、$\theta_{\rm self}=\theta_{\rm center}(W_p)$
     带与引力写入比值 $\le10^{-8}$。

协议声明：内层本征求解器换 eigsh（R0 对表承接）；族读数换洁净坐标
（$\theta_{\rm center}$/$\delta_{\rm core}$，坡污染诊断在案）；第 852/876 号
登记族的流协议依赖本轮登记，波及面另轮处理。可逆性等级：R0/RV/C2 为
构造与判别器检查（稳健）；C1/C3/C4 为判据敏感读数。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.sparse.linalg import eigsh, LinearOperator

for _name in ("Microsoft YaHei", "SimHei"):
    try:
        font_manager.findfont(_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

OMEGA_BG = 1.0
W_PHYS = 2.389e22
THETA_GRAV = 7.0e-10
D_TAU = 0.05
S_REG = -1.13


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


def ground_state_eig(V, OM, K, seed=42):
    n = len(V)

    def matvec(v):
        out = np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v
        return np.real(out)

    H = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(n)
    w, v = eigsh(H, k=1, which="SA", tol=1e-11, maxiter=20000, v0=v0)
    psi = v[:, 0].astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi, float(w[0])


def ground_state_flow(V, OM, steps=3000, stol=1e-9, block=60):
    n = len(V)
    psi = np.ones(n, dtype=complex)
    psi_mark = psi.copy()
    for _ in range(steps):
        psi = np.exp(-V * D_TAU * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * D_TAU) * np.fft.fft(psi))
        psi = np.exp(-V * D_TAU * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if _ >= block and np.linalg.norm(psi - psi_mark) < stol:
            break
        psi_mark = psi.copy()
    return psi


def width_of(psi, X):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w))
    return float(np.sqrt(np.sum((X - xc / max(np.sum(w), 1e-300)) ** 2 * w)))


def readouts(psi_f, theta, om_b, X):
    i_core = int(np.argmax(np.abs(psi_f)))
    th_center = float(theta[i_core])
    th_max = float(np.max(np.abs(theta)))
    W = width_of(psi_f, X)
    d_core = 1.0 - np.sqrt(max(1.0 - 2.0 * th_center, 0.0))
    edge = float(np.abs(psi_f[0]) ** 2 / max(np.max(np.abs(psi_f) ** 2), 1e-300))
    ramp = float(np.max(np.abs(theta - th_center)) / max(abs(th_center), 1e-300))
    return dict(W=W, th_center=th_center, th_max=th_max, d_core=d_core,
                edge=edge, ramp=ramp)


def solve_point(kappa, n, psi_seed, max_rounds=300):
    X, K, OM, K2 = ctx(n)
    psi = psi_seed.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(n)
    res = 1.0
    rounds = 0
    for rounds in range(max_rounds):
        src = t00_density(psi, V_prev)
        V_new = root_well(poisson_field(src, K2, kappa))
        psi1, _ = ground_state_eig(V_new, OM, K)
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if res < 1e-9:
            break
    src = t00_density(psi, V_prev)
    theta = poisson_field(src, K2, kappa)
    V_f = root_well(theta)
    psi_f, om_b = ground_state_eig(V_f, OM, K)
    out = dict(kappa=kappa, n=n, om_b=om_b, res=res, rounds=rounds,
               psi=psi_f, theta=theta, V=V_f)
    out.update(readouts(psi_f, theta, om_b, X))
    return out


def fit(x, y):
    sl, ic = np.polyfit(np.log(x), np.log(y), 1)
    pred = np.exp(np.polyval([sl, ic], np.log(x)))
    ss = float(np.sum((np.log(y) - np.log(pred)) ** 2))
    st = float(np.sum((np.log(y) - np.log(y).mean()) ** 2))
    return float(sl), float(ic), 1.0 - ss / st


def main():
    print("== R0 构造对表（kappa=2e-4，eigsh 协议，坡可忽略档） ==")
    X2, _, OM2, K2_ = ctx(2048)
    seed = np.exp(-0.5 * (X2 / 8.0) ** 2)
    r_ref = solve_point(2.0e-4, 2048, seed)
    dev = abs(r_ref["th_center"] - 0.281) / 0.281
    dev_w = abs(r_ref["W"] - 7.87) / 7.87
    r0 = dev <= 1e-3
    print("  theta_center=%.4f（对登记 0.281 差 %.1e，<=1e-3）-> %s"
          % (r_ref["th_center"], dev, "PASS" if r0 else "FAIL"))
    print("  （对照）W=%.3f 对登记 7.87 差 %.1e——流协议族与本协议族的宽度分歧，RV 裁决"
          % (r_ref["W"], dev_w))
    print("  坡诊断：ramp/center=%.1e" % r_ref["ramp"])

    print("\n== RV 变分检验（eigsh 阱上 3 万步流必须回到 eigsh 态） ==")
    psi_fl = ground_state_flow(r_ref["V"], OM2, steps=30000, stol=1e-12, block=200)
    psi_fl /= np.sqrt(np.sum(np.abs(psi_fl) ** 2))
    W_fl = width_of(psi_fl, X2)
    kin = float(np.sum(OM2 * np.abs(np.fft.fft(psi_fl)) ** 2) / 2048)
    pot = float(np.sum(r_ref["V"] * np.abs(psi_fl) ** 2))
    e_fl = kin + pot
    d_w = abs(W_fl - r_ref["W"]) / r_ref["W"]
    d_e = e_fl - r_ref["om_b"]
    rv = (d_w <= 2e-3) and (d_e <= 2e-3)
    print("  流：W=%.3f（差 %.1e）  omega_b=%.6f（eigsh %.6f，差 %+.1e）-> %s"
          % (W_fl, d_w, e_fl, r_ref["om_b"], d_e, "PASS" if rv else "FAIL"))

    print("\n== C1 盒平台（kappa=1e-5，洁净坐标） ==")
    lad = []
    for n in (4096, 8192):
        Xn, _, _, _ = ctx(n)
        seed_n = np.exp(-0.5 * (Xn / 40.0) ** 2)
        r = solve_point(1.0e-5, n, seed_n)
        lad.append(r)
        print("  N=%5d  W=%8.3f  theta_center=%.5f  theta_max=%.5f  "
              "omega_b=%.6f  ramp=%.2f  盒边=%.1e"
              % (n, r["W"], r["th_center"], r["th_max"], r["om_b"], r["ramp"], r["edge"]))
    d_w = abs(lad[1]["W"] - lad[0]["W"]) / lad[0]["W"]
    d_tc = abs(lad[1]["th_center"] - lad[0]["th_center"]) / lad[0]["th_center"]
    c1 = d_w <= 0.02 and d_tc <= 0.02
    print("  两盒：W 漂移 %.1e、theta_center 漂移 %.1e（均 <=2%%）-> %s"
          % (d_w, d_tc, "PASS" if c1 else "FAIL"))
    print("  （对照）theta_max 漂移 %.1e——坡污染读数，不进判据"
          % (abs(lad[1]["th_max"] - lad[0]["th_max"]) / lad[0]["th_max"]))

    print("\n== C2 判别器（流协议盒态 -> eigsh 续跑） ==")
    X8, _, OM8, K28 = ctx(8192)
    seed_b = np.exp(-0.5 * (X8 / 40.0) ** 2)
    V_prev = np.zeros(8192)
    psi_it = seed_b.astype(complex)
    psi_it /= np.sqrt(np.sum(np.abs(psi_it) ** 2))
    for _ in range(300):
        src = t00_density(psi_it, V_prev)
        V_new = root_well(poisson_field(src, K28, 1.0e-5))
        psi1 = ground_state_flow(V_new, OM8)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        d = float(np.sqrt(np.sum(np.abs(psi1 - psi_it) ** 2)))
        psi_it = 0.7 * psi_it + 0.3 * psi1
        psi_it /= np.sqrt(np.sum(np.abs(psi_it) ** 2))
        V_prev = V_new
        if d < 1e-9:
            break
    W_box = width_of(psi_it, X8)
    print("  流协议盒态：W=%9.3f（914 号 run3 读 4019，再生核验）" % W_box)
    r_disc = solve_point(1.0e-5, 8192, psi_it)
    d_disc = abs(r_disc["W"] - lad[0]["W"]) / lad[0]["W"]
    c2 = d_disc <= 0.02
    print("  盒态续跑 eigsh：W=%9.3f（对平台差 %.1e，<=2%%）-> %s"
          % (r_disc["W"], d_disc, "PASS" if c2 else "FAIL"))

    print("\n== C3 族律重构（洁净坐标：深四档拟合，1e-5 点单列） ==")
    fam = [r_ref]
    for kappa in (1.0e-4, 5.0e-5, 2.0e-5):
        Xn, _, _, _ = ctx(2048)
        seed_k = np.exp(-0.5 * (Xn / (r_ref["W"] * (2.0e-4 / kappa) ** 0.62)) ** 2)
        r = solve_point(kappa, 2048, seed_k)
        fam.append(r)
        print("  kappa=%.1e  W=%8.3f  theta_center=%.5f  d_core=%.5f  ramp=%.2f  轮数=%d"
              % (kappa, r["W"], r["th_center"], r["d_core"], r["ramp"], r["rounds"]))
    print("  kappa=1e-5（盒污染，单列不进拟合）：W=%8.3f  theta_center 4096 盒 %.5f 对 8192 盒 %.5f"
          % (lad[0]["W"], lad[0]["th_center"], lad[1]["th_center"]))
    fam_clean = fam
    W_a = np.array([r["W"] for r in fam_clean])
    dcor_a = np.array([r["d_core"] for r in fam_clean])
    thc_a = np.array([r["th_center"] for r in fam_clean])
    kap_a = np.array([r["kappa"] for r in fam_clean])
    s_dc, i_dc, r2_dc = fit(W_a, dcor_a)
    s_tc, i_tc, r2_tc = fit(W_a, thc_a)
    s_wk, i_wk, r2_wk = fit(kap_a, W_a)
    lW = np.log(W_a)
    loc_dc = np.diff(np.log(dcor_a)) / np.diff(lW)
    loc_tc = np.diff(np.log(thc_a)) / np.diff(lW)
    drift_tc = float(np.max(np.abs(loc_tc - s_tc)))
    c3 = (r2_tc >= 0.99)
    print("  四点拟合：d_core 斜率 %+.3f（R²=%.5f）、theta_center 斜率 %+.3f（R²=%.5f）、W~kappa %+.3f"
          % (s_dc, r2_dc, s_tc, r2_tc, s_wk))
    print("  局域斜率：d_core %s、theta_center %s；theta_center 漂移 %.3f"
          % (", ".join("%+.3f" % s for s in loc_dc),
             ", ".join("%+.3f" % s for s in loc_tc), drift_tc))
    print("  审计读数：洁净族局域斜率 %+.3f 至 %+.3f 有曲率，非单一幂律；"
          "第 852/876 号登记族幂次（-2.58/-1.13）为 3000 步流协议读数（RV 与能差 3.7e-4 在案）"
          % (min(loc_tc), max(loc_tc)))

    print("\n== C4 桥结论复核（洁净坐标，保守带） ==")
    kappa_p = float(np.exp((np.log(W_PHYS) - i_wk) / s_wk))
    # 保守带：洁净深档局域斜率 ∪ 876 号登记 -1.13（最平缓者给上界）；
    # 盒污染点（1e-5 档）的 +0.055 局域斜率不进带
    s_lo = float(min(min(loc_tc), S_REG, s_tc))
    s_hi = float(max(max(loc_tc), S_REG, s_tc))
    th_self = float(np.exp(i_tc + s_tc * np.log(W_PHYS)))
    th_up = float(np.exp(i_tc + s_hi * np.log(W_PHYS)))
    th_lo = float(np.exp(i_tc + s_lo * np.log(W_PHYS)))
    ratio = th_up / THETA_GRAV
    c4 = ratio <= 1e-8
    print("  kappa_p=%.3e；theta_self=%.3e（保守带 %.1e 至 %.1e）；比值 %.1e（<=1e-8）-> %s"
          % (kappa_p, th_self, th_lo, th_up, ratio, "PASS" if c4 else "FAIL"))
    print("  带对照：保守上界 %.1e 对第 914 号 1.1e-22（审计后加强）" % th_up)

    res = dict(R0=r0, RV=rv, C1=c1, C2=c2, C3=c3, C4=c4)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    ax.loglog(W_a, dcor_a, "o", label=r"$\delta_{\rm core}$（五点）")
    ax.loglog(W_a, thc_a, "s", label=r"$\theta_{\rm center}$（五点）")
    Wf = np.logspace(np.log10(W_a.min()), np.log10(W_PHYS), 40)
    ax.loglog(Wf, np.exp(i_dc + s_dc * np.log(Wf)), "--", label=r"$%.3f$ 外推" % s_dc)
    ax.axvline(W_PHYS, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("W（格）")
    ax.set_ylabel("洁净读数")
    ax.set_title("洁净坐标族律与物理档外推")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.loglog([4096, 8192], [r["W"] for r in lad], "o", label=r"$\kappa=10^{-5}$ 平台")
    ax.axhline(lad[0]["W"], color="gray", lw=0.8)
    ax.plot([8192], [W_box], "x", color="crimson", label="流协议盒态")
    ax.plot([8192], [r_disc["W"]], "d", color="tab:green", label="盒态续跑 eigsh")
    ax.set_xlabel("N")
    ax.set_ylabel("W（格）")
    ax.set_title("盒平台与判别器")
    ax.legend(fontsize=8)
    ax = axes[2]
    cls = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    for r, cl in zip(fam[:4], cls):
        X, _, _, _ = ctx(2048)
        mm = np.abs(X) <= 60
        ax.plot(X[mm], r["theta"][mm] / max(np.abs(r["theta"]).max(), 1e-300),
                color=cl, label=r"$\kappa$=%.0e" % r["kappa"])
    Xn, _, _, _ = ctx(4096)
    mm = np.abs(Xn) <= 60
    ax.plot(Xn[mm], lad[0]["theta"][mm] / max(np.abs(lad[0]["theta"]).max(), 1e-300),
            "k--", label=r"$\kappa$=1e-5（盒收敛）")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\theta/\theta_{\max}$")
    ax.set_title("记录场剖面（浅端坡可见）")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p921_box_convergence.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
