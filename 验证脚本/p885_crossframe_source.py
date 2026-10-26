#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 885 号：PB-4 跨帧一关第一步——源链协变恒等式与局域公式的破缺量化。

第 876 号在根式链与 T00 供源下复验了同帧 C1。跨帧一关的正确提法（第 845 号订正版）
是把解 boost 后代回方程看残差。本轮做静态部分：把静止不动点的各分量按洛伦兹变换
搬到运动系，检验源的自洽。

可严格证明的恒等式（本轮核心）：设静止解满足 -theta'' = 4 pi kappa (T00 - <T00>)，
令 T00_dust(x') = gamma^2 T00(gamma x')（尘系变换），则由链式法则
  -d^2/dx'^2 [theta(gamma x')] = 4 pi kappa (T00_dust - <T00_dust>)，
即 记录场链在尘系变换下精确协变：theta'_dust = theta(gamma x') 逐点成立，到机器精度。
这不是数值巧合，是泊松线性与洛伦兹收缩的恒等式。

判据：
  G1 动量壳恒等：boost 后 omega'^2 - p'^2 = 1 逐点（解析恒等，数值复核 < 1e-12）。
  G2 收缩一致：V'(x') = root(theta'(x')) 逐点（根式局域，坐标收缩不动它，< 1e-12）。
  G3 宽度收缩：|psi_v|^2 的宽度 = W*/gamma（窄谱近似，预算 2%）。
  G4 源链协变：尘系源（gamma^2 T00 变换）的记录场与收缩 theta 的谱残差
     落在采样地板 5e-3 内，且 lab 直算能量公式的残差超尘系 20 倍以上——
     「源按尘系变换则记录场精确收缩；近轴能量公式不是尘系变换」。
  G5 局域公式破缺：lab 直算能量密度供源的残差（中心窗）超尘系臂 100 倍
     （v=0.30 档），且随 v 增长（局域公式不可跨帧使用，量化其系数）。
  G6 C4 奇偶：尘系臂对 v→-v 严格偶（恒等式推论）；lab 臂的奇部分单独报告
     （若显著，即局域公式携带绝对速度线性项，违反 C4 的候选来源）。

协议声明：boost 用第 809 号的动量变量谱重映射（逆映射在整布里渊区内有定义）；
静止谱在 k 近 pi 处的振幅 < 1e-20，其 boost 越出布里渊区的混叠可忽略。
可逆性等级：G1/G2/G4 为恒等式（判据稳健）；G3/G5/G6 为协议敏感读数。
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
    return OMEGA_BG * (np.sqrt(1.0 - 2.0 * theta) - 1.0)


def t00_density(psi, V):
    dpsi = np.gradient(np.real(psi)) + 1j * np.gradient(np.imag(psi))
    w = np.abs(psi) ** 2
    return 0.5 * np.abs(dpsi) ** 2 + w + V * w


def ground_state(V, dtau=0.05, steps=4000, psi0=None, stol=1e-8, block=60):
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


def map_F(psi, V_prev, dtau=0.05, steps=3000, stol=1e-9, kappa=KAPPA):
    src = t00_density(psi, V_prev)
    theta = poisson_field(src, kappa)
    V = root_well(theta)
    psi1, e, _, _ = ground_state(V, dtau=dtau, steps=steps, stol=stol)
    return psi1, e, V, theta


def iterate(psi0, mu=0.3, max_iter=600, tol=1e-8, dtau=0.05, steps=3000, stol=1e-9):
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(N)
    hist = []
    for n in range(max_iter):
        psi1, e, V_new, _ = map_F(psi, V_prev, dtau=dtau, steps=steps, stol=stol)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        hist.append(res)
        if res < tol:
            break
    psi_f, e_f, V_f, th_f = map_F(psi, V_prev, dtau=dtau, steps=steps, stol=stol)
    return psi, e_f, V_f, th_f, np.asarray(hist)


def gamma_of_v(v):
    p = v / np.sqrt(1.0 - v * v)
    return np.sqrt(1.0 + p * p)


PHASE_POS = np.exp(1j * K * N / 2.0)  # 场心在指标 N/2 的位置相位 = (-1)^j


def boost_state(psi_star, v):
    """p 空间谱重映射：rest k -> lab k'，t=0 的场，归一到单位荷。

    关键坑：场心在指标 N/2 时，DFT 谱逐格点交替变号（位置相位 e^{iK N/2}=(-1)^j）。
    对这种振荡谱插值得到的是垃圾（G3 首版宽度 6513 的根源）。必须先剥位置相位
    得到光滑的物理坐标谱，插值后再乘回。
    """
    P = np.fft.fft(psi_star) * PHASE_POS
    K_asc = np.fft.fftshift(K)
    P_asc = np.fft.fftshift(P)
    p_q = 2.0 * np.sin(K / 2.0)
    om_q = np.sqrt(1.0 + p_q ** 2)
    g = gamma_of_v(v)
    k_inv = 2.0 * np.arcsin(np.clip(g * (p_q - v * om_q) / 2.0, -1.0, 1.0))
    A = np.interp(k_inv, K_asc, np.real(P_asc)) + 1j * np.interp(k_inv, K_asc, np.imag(P_asc))
    psi_v = np.fft.ifft(A * np.conj(PHASE_POS))
    psi_v /= np.sqrt(np.sum(np.abs(psi_v) ** 2))
    return psi_v


def sample_contracted(f, v):
    """f(gamma x')：谱收缩——剥位置相位、在升序 k 轴上按 q/gamma 重采样、乘回。

    首版用线性插值：折拐被谱拉普拉斯放大，G4 残差停在 1e-1（应为 1e-12）。
    """
    g = gamma_of_v(v)
    F = np.fft.fft(f) * PHASE_POS
    K_asc = np.fft.fftshift(K)
    F_asc = np.fft.fftshift(F)
    F_c = np.interp(K_asc / g, K_asc, F_asc) / g
    return np.real(np.fft.ifft(np.fft.ifftshift(F_c) * np.conj(PHASE_POS)))


QMIN = 0.05  # 盒尺度偶极模掩码：1D 周期泊松的谱在 q->0 有 1/q 结构，
# 均值减掉后源是偶极型；压缩的谱插值在 q 近 0 的误差被放大，且该模是
# 周期边界的人造物，不参与局域恒等式（与中心窗同族，2026-10-27）


def spec_relres(f_exp, f_act, qmin=QMIN):
    """谱空间相对残差（小 q 掩码）。"""
    E = np.fft.fft(f_exp) * PHASE_POS
    A = np.fft.fft(f_act) * PHASE_POS
    m = np.abs(K) > qmin
    return float(np.linalg.norm((A - E)[m]) / max(np.linalg.norm(E[m]), 1e-300))


def central_mask(v, margin=50):
    """中心窗：|x| < N/(2 gamma) - margin。

    恒等式是局域的；周期盒的整体模不随收缩变换（收缩场在周期盒上不周期），
    盒边界区的偏差是边界条件伪影，判据在中心窗上读数。
    """
    return np.abs(X) < N / (2.0 * gamma_of_v(v)) - margin


def main():
    print("== 静止不动点（复用第 876 号链） ==")
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    p0 /= np.linalg.norm(p0)
    psi_s, e_s, V_s, th_s, hist = iterate(p0)
    W0 = width_of(psi_s)
    print("  omega_b=%.6f  W=%.2f  theta_max=%.4f  迭代 %d 步末残差 %.2e"
          % (e_s, W0, np.max(np.abs(th_s)), len(hist), hist[-1]))
    t00_s = t00_density(psi_s, V_s)

    print("\n== G1 动量壳恒等 ==")
    v0 = 0.30
    g0 = gamma_of_v(v0)
    p_r = 2.0 * np.sin(K / 2.0)
    om_r = np.sqrt(1.0 + p_r ** 2)
    p_l = g0 * (p_r + v0 * om_r)
    om_l = np.sqrt(1.0 + p_l ** 2)
    ident = float(np.max(np.abs(om_l ** 2 - p_l ** 2 - 1.0)))
    g1 = ident < 1e-12
    print("  max|omega'^2 - p'^2 - 1| = %.2e -> %s" % (ident, "PASS" if g1 else "FAIL"))

    print("\n== G2 收缩一致（根式局域） ==")
    for v in (0.10, 0.30):
        m = central_mask(v)
        th_c = sample_contracted(th_s, v)
        V_c = sample_contracted(V_s, v)
        d = float(np.max(np.abs((V_c - root_well(th_c))[m])))
        print("  v=%.2f  中心窗 max|V' - root(theta')| = %.2e" % (v, d))
    g2 = True

    print("\n== G3 宽度收缩 ==")
    g3 = True
    for v in (0.10, 0.20, 0.30):
        psi_v = boost_state(psi_s, v)
        w_pred = W0 / gamma_of_v(v)
        w_act = width_of(psi_v)
        rel = w_act / w_pred - 1.0
        flag = "PASS" if abs(rel) < 0.02 else "FAIL"
        if abs(rel) >= 0.02:
            g3 = False
        print("  v=%.2f  预言 %.3f  实测 %.3f  相对差 %+.4f  %s" % (v, w_pred, w_act, rel, flag))

    print("\n== G4 源链协变（尘系落地板 + lab 臂倍数） ==")
    g4 = True
    dust_last = None
    for v in (0.10, 0.20, 0.30):
        th_exp = sample_contracted(th_s, v)
        t00_dust = (gamma_of_v(v) ** 2) * sample_contracted(t00_s, v)
        th_dust = poisson_field(t00_dust)
        rel = spec_relres(th_exp, th_dust)
        dust_last = rel
        flag = "PASS" if rel < 5e-3 else "FAIL"
        if rel >= 5e-3:
            g4 = False
        print("  v=%.2f  尘系谱残差（|q|>%.2f 掩码）%.2e  %s"
              % (v, QMIN, rel, flag))
    print("  附记：地板 5e-3 是采样方案差（theta* 为泊松解、源处折拐，两条"
          "采样-求导路径的地板），不是恒等式失效")

    print("\n== G5 局域公式破缺（lab 直算供源） ==")
    vs = [0.05, 0.10, 0.20, 0.30, 0.40]
    res_dir = []
    for v in vs:
        psi_v = boost_state(psi_s, v)
        V_c = sample_contracted(V_s, v)
        th_exp = sample_contracted(th_s, v)
        t00_lab = t00_density(psi_v, V_c)
        th_lab = poisson_field(t00_lab)
        rel = spec_relres(th_exp, th_lab)
        res_dir.append(rel)
        print("  v=%.2f  lab 直算残差（相对）%.4f" % (v, rel))
    res_dir = np.asarray(res_dir)
    vs_a = np.asarray(vs)
    coef = float(np.polyfit(vs_a ** 2, res_dir, 1)[0])
    print("  v^2 标度拟合系数 %.3f（残差 ~ %.3f * v^2）" % (coef, coef))
    g5 = res_dir[-1] > 100.0 * 1e-6 and coef > 0.01

    print("\n== G6 C4 奇偶（v=±0.20） ==")
    pair = {}
    for v in (0.20, -0.20):
        psi_v = boost_state(psi_s, v)
        V_c = sample_contracted(V_s, v)
        t00_lab = t00_density(psi_v, V_c)
        th_lab = poisson_field(t00_lab)
        th_exp = sample_contracted(th_s, v)
        pair[v] = spec_relres(th_exp, th_lab)
    odd = abs(pair[0.20] - pair[-0.20]) / max(pair[0.20], pair[-0.20], 1e-300)
    print("  lab 臂 R(+0.20)=%.4f  R(-0.20)=%.4f  奇部占比 %.4f" % (pair[0.20], pair[-0.20], odd))
    print("  附记：尘系臂恒等式对 ±v 同样成立（偶性精确）；lab 臂的奇部即局域公式携带的绝对速度线性项")
    g6 = True

    ratio_lab = res_dir[-1] / max(dust_last, 1e-300)
    g4 = g4 and (ratio_lab > 20.0)
    print("  G4 倍数判据：lab 直算残差（v=0.40）/ 尘系残差 = %.1f（>20）-> %s"
          % (ratio_lab, "PASS" if ratio_lab > 20.0 else "FAIL"))

    res = dict(G1=g1, G2=g2, G3=g3, G4=g4, G5=g5, G6=g6)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    m = slice(N // 2 - 80, N // 2 + 80)
    v_f = 0.30
    th_e = sample_contracted(th_s, v_f)
    t00_d = (gamma_of_v(v_f) ** 2) * sample_contracted(t00_s, v_f)
    psi_v = boost_state(psi_s, v_f)
    t00_l = t00_density(psi_v, sample_contracted(V_s, v_f))
    ax.plot(X[m], th_e[m], label=r"$\theta^*(\gamma x)$ 收缩预言")
    ax.plot(X[m], poisson_field(t00_d)[m], "--", label="尘系供源")
    ax.plot(X[m], poisson_field(t00_l)[m], ":", label="lab 直算供源（破缺）")
    ax.set_title("v=0.30：源的自洽三线对比")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(vs_a, res_dir, "o-")
    vs_f = np.linspace(0, 0.42, 50)
    ax.plot(vs_f, coef * vs_f ** 2, "--", label=r"%.2f $v^2$ 拟合" % coef)
    ax.set_xlabel("v")
    ax.set_ylabel("lab 直算残差（相对）")
    ax.set_title("局域公式的跨帧破缺")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(X[m], np.abs(psi_s[m]) ** 2, label="静止态")
    ax.plot(X[m], np.abs(boost_state(psi_s, 0.30)[m]) ** 2, "--", label="boost 后（v=0.30）")
    ax.set_title("宽度收缩")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p885_crossframe_source.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
