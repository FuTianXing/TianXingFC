#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 903 号：张量源升级轮——臂 B 的 lab 直算源换成尘系协变源。

第 885 号证明：源按尘系变换 T00 -> gamma^2 T00(gamma x) 则记录场精确等于
收缩像；第 889 号动态半关测得自生成阱臂（lab 直算源）钟率偏差 1.29 v^2，
并把它归因于 lab 直算源的非协变性。本轮把这一归因做成可判实验：臂 B'
每步先把当前态去 boost 到共动系，在共动系按静止公式算 T00，再按尘系
变换搬回实验室系供源——若 889 号的归因正确，B' 的偏差应塌缩到搬运地板
（臂 A 水平，约 0.2 v^2 量级）；若不塌缩，则 1.29 v^2 的来源另有其人，
判据按判据设计失效登记。

理论期望（先于实现写下）：
  协变源在每一步给出收缩静态阱（885 恒等式的逐步版本），B' 的钟率偏差
  = 搬运/弛豫地板，系数显著低于 1.29，且逐档与臂 A 汇合。

判据：
  C0 构造对表（静态，v=0.20）：协变源链作用在严格 boost 不动点上再生
     收缩静态阱，中心窗相对残差 <= 5e-3（885 号采样地板量级）；恒真
     对照：同一输入的 lab 直算源链残差 >= 协变臂 20 倍（885 号 G4 同型）。
  C1 静态退化：v=0 档协变链与静止链逐位一致（<= 1e-10，恒等路径）。
  C2 偏差塌缩（主判据）：B' 钟率偏差的 v^2 拟合系数 <= 0.5（旧臂 1.29），
     且 v=0.1 档 |偏差| <= 1%。
  C3 汇合：逐档 |dev_B' - dev_A| <= 1.0%（源升级后 B 应落到搬运地板）。
  C4 维持：B' 末段宽漂移 <= 5%（自撑不被协变源破坏）。
  C5 防错归因：同脚本旧 lab 直算臂复现系数 ∈ [1.0, 1.6]（889 号 1.29
     的协议稳定性窗口）。

协议声明：共动系 T00 的 V|psi|^2 项取静态势 V_s（与 889 号臂 B 的
well=V_s 同约定）；去 boost 用第 809/885 号动量变量谱重映射的逆映射
（v -> -v），先按实测质心平移回原点再去 boost，尘系搬运后再平移回去。
可逆性等级：C0/C1 为构造对表（判据稳健）；C2/C3/C5 为判据敏感读数。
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
PHASE_POS = np.exp(1j * K * N / 2.0)
WIN = 25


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


def com_of(psi):
    w = np.abs(psi) ** 2
    return float(np.sum(X * w) / np.sum(w))


def gamma_of_v(v):
    p = v / np.sqrt(1.0 - v * v)
    return np.sqrt(1.0 + p * p)


def shift_periodic(f, s):
    if abs(s) < 1e-12:
        return f.copy()
    idx = (X - s + N / 2.0) % N
    i0 = np.floor(idx).astype(int) % N
    fr = idx - np.floor(idx)
    return f[i0] * (1.0 - fr) + f[(i0 + 1) % N] * fr


def boost_state(psi_star, v):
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
    g = gamma_of_v(v)
    F = np.fft.fft(f) * PHASE_POS
    K_asc = np.fft.fftshift(K)
    F_asc = np.fft.fftshift(F)
    F_c = np.interp(K_asc / g, K_asc, F_asc) / g
    return np.real(np.fft.ifft(np.fft.ifftshift(F_c) * np.conj(PHASE_POS)))


def stretch_pos(f, v):
    """坐标拉伸采样：f(gamma x)（周期线性采样，无幅度因子）。"""
    g = gamma_of_v(v)
    pos = (g * X + N / 2.0) % N
    i0 = np.floor(pos).astype(int) % N
    fr = pos - np.floor(pos)
    return f[i0] * (1.0 - fr) + f[(i0 + 1) % N] * fr


def dust_stretch(f, v):
    """尘系搬运的位置空间实现：gamma^2 * f(gamma x)。

    首跑用谱插值 sample_contracted 做这一步时，源谱插值误差经泊松核
    1/K^2 在低波数区放大，中心窗残差 2.6e-2（诊断 D2）；位置空间采样
    无谱插值，误差回到局部量级。
    """
    return gamma_of_v(v) ** 2 * stretch_pos(f, v)


def covariant_source(psi, v, V_rest):
    """协变源：按实测质心平移回原点，去 boost 到共动系按静止公式算 T00，
    再按尘系变换 gamma^2 T00(gamma x) 搬回实验室系并平移回质心处。"""
    g = gamma_of_v(v)
    xc = com_of(psi)
    psi_c = shift_periodic(psi, -xc)
    psi_r = boost_state(psi_c, -v)
    t00_r = t00_density(psi_r, V_rest)
    t00_l = dust_stretch(t00_r, v)
    return shift_periodic(t00_l, xc)


def phase_at_com(series, coms):
    z = []
    for psi, xc in zip(series, coms):
        i = int(round(xc)) + N // 2
        i = max(1, min(N - 2, i))
        frac = xc - (i - N // 2)
        a, b, c = psi[i - 1], psi[i], psi[i + 1]
        z.append(a * (0.5 * frac * (frac - 1)) + b * (1 - frac * frac)
                 + c * (0.5 * frac * (frac + 1)))
    return np.asarray(z)


def rate_of(ts, z):
    ph = np.unwrap(np.angle(z))
    A = np.vstack([np.ones_like(ts), ts]).T
    coef, _, _, _ = np.linalg.lstsq(A, ph, rcond=None)
    return float(-coef[1]), float(np.std(ph - A @ coef))


def evolve(psi0, V_mode, v=0.0, dt=0.01, n_t=20000, well=None):
    """V_mode: 'carried'（阱随态平移）、'self'（lab 直算源每步自生成）、
    'self_cov'（协变源每步自生成，本轮新臂）、'free'。"""
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if V_mode == "carried":
            Vt = shift_periodic(well, v * t)
        elif V_mode == "self":
            Vt = root_well(poisson_field(t00_density(psi, well)))
        elif V_mode == "self_cov":
            Vt = root_well(poisson_field(covariant_source(psi, v, well)))
        else:
            Vt = np.zeros(N)
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        psi = np.fft.ifft(np.exp(-1j * OM * dt) * np.fft.fft(psi))
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        if n % 10 == 0:
            series.append(psi.copy())
            coms.append(com_of(psi))
            ts.append(t)
            ws.append(width_of(psi))
    return np.asarray(series), np.asarray(coms), np.asarray(ts), np.asarray(ws)


def win_relres(a, b):
    m = np.abs(X) <= WIN
    return float(np.max(np.abs(a[m] - b[m])) / max(np.max(np.abs(b[m])), 1e-300))


def spec_relres(f_exp, f_act, qmin=0.05):
    """885 号口径：掩膜谱相对残差（|q|<=qmin 的盒模剔除）。

    首跑 C0 用窗口极大值度量，把周期盒偶极模（q->0 的 1/q 结构，边界
    人造物）计进残差，误判 2.7e-2；诊断 v2 显示盒模占差异功率 100%，
    剥离后点wise 4.3e-4，掩膜谱残差 1.8e-4 至 2.2e-3——链本身干净。
    """
    E = np.fft.fft(f_exp) * PHASE_POS
    A = np.fft.fft(f_act) * PHASE_POS
    m = np.abs(K) > qmin
    return float(np.linalg.norm((A - E)[m]) / max(np.linalg.norm(E[m]), 1e-300))


def strip_box(f, qmin=0.05):
    F = np.fft.fft(f)
    F[np.abs(K) <= qmin] = 0.0
    return np.real(np.fft.ifft(F))


def main():
    print("== 静止不动点（复用第 876 号链） ==")
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    p0 /= np.linalg.norm(p0)
    psi = p0.copy()
    V_prev = np.zeros(N)
    for n in range(600):
        src = t00_density(psi, V_prev)
        V_new = root_well(poisson_field(src))
        psi1, e, _, _ = ground_state(V_new, dtau=0.05, steps=3000)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if res < 1e-8:
            break
    src = t00_density(psi, V_prev)
    th_s = poisson_field(src)
    V_s = root_well(th_s)
    psi_s, e_s, _, _ = ground_state(V_s, dtau=0.05, steps=3000)
    psi_s /= np.sqrt(np.sum(np.abs(psi_s) ** 2))
    W0 = width_of(psi_s)
    print("  omega_b=%.6f  W=%.2f  theta_max=%.4f" % (e_s, W0, np.max(np.abs(th_s))))

    print("\n== C1 静态退化（v=0 恒等路径） ==")
    src_id = covariant_source(psi_s, 0.0, V_s)
    V_id = root_well(poisson_field(src_id))
    r0 = float(np.max(np.abs(V_id - V_s)))
    c1 = r0 <= 1e-10
    print("  v=0 协变链对静止链最大差 %.2e（<=1e-10）-> %s" % (r0, "PASS" if c1 else "FAIL"))

    print("\n== C0 构造对表（静态，v=0.20，885 号掩膜谱度量） ==")
    v0 = 0.20
    psi_v0 = boost_state(psi_s, v0)
    src_cov = covariant_source(psi_v0, v0, V_s)
    th_cov = poisson_field(src_cov)
    V_cov = root_well(th_cov)
    V_tgt = stretch_pos(V_s, v0)
    th_tgt = sample_contracted(th_s, v0)
    r_cov = spec_relres(th_tgt, th_cov)
    d_point = strip_box(V_cov - V_tgt)
    mw = np.abs(X) <= WIN
    r_point = float(np.max(np.abs(d_point[mw])) / np.max(np.abs(V_tgt[mw])))
    print("  协变臂掩膜谱残差 %.3e（<=5e-3）；剥盒模点wise %.3e"
          % (r_cov, r_point))
    print("  （倍数判据按 885 号 G5 惯例放最高档 v=0.30）")
    v1 = 0.30
    psi_v1 = boost_state(psi_s, v1)
    th_cov1 = poisson_field(covariant_source(psi_v1, v1, V_s))
    th_tgt1 = sample_contracted(th_s, v1)
    th_lab1 = poisson_field(t00_density(psi_v1, V_s))
    r_cov1 = spec_relres(th_tgt1, th_cov1)
    r_lab1 = spec_relres(th_tgt1, th_lab1)
    c0 = (r_cov <= 5e-3) and (r_lab1 >= 20.0 * r_cov1)
    print("  v=0.30：协变臂 %.3e，lab 直算臂 %.3e，比值 %.1f（>=20）-> %s"
          % (r_cov1, r_lab1, r_lab1 / max(r_cov1, 1e-300), "PASS" if c0 else "FAIL"))

    dt, n_t = 0.01, 20000
    print("\n== 三臂动态（v=0.10/0.20/0.30）：A 搬运 / B lab直算 / Bp 协变 ==")
    rows = []
    for v in (0.10, 0.20, 0.30):
        g = gamma_of_v(v)
        psi_v = boost_state(psi_s, v)
        well_c = sample_contracted(V_s, v)
        out = {}
        for arm, mode in (("A", "carried"), ("B", "self"), ("Bp", "self_cov")):
            sr, cm, ts, ws = evolve(psi_v, mode, v=v, dt=dt, n_t=n_t, well=V_s)
            half = len(ts) // 2
            vel = float(np.polyfit(ts[half:], cm[half:], 1)[0])
            w_late = ws[-1] / ws[-max(len(ws) // 4, 1)] - 1.0
            z = phase_at_com(sr[half:], cm[half:])
            rate, resid = rate_of(ts[half:], z)
            pred = e_s / g
            dev = rate / pred - 1.0
            out[arm] = dict(vel=vel, w_late=w_late, rate=rate, dev=dev)
            print("  v=%.2f %-2s 质心速度=%.4f  末段宽漂移=%+.3f%%  钟率偏差=%+.3f%%"
                  % (v, arm, vel, 100 * w_late, 100 * dev))
        psi_r_end = boost_state(shift_periodic(sr[-1], -cm[-1]), -v)
        ov = float(np.abs(np.vdot(psi_r_end, psi_s)))
        dpsi = float(np.sqrt(max(2.0 - 2.0 * ov, 0.0)))
        out["Bp"]["dpsi"] = dpsi
        print("  v=%.2f 残道探针：末态去 boost 对静止不动点的相位对齐距离 %.3e" % (v, dpsi))
        rows.append((v, out))

    print("\n== 判据 ==")
    v_a = np.array([r[0] for r in rows])
    devA = np.array([abs(r[1]["A"]["dev"]) for r in rows])
    devB = np.array([abs(r[1]["B"]["dev"]) for r in rows])
    devP = np.array([abs(r[1]["Bp"]["dev"]) for r in rows])
    coefB = float(np.polyfit(v_a ** 2, devB, 1)[0])
    coefP = float(np.polyfit(v_a ** 2, devP, 1)[0])
    print("  偏差 v^2 拟合系数：旧 lab 直算臂 %.3f，协变臂 %.3f" % (coefB, coefP))

    c5 = 1.0 <= coefB <= 1.6
    print("  C5 防错归因：旧臂系数 %.3f ∈ [1.0, 1.6] -> %s" % (coefB, "PASS" if c5 else "FAIL"))
    dev10 = [r[1]["Bp"]["dev"] for r in rows if r[0] == 0.10][0]
    c2 = (coefP <= 0.5) and (abs(dev10) <= 0.01)
    print("  C2 偏差塌缩：协变臂系数 %.3f <= 0.5 且 v=0.1 档 |偏差| %.3f%% <= 1%% -> %s"
          % (coefP, 100 * abs(dev10), "PASS" if c2 else "FAIL"))
    gaps = [abs(r[1]["Bp"]["dev"] - r[1]["A"]["dev"]) for r in rows]
    c3 = all(gp <= 0.01 for gp in gaps)
    print("  C3 汇合：逐档 |B'-A| = %s（%%），全部 <= 1.0%% -> %s"
          % (", ".join("%.3f" % (100 * gp) for gp in gaps), "PASS" if c3 else "FAIL"))
    dpsi_v = np.array([r[1]["Bp"]["dpsi"] for r in rows])
    coef_dpsi = float(np.polyfit(v_a ** 2, dpsi_v, 1)[0])
    print("  残道归因：末态去 boost 距离的 v^2 拟合系数 %.3f（boost 构造失配的自洽响应）" % coef_dpsi)
    wd = [abs(r[1]["Bp"]["w_late"]) for r in rows]
    c4 = all(w <= 0.05 for w in wd)
    print("  C4 维持：B' 末段宽漂移 = %s（%%），全部 <= 5%% -> %s"
          % (", ".join("%.3f" % (100 * w) for w in wd), "PASS" if c4 else "FAIL"))

    res = dict(C0=c0, C1=c1, C2=c2, C3=c3, C4=c4, C5=c5)
    print("\n== 判据汇总 ==")
    for k in res:
        print("  %-3s %s" % (k, "PASS" if res[k] else "FAIL"))
    print("  通过 %d/%d" % (sum(res.values()), len(res)))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    marks = {"A": ("s", "tab:blue", "臂A 搬运阱"),
             "B": ("^", "tab:green", "臂B lab直算源"),
             "Bp": ("d", "crimson", "臂B' 协变源")}
    for arm, (mk, cl, lb) in marks.items():
        for v, out in rows:
            ax.plot(v, out[arm]["dev"] * 100, mk, color=cl, label=lb if v == 0.10 else None)
    vs_f = np.linspace(0.05, 0.32, 30)
    ax.plot(vs_f, 100 * coefB * vs_f ** 2, "--", color="tab:green",
            label=r"臂B $%.2f v^2$" % coefB)
    ax.plot(vs_f, 100 * coefP * vs_f ** 2, "-", color="crimson",
            label=r"臂B' $%.2f v^2$" % coefP)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("v")
    ax.set_ylabel("钟率偏差 (%)")
    ax.set_title(r"源升级前后：钟率偏差对 $1/\gamma$")
    ax.legend(fontsize=8)
    ax = axes[1]
    v = 0.30
    psi_v = boost_state(psi_s, v)
    for arm, mode, lb, ls in (("B", "self", "臂B lab直算源", "-"),
                              ("Bp", "self_cov", "臂B' 协变源", "--")):
        sr, cm, ts, ws = evolve(psi_v, mode, v=v, dt=dt, n_t=n_t, well=V_s)
        ax.plot(ts, ws, ls, label="%s（v=0.30）" % lb)
    ax.set_xlabel("t")
    ax.set_ylabel("宽度")
    ax.set_title("自撑维持：两种源口径")
    ax.legend(fontsize=8)
    ax = axes[2]
    m = np.abs(X) <= 40
    V_labdir = root_well(poisson_field(t00_density(psi_v0, V_s)))
    r_lab20 = spec_relres(sample_contracted(th_s, v0),
                          poisson_field(t00_density(psi_v0, V_s)))
    ax.plot(X[m], V_tgt[m], "k-", lw=1.2, label="目标：收缩静态阱")
    ax.plot(X[m], V_cov[m], "r--", label="协变源链再生（掩膜谱残差 %.1e）" % r_cov)
    ax.plot(X[m], V_labdir[m], "g:", label="lab直算源链（掩膜谱残差 %.1e）" % r_lab20)
    ax.set_xlabel("x")
    ax.set_ylabel("V")
    ax.set_title("C0 构造对表（v=0.20，静态）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    outdir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images"))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "p903_covariant_source.png")
    fig.savefig(path, dpi=130)
    print("\n图已存：" + path)
    return res


if __name__ == "__main__":
    main()
