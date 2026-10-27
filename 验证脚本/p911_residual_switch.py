# -*- coding: utf-8 -*-
"""第 911 号：残道开关判别——V 项约定与去 boost 实现的双开关三档判别。

背景（第 903 号）：协变源把自撑臂钟率偏差从 1.29 v^2 压到 0.64 v^2，
对搬运地板（臂 A 0.279 v^2）的超出量 0.36 v^2 登记残道，两候选：
  候选一：去 boost 谱重映射对演化态（非严格 boost 本征态）的 gamma
          依赖系统差；
  候选二：共动系 T00 的 V|psi|^2 项取静态 V_s 的约定差。

本轮把两候选做成可开关实验（判据设计见
内部草稿/判据设计-残道开关判别：V项约定与去boost实现的双开关三档判别（第911号）.md）：
  臂 A   搬运阱（地板复现）；
  臂 B'  谱去 boost（线性插值）+ V_s（903 号基线复现）；
  臂 BV  谱去 boost + V 一步自洽（V 开关，候选二）；
  臂 BSc 谱去 boost 改 cubic 插值 + V_s（候选一的实现精度层开关）。

首版的位置空间去 boost 臂被 G1 构造对表拦截：boost 态携带空间相位
调制 k_mod = omega_b*gamma*v*x（第 885 号承重结构），包络拉伸不动
相位，对严格 boost 不动点的还原残差 1.5 对谱实现 2.2e-4——非法
实现不进动态判别，首版 BU/BUV 读数作废；位置空间实现在恒真对照
下与 gamma^3 错版同价（1.477），属不同型的错误实现而非精度差的
同型实现，此否定登记为正向结论：去 boost 的承重结构是相位而非包络。

理论期望（先于实现写下）：
  903 号探针显示去 boost 末态形状差近似 v 无关（0.14 至 0.17），
  且供源腿两实现已证同价——倾向候选二（V 约定差）承载残道主部；
  若插值精度开关使系数显著回落而 V 开关不动，则候选一的实现精度层
  承载；两开关均不动则残道在谱重映射的非插值层（对非本征态的本征
  系统差）或第三候选（演化器静止色散渗入），按归因不完整登记。

判据（G1 至 G7，详见判据设计文档；首版 G1 拦截后按上述修正）：
  G1 去boost两实现对表（静态 v=0.20）：线性与 cubic 谱插值两实现
     对严格 boost 不动点的还原在掩膜谱度量下同价 <= 5e-3；恒真
     对照：cubic 版 gamma 换 gamma^3，还原残差须 >= 10 倍阈值。
  G2 防错归因：c_A ∈ [0.20, 0.36]、c_B' ∈ [0.55, 0.75]。
  G3 V 开关读数：c_BV（判归在 G5）。
  G4 插值精度开关读数：c_BSc（判归在 G5）。
  G5 判别主判据：恰一开关 |c - c_A| <= 0.05 且逐档 |dev - dev_A| <= 1.0%
     → 该候选承载；两开关均 |c - c_B'| <= 0.05 → 归因不完整，登记
     第三候选（重映射本征系统差或演化器静止色散渗入）；部分塌缩
     → 混合承载读数分解。
  G6 维持：各新臂末段宽漂移 <= 5%。
  G7 残道探针升级：各臂末态去 boost 对静止不动点的相位对齐距离
     （读数不设阈，看 v 依赖结构）。

协议声明：共动系 T00 的 V 项静态约定与 889/903 号同口径（well=V_s）；
V 自洽一步为 V_r = root_well(poisson(T00(psi_r, V_s)))，深度一步，
迭代深度是可逆性敏感项；位置空间去 boost 为 psi_r(x) = psi_c(x/gamma)
线性插值加归一化，不带谱重映射的相位结构。
可逆性等级：G1/G2 判据稳健；G3 至 G5、G7 判据敏感。
"""
import os
import numpy as np
from scipy.interpolate import CubicSpline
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


def boost_state(psi_star, v, interp_kind="linear", gpow=1.0):
    P = np.fft.fft(psi_star) * PHASE_POS
    K_asc = np.fft.fftshift(K)
    P_asc = np.fft.fftshift(P)
    p_q = 2.0 * np.sin(K / 2.0)
    om_q = np.sqrt(1.0 + p_q ** 2)
    g = gamma_of_v(v) ** gpow
    k_inv = 2.0 * np.arcsin(np.clip(g * (p_q - v * om_q) / 2.0, -1.0, 1.0))
    if interp_kind == "linear":
        A = np.interp(k_inv, K_asc, np.real(P_asc)) + 1j * np.interp(k_inv, K_asc, np.imag(P_asc))
    else:
        cs_re = CubicSpline(K_asc, np.real(P_asc))
        cs_im = CubicSpline(K_asc, np.imag(P_asc))
        A = cs_re(k_inv) + 1j * cs_im(k_inv)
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
    """尘系搬运的位置空间实现：gamma^2 * f(gamma x)。"""
    return gamma_of_v(v) ** 2 * stretch_pos(f, v)


def unboost_pos(f, v, gpow=1.0):
    """位置空间去 boost：psi_r(x) = psi_c(x / gamma^gpow)，线性插值加归一化。

    gpow 仅供 G1 恒真对照使用（gamma 换 gamma^3 的故意错版）。
    """
    g = gamma_of_v(v) ** gpow
    pos = (X / g + N / 2.0) % N
    i0 = np.floor(pos).astype(int) % N
    fr = pos - np.floor(pos)
    out = f[i0] * (1.0 - fr) + f[(i0 + 1) % N] * fr
    nrm = np.sqrt(np.sum(np.abs(out) ** 2))
    return out / max(nrm, 1e-300)


def spec_relres(f_exp, f_act, qmin=0.05):
    F_e = np.fft.fft(f_exp) * PHASE_POS
    F_a = np.fft.fft(f_act) * PHASE_POS
    m = np.abs(K) >= qmin
    num = np.sqrt(np.sum(np.abs(F_a[m] - F_e[m]) ** 2))
    den = np.sqrt(np.sum(np.abs(F_e[m]) ** 2))
    return float(num / max(den, 1e-300))


def strip_box(f, qmin=0.05):
    F = np.fft.fft(f)
    F[np.abs(K) < qmin] = 0.0
    return np.real(np.fft.ifft(F))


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


def covariant_source_sw(psi, v, V_rest, interp_kind="linear", V_mode="static"):
    """带开关的协变源（谱去 boost 为唯一合法实现，位置空间实现被 G1 拦截）。

    interp_kind: 谱插值阶 'linear'（903 号基线）| 'cubic'（精度开关）。
    V_mode:      'static' 共动系 T00 的 V 项取静态 V_s（903 号约定）
                 | 'selfcons' 一步自洽 V_r = root_well(poisson(T00(psi_r, V_s)))。
    """
    g = gamma_of_v(v)
    xc = com_of(psi)
    psi_c = shift_periodic(psi, -xc)
    psi_r = boost_state(psi_c, -v, interp_kind=interp_kind)
    if V_mode == "static":
        V_use = V_rest
    else:
        V_use = root_well(poisson_field(t00_density(psi_r, V_rest)))
    t00_r = t00_density(psi_r, V_use)
    t00_l = dust_stretch(t00_r, v)
    return shift_periodic(t00_l, xc)


def evolve(psi0, V_mode, v=0.0, dt=0.01, n_t=20000, well=None,
           interp_kind="linear", V_src="static"):
    """V_mode: 'carried'（阱随态平移）、'self'（lab 直算源）、
    'self_cov'（带开关协变源）、'free'。"""
    series, coms, ts, ws = [], [], [], []
    psi = psi0.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        if V_mode == "carried":
            Vt = shift_periodic(well, v * t)
        elif V_mode == "self":
            Vt = root_well(poisson_field(t00_density(psi, well)))
        elif V_mode == "self_cov":
            src = covariant_source_sw(psi, v, well,
                                      interp_kind=interp_kind, V_mode=V_src)
            Vt = root_well(poisson_field(src))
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


def fit_coeff(vs, devs):
    x = np.asarray(vs) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    coef, _, _, _ = np.linalg.lstsq(A, np.asarray(devs), rcond=None)
    resid = np.asarray(devs) - A @ coef
    s = float(np.sqrt(np.sum(resid ** 2) / max(len(x) - 2, 1)))
    se = float(s / np.sqrt(np.sum((x - x.mean()) ** 2)))
    return float(coef[1]), se


def main():
    print("== 静止不动点（复用第 876/903 号链） ==")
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

    print("\n== G1 去boost两实现对表（静态 v=0.20，885/903 号掩膜谱度量） ==")
    v0 = 0.20
    psi_v0 = boost_state(psi_s, v0)
    psi_r_lin = boost_state(psi_v0, -v0)
    psi_r_cub = boost_state(psi_v0, -v0, interp_kind="cubic")
    r_lin = spec_relres(psi_s, psi_r_lin)
    r_cub = spec_relres(psi_s, psi_r_cub)
    r_mut = spec_relres(psi_r_cub, psi_r_lin)
    psi_r_bad = boost_state(psi_v0, -v0, interp_kind="cubic", gpow=3.0)
    r_bad = spec_relres(psi_s, psi_r_bad)
    psi_r_pos = unboost_pos(psi_v0, v0)
    r_pos = spec_relres(psi_s, psi_r_pos)
    g1 = (max(r_lin, r_cub, r_mut) <= 5e-3) and (r_bad >= 10.0 * 5e-3)
    print("  线性谱实现还原 %.3e、cubic 谱实现还原 %.3e、互差 %.3e（均 <=5e-3）"
          % (r_lin, r_cub, r_mut))
    print("  恒真对照 cubic 版 gamma^3 还原 %.3e（须 >=5e-2）-> %s"
          % (r_bad, "PASS" if r_bad >= 5e-2 else "FAIL"))
    print("  构造性否定读数（不进判据）：位置空间实现还原 %.3e——包络拉伸不动"
          % r_pos)
    print("  空间相位调制，对含相位态必然不同价（去boost承重结构是相位）")
    print("  G1 -> %s" % ("PASS" if g1 else "FAIL"))

    dt, n_t = 0.01, 20000
    arms = (
        ("A", dict(V_mode="carried"), None),
        ("Bp", dict(V_mode="self_cov", interp_kind="linear", V_src="static"), "spec"),
        ("BV", dict(V_mode="self_cov", interp_kind="linear", V_src="selfcons"), "spec"),
        ("BSc", dict(V_mode="self_cov", interp_kind="cubic", V_src="static"), "spec"),
    )
    vs = (0.10, 0.20, 0.30)
    devs = {name: [] for name, _, _ in arms}
    wlates = {name: [] for name, _, _ in arms}
    probes = {name: [] for name, _, _ in arms}
    vels = {name: [] for name, _, _ in arms}
    print("\n== 四臂动态（v=0.10/0.20/0.30；位置空间臂已被 G1 拦截不进动态） ==")
    for v in vs:
        g = gamma_of_v(v)
        psi_v = boost_state(psi_s, v)
        for name, kw, impl in arms:
            sr, cm, ts, ws = evolve(psi_v, v=v, dt=dt, n_t=n_t, well=V_s, **kw)
            half = len(ts) // 2
            vel = float(np.polyfit(ts[half:], cm[half:], 1)[0])
            w_late = ws[-1] / ws[-max(len(ws) // 4, 1)] - 1.0
            z = phase_at_com(sr[half:], cm[half:])
            rate, resid = rate_of(ts[half:], z)
            pred = e_s / g
            dev = rate / pred - 1.0
            devs[name].append(dev)
            wlates[name].append(w_late)
            vels[name].append(vel)
            if impl is None:
                psi_r_end = psi_s
            elif impl == "spec":
                psi_r_end = boost_state(shift_periodic(sr[-1], -cm[-1]), -v)
            else:
                psi_r_end = unboost_pos(shift_periodic(sr[-1], -cm[-1]), v)
            ov = float(np.abs(np.vdot(psi_r_end, psi_s)))
            dphi = float(np.sqrt(max(2.0 - 2.0 * ov, 0.0)))
            probes[name].append(dphi)
            print("  v=%.2f %-3s 质心速度=%.4f  末段宽漂移=%+.3f%%  钟率偏差=%+.3f%%  探针=%.3f"
                  % (v, name, vel, 100 * w_late, 100 * dev, dphi))

    print("\n== 拟合与判据 ==")
    coeffs = {}
    for name, _, _ in arms:
        c, se = fit_coeff(vs, devs[name])
        coeffs[name] = c
        print("  臂 %-3s  v^2 系数 %+.4f（SE %.4f）  三档偏差 %s"
              % (name, c, se, " ".join("%+.3f" % (100 * d) for d in devs[name])))
    cA, cBp = coeffs["A"], coeffs["Bp"]
    g2 = (0.20 <= abs(cA) <= 0.36) and (0.55 <= abs(cBp) <= 0.75)
    print("  G2 防错归因：c_A=%.3f（0.20 至 0.36）、c_B'=%.3f（0.55 至 0.75）-> %s"
          % (abs(cA), abs(cBp), "PASS" if g2 else "FAIL"))
    sw_names = ("BV", "BSc")
    g6 = all(abs(w) <= 0.05 for name in sw_names for w in wlates[name])
    print("  G6 维持：新臂末段宽漂移 %s -> %s"
          % (" ".join("%+.3f" % (100 * w) for name in sw_names
                      for w in wlates[name]), "PASS" if g6 else "FAIL"))
    band = 0.05
    join = {}
    for name in sw_names:
        join[name] = max(abs(devs[name][i] - devs["A"][i]) for i in range(3))
    in_floor = {name: abs(coeffs[name] - cA) <= band for name in sw_names}
    unmoved = {name: abs(coeffs[name] - cBp) <= band for name in sw_names}
    for name in sw_names:
        print("  臂 %-3s 系数差 |c-c_A|=%.3f（地板带 %.2f）、|c-c_B'|=%.3f、逐档最大差 %.3f%%"
              % (name, abs(coeffs[name] - cA), band, abs(coeffs[name] - cBp),
                 100 * join[name]))
    hits = [n for n in sw_names if in_floor[n]]
    if len(hits) == 1:
        n = hits[0]
        g5 = join[n] <= 0.010
        carrier = {"BV": "候选二（V 项约定差）", "BSc": "候选一（去boost谱插值精度层）"}[n]
        print("  G5 判别：%s 落入地板带且逐档汇合 %.3f%%（阈 1.0%%）-> %s，承载者 %s"
              % (n, 100 * join[n], "PASS" if g5 else "FAIL（塌缩但未逐档汇合）", carrier))
    elif len(hits) >= 2:
        g5 = True
        print("  G5 判别：多开关同时塌缩 %s -> 混合承载，读数分解" % hits)
    else:
        g5 = None
        if all(unmoved[n] for n in sw_names):
            print("  G5 判别：两开关均未动（系数全在基线带内）-> 归因不完整，"
                  "残道在谱重映射的非插值层或演化器，登记第三候选")
        else:
            print("  G5 判别：部分塌缩未达地板带 -> 混合承载，读数分解")
    print("  G7 探针（相位对齐距离，读数不设阈）：")
    for name, _, _ in arms:
        print("    臂 %-3s %s" % (name, "  ".join("%.3f" % d for d in probes[name])))

    print("\n== D1 时间离散收敛检验（v=0.20，dt 减半，总时长不变） ==")
    v_c = 0.20
    g_c = gamma_of_v(v_c)
    psi_vc = boost_state(psi_s, v_c)
    conv_ok = True
    for name, kw in (("A", dict(V_mode="carried")),
                     ("Bp", dict(V_mode="self_cov", interp_kind="linear",
                                 V_src="static"))):
        sr, cm, ts, ws = evolve(psi_vc, v=v_c, dt=dt / 2.0, n_t=n_t * 2,
                                well=V_s, **kw)
        half = len(ts) // 2
        z = phase_at_com(sr[half:], cm[half:])
        rate, _ = rate_of(ts[half:], z)
        dev_c = rate / (e_s / g_c) - 1.0
        dev_ref = devs[name][1]
        diff = dev_c - dev_ref
        ok = abs(diff) <= 5e-4
        conv_ok = conv_ok and ok
        print("  臂 %-3s dt=0.005 dev=%+.4f%% 对 dt=0.01 %+.4f%%  差 %+.2e（阈 5e-4）-> %s"
              % (name, 100 * dev_c, 100 * dev_ref, diff, "PASS" if ok else "FAIL"))
    print("  D1 判读：两臂收敛 -> %s（PASS 则时间离散伪影对残道的贡献"
          % ("PASS" if conv_ok else "FAIL"))
    print("  在 0.05%% 以下，残道为物理层；FAIL 则残道含离散成分，系数须 dt 外推后重读）")

    print("\n== 判据汇总 ==")
    print("  G1=%s  G2=%s  G6=%s  G5=%s"
          % ("PASS" if g1 else "FAIL", "PASS" if g2 else "FAIL",
             "PASS" if g6 else "FAIL",
             "PASS" if g5 is True else ("读数" if g5 is None else "FAIL")))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    marks = {"A": "s", "Bp": "^", "BV": "D", "BSc": "v"}
    colors = {"A": "#555555", "Bp": "#c9313d", "BV": "#1f6feb", "BSc": "#2da44e"}
    v2 = [v * v for v in vs]
    for name, _, _ in arms:
        ax.plot(v2, [100 * d for d in devs[name]], marks[name] + "-",
                color=colors[name], label=name, ms=6)
    ax.set_xlabel(r"$v^2$")
    ax.set_ylabel("钟率偏差 (%)")
    ax.set_title("四臂钟率偏差对 $1/\\gamma$ 预言")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[1]
    names = ["A", "Bp", "BV", "BSc"]
    vals = [abs(coeffs[n]) for n in names]
    bars = ax.bar(names, vals, color=[colors[n] for n in names])
    ax.axhspan(abs(cA) - band, abs(cA) + band, color="#555555", alpha=0.15,
               label="地板带 $c_A\\pm0.05$")
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.01, "%.3f" % val,
                ha="center", fontsize=9)
    ax.set_ylabel(r"$v^2$ 拟合系数（$|$dev$|$ 口径）")
    ax.set_title("开关臂系数判别（残道 0.36 的归因）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join("images", "p911_residual_switch.png")
    fig.savefig(out, dpi=150)
    print("\n图已出：%s" % out)


if __name__ == "__main__":
    main()
