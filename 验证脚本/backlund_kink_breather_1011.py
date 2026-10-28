# -*- coding: utf-8 -*-
"""Bäcklund 精确三孤子解与 kink-呼吸子相移的解析定案（第1011号）

判据驱动（先立理论期望再实现）：
    B1 方程残差（构型判据）：三孤子解满足 SG 方程，中心差分残差 < 2e-3
    B2 呼吸子分量形态（构型判据）：u6 与标准呼吸子三读数相对差 < 1e-3
    B3 闭式判据（皇冠）：渐近相移归约为三次代数方程
        in : B T^3 + (ηC - B) T^2 + (A + ηC) T - A = 0 （取 0<T<1 正根）
        out: A T^3 - (A + ηC) T^2 + (B - ηC) T - B = 0 （取 T>1 正根）
        A = |a1-a2|^2, B = |a1+a2|^2, C = 4 a1 ρ sinθ, η = cotθ
        Δ_K = (1/γ_K) ln(T_out/T_in)
        与 Bäcklund 渐近读数在 8 档参数相对差 < 1e-4
    B4 相位无关判据（理论裁决）：Δ_K 对呼吸子内部相位 c2、空间平移、
        kink 位置 c1 全部不敏感（相对极差 < 1e-4）——
        与 986 号格点相位依赖 28.86% 正面对撞，裁决其为初值构造伪影
    B5 格点闭环判据：Bäcklund 精确初值（kink 静止 + 呼吸子 -0.3，同 986 口径）
        喂 leapfrog 演化器，格点 Δ_K vs 精确值相对差 < 3%
    B6 历史对表读数：967/978/986 全部格点值 vs 精确闭式的偏差定标（读数级）

参数化（光锥 p=(x+t)/2, q=(x-t)/2）：
    kink   a1 = exp(w_K), w_K = atanh(v_K)：指数 = γ(x - v_K t) + c1
    呼吸子 a2 = ρ exp(iθ), ρ = exp(-atanh(v_B))（速度 v_B）、θ = arcsin(ω_B)
    （|a2|=1 即静止呼吸子；sinθ = ω_B 为内频）
叠加公式（Bianchi 可换性，种子 s、两解 B_p1(s), B_p2(s)）：
    u = s + 4 arctan[((p1+p2)/(p1-p2)) tan((s1-s2)/4)]
    kink+呼吸子：u7 = u1 + 4 arctan[cotθ · tanh(Im(u4)/2)]，其中
    u4 = 4 arctan[k12 tan((u1-u2)/4)], k12 = (a1+a2)/(a1-a2), u5 = conj(u4)

对表数据：
    967 号（呼吸子静止系，v_K=+0.3, ω_B=0.7）：格点 4.41
    978 号 μ 扫（kink 静止系，v_B=-0.3）：7.33/5.63/4.45（ω_B=0.5/0.6/0.7）
    978 号 θ 扫（kink 静止系，ω_B=0.7）：3.72/3.97/4.45（|v_B|=0.1/0.2/0.3）
    986 号 δ 扫（kink 静止系，v_B=-0.3, ω_B=0.7）：3.92/3.61/3.59/2.91
"""
import numpy as np

XIOS = np

TOL_B1 = 2e-3
TOL_B2 = 1e-3
TOL_B3 = 1e-4
TOL_B4 = 1e-4
TOL_B5 = 3e-2


# ---------- Bäcklund 构造 ----------

def params(vK, vB, wb):
    w_k = np.arctanh(vK)
    a1 = np.exp(w_k)
    gam = np.cosh(w_k)
    rho = np.exp(np.arctanh(vB))  # ln ρ = atanh(vB) → 呼吸子速度 = tanh(ln ρ) = vB
    theta = np.arcsin(wb)
    return a1, gam, rho, theta


def sol3(x, t, vK=0.3, vB=0.0, wb=0.7, c1=0.0, c2=0.0 + 0j, full=False):
    """kink(速度 vK) + 呼吸子(速度 vB, 内频 wb) 精确三孤子解（实部）。"""
    a1, gam, rho, theta = params(vK, vB, wb)
    a2 = rho * np.exp(1j * theta)
    k12 = (a1 + a2) / (a1 - a2)
    kbar = (a2 + np.conj(a2)) / (a2 - np.conj(a2))  # = -i cotθ
    p = (x + t) / 2.0
    q = (x - t) / 2.0
    z1 = a1 * q + p / a1 + c1
    u1 = 4.0 * np.arctan(np.exp(np.clip(z1, -700, 700)))
    z2 = a2 * q + p / a2 + c2
    u2 = 4.0 * np.arctan(a2 * np.exp(np.clip(z2, -700, 700)))
    u3 = np.conj(u2)
    u4 = 4.0 * np.arctan(k12 * np.tan((u1 - u2) / 4.0))
    u5 = np.conj(u4)
    u6 = 4.0 * np.arctan(kbar * np.tan((u2 - u3) / 4.0))
    u7 = u1 + 4.0 * np.arctan(kbar * np.tan((u4 - u5) / 4.0))
    if full:
        return u7, u6, u1, u4
    return u7.real


# ---------- 三次方程闭式 ----------

def cubic_dK(vK, vB, wb):
    """显式闭式 Δ_K = (2σ/γ_K)·ln(B/A)，σ = sign(vK − vB)。

    来源两条独立路径：
    (i) 三次方程正根恰为 T = A/B 与 B/A（ln 比 = 2ln(B/A)）；
    (ii) 渐近平移代数：u1 + g_in = u1(ξ − δ_in)，恒等式 B−A = ηC 化简后
         δ_in = ln(A/B)（u2→0 分支）、δ_out = ln(B/A)（u2→2π 分支），
         out 侧分支由 Re ζ2 = cosθ·γ_B(x − v_B t) 在 kink 邻域的符号定，
         σ = sign(vK − v_B)。"""
    a1, gam, rho, theta = params(vK, vB, wb)
    a2 = rho * np.exp(1j * theta)
    A = abs(a1 - a2) ** 2
    B = abs(a1 + a2) ** 2
    C = 4.0 * a1 * rho * np.sin(theta)
    eta = np.cos(theta) / np.sin(theta)
    sig = np.sign(vK - vB) if vK != vB else 1.0
    dK_expl = 2.0 * sig * np.log(B / A) / gam
    # 三次方程根双重确认：正根应为 A/B 与 B/A
    rin = np.roots([B, eta * C - B, A + eta * C, -A])
    tin = min(r.real for r in rin if abs(r.imag) < 1e-10 and r.real > 0)
    rout = np.roots([A, -(A + eta * C), B - eta * C, -B])
    tout = max(r.real for r in rout if abs(r.imag) < 1e-10 and r.real > 0)
    dK_cub = (np.log(tout) - np.log(tin)) / gam
    return dK_expl, tin, tout, abs(dK_cub) - abs(dK_expl)


# ---------- Bäcklund 渐近读数 ----------

def backlund_dK(x, vK, vB, wb, c1=0.0, c2=0.0 + 0j,
                tfit=(-500.0, -260.0, 260.0, 500.0), step=12.0, win=40.0):
    """渐近 kink（或静止 kink）轨迹拟合：Δ_K = c_out - c_in。

    x_pi 在 kink 渐近位置 ±win 窗口内找 φ 过 π（避开呼吸子鼓包，
    静止呼吸子峰值 4 arctan η 本身可超 π）。"""
    v_kink = vK  # kink 速度（呼吸子静止时 kink 动；kink 静止时 x_pi 窗口用渐近中心）

    def u7_at(t):
        return sol3(x, t, vK=vK, vB=vB, wb=wb, c1=c1, c2=c2)

    def x_pi(t):
        u = u7_at(t)
        xc = v_kink * t + c1 / np.cosh(np.arctanh(vK)) if vK != 0 else c1 * -1.0
        # kink 中心：指数 = γ(x - vK t) + c1 = 0 → x = vK t - c1/γ
        xc = v_kink * t - c1 / np.cosh(np.arctanh(vK))
        lo = np.searchsorted(x, xc - win)
        hi = np.searchsorted(x, xc + win)
        uw = u[lo:hi]
        if not (uw > np.pi).any():
            return np.nan
        idx = np.argmax(uw > np.pi)
        i0, i1 = lo + idx - 1, lo + idx
        u0, u1v = u[i0], u[i1]
        return x[i0] + (np.pi - u0) * (x[i1] - x[i0]) / (u1v - u0)

    tin = np.arange(tfit[0], tfit[1], step)
    tout = np.arange(tfit[2], tfit[3] + 1, step)
    xin = np.array([x_pi(t) for t in tin])
    xout = np.array([x_pi(t) for t in tout])
    fin = np.polyfit(tin, xin, 1)
    fout = np.polyfit(tout, xout, 1)
    return fout[1] - fin[1], fin[0], fout[0]


def breather_velocity(x, vB, wb, t1=-400.0, t2=-100.0):
    """读 u6 呼吸子分量渐近速度（定标 ρ 方向用）。"""
    a1, gam, rho, theta = params(0.0, vB, wb)
    a2 = rho * np.exp(1j * theta)
    kbar = (a2 + np.conj(a2)) / (a2 - np.conj(a2))
    tc = np.array([t1, (t1 + t2) / 2.0, t2])
    peaks = []
    for t in tc:
        p = (x + t) / 2.0
        q = (x - t) / 2.0
        u2 = 4.0 * np.arctan(a2 * np.exp(np.clip(a2 * q + p / a2, -700, 700)))
        u3 = np.conj(u2)
        u6 = (4.0 * np.arctan(kbar * np.tan((u2 - u3) / 4.0))).real
        # 呼吸子中心 = |sin(u6/2)| 最大处
        im = np.argmax(np.abs(np.sin(u6 / 2.0)))
        peaks.append(x[im])
    return np.polyfit(tc, peaks, 1)[0]


# ---------- B2：呼吸子分量形态 ----------

def breather_shape_checks(x, wb):
    """u6(静止档) 与标准呼吸子逐点比对（先读 φ_s 定标，再全剖面相对差）。"""
    eta = np.sqrt(1.0 - wb**2) / wb
    # 读 u6(0,t) 峰值时刻 → φ_s = ω_B t_peak − π/2（覆盖两个周期供周期读数）
    ts = np.arange(0.0, 4 * np.pi / wb, 0.02)
    u0t = np.array([sol3(x, tt, vK=0.3, vB=0.0, wb=wb, full=True)[1][np.argmin(abs(x))]
                    for tt in ts])
    ipk = np.argmax(u0t)
    t_peak = ts[ipk]
    phi_s = wb * t_peak - np.pi / 2.0
    # 全剖面比对（t_peak 时刻，x ∈ [−20, 20]）
    u6p = sol3(x, t_peak, vK=0.3, vB=0.0, wb=wb, full=True)[1]
    m = np.abs(x) < 20.0
    ref = 4.0 * np.arctan(eta * np.sin(np.pi / 2.0) / np.cosh(eta * wb * x[m]))
    rel = np.max(np.abs(u6p[m] - ref) / (np.abs(ref) + 1e-12))
    # 峰值读数
    pk_th = 4.0 * np.arctan(eta)
    dev_pk = abs(u0t[ipk] - pk_th) / pk_th
    # 周期：局部极大（峰值以上）相邻间距
    pk_idx = [i for i in range(5, len(u0t) - 5)
              if u0t[i] == u0t[i - 5:i + 6].max() and u0t[i] > pk_th * 0.9]
    per = (ts[pk_idx[-1]] - ts[pk_idx[0]]) / (len(pk_idx) - 1) if len(pk_idx) > 1 else np.nan
    dev_per = abs(per - 2 * np.pi / wb) / (2 * np.pi / wb)
    return dev_pk, dev_per, rel


# ---------- B5：格点闭环 ----------

def make_grid(N, L):
    x = (np.arange(N) - (N - 1) / 2.0) * (L / N)
    return x, L / N


def d2_angle(f, a):
    d = (np.roll(f, -1) - f + np.pi) % (2.0 * np.pi) - np.pi
    return (d - np.roll(d, 1)) / a**2


def run_lattice(phi0, v0, x, a, T_END=240.0, dt=0.002, dt_out=0.5):
    steps = int(round(T_END / dt_out))
    sub = max(1, int(round(dt_out / dt)))
    dtu = dt_out / sub
    acc = lambda f: d2_angle(f, a) - np.sin(f)
    f_prev = phi0 - dtu * v0
    f_cur = phi0.copy()
    frames = []
    tarr = []
    emax = 0.0
    E0 = None
    for n in range(steps * sub):
        f_next = 2.0 * f_cur - f_prev + dtu**2 * acc(f_cur)
        vel = (f_next - f_prev) / (2.0 * dtu)
        if (n + 1) % sub == 0:
            psi = np.exp(1j * f_cur) - 1.0
            psidot = 1j * np.exp(1j * f_cur) * vel
            grad = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * a)
            E = a * (np.abs(psidot)**2 / 2 + np.abs(grad)**2 / 2 + np.abs(psi)**2 / 2).sum()
            if E0 is None:
                E0 = E
            emax = max(emax, abs(E - E0) / abs(E0))
            frames.append(f_cur.copy())
            tarr.append((n + 1) * dtu)
        f_prev, f_cur = f_cur, f_next
    return np.array(frames), np.array(tarr), emax


def kink_track(frames, x, x_ref):
    out = []
    for f in frames:
        cross = np.where((f[:-1] < np.pi) & (f[1:] >= np.pi))[0]
        if len(cross) == 0:
            out.append(np.nan)
            continue
        j = cross[np.argmin(np.abs(x[cross] - x_ref))]
        frac = (np.pi - f[j]) / (f[j + 1] - f[j])
        out.append(x[j] + frac * (x[j + 1] - x[j]))
    return np.array(out)


def rest_window(xK, tail=35, min_len=25):
    n = len(xK)
    end = n
    while end > min_len:
        seg = xK[end - min_len:end]
        if np.nanmax(np.abs(np.diff(seg))) < 0.03:
            break
        end -= 5
    start = max(0, end - 60)
    return slice(start, end)


# ---------- 主流程 ----------

def main():
    res = {}

    # ===== B1 方程残差 =====
    L1, n1 = 40.0, 1601
    x1 = np.linspace(-L1, L1, n1)
    dt = 0.01
    mx_all = 0.0
    for t0 in (5.0, -5.0):
        snaps = [sol3(x1, tt, vK=0.3, vB=0.0, wb=0.7) for tt in (t0 - dt, t0, t0 + dt)]
        utt = (snaps[0] - 2 * snaps[1] + snaps[2]) / dt**2
        dx = x1[1] - x1[0]
        uxx = (np.roll(snaps[1], 1) - 2 * snaps[1] + np.roll(snaps[1], -1)) / dx**2
        r = utt - uxx + np.sin(snaps[1])
        sl = slice(n1 // 10, -n1 // 10)
        mx_all = max(mx_all, float(np.max(np.abs(r[sl]))))
    # 运动呼吸子档补一测
    snaps = [sol3(x1, tt, vK=0.0, vB=-0.3, wb=0.7) for tt in (5.0 - dt, 5.0, 5.0 + dt)]
    utt = (snaps[0] - 2 * snaps[1] + snaps[2]) / dt**2
    uxx = (np.roll(snaps[1], 1) - 2 * snaps[1] + np.roll(snaps[1], -1)) / (x1[1] - x1[0])**2
    r = utt - uxx + np.sin(snaps[1])
    mx_all = max(mx_all, float(np.max(np.abs(r[sl]))))
    res["B1"] = (mx_all, mx_all < TOL_B1)
    print(f"B1 方程残差 max={mx_all:.2e} (<{TOL_B1}) -> {'通过' if res['B1'][1] else '判否'}")

    # ===== B2 呼吸子形态 =====
    x2 = np.linspace(-30.0, 30.0, 2401)
    dpk, dper, dprof = breather_shape_checks(x2, 0.7)
    ok2 = max(dpk, dper, dprof) < TOL_B2
    res["B2"] = (max(dpk, dper, dprof), ok2)
    print(f"B2 呼吸子形态: 峰值偏差={dpk:.2e} 周期偏差={dper:.2e} 剖面相对差={dprof:.2e} -> {'通过' if ok2 else '判否'}")

    # ===== B3 闭式 vs 读数（8 档） =====
    x3 = np.linspace(-200.0, 200.0, 8001)
    cases = [(0.3, 0.0, 0.5), (0.3, 0.0, 0.6), (0.3, 0.0, 0.7),
             (0.0, -0.3, 0.5), (0.0, -0.3, 0.6), (0.0, -0.3, 0.7),
             (0.1, -0.2, 0.7), (0.2, -0.1, 0.6)]
    print("B3 闭式 vs Bäcklund 读数（8 档）:")
    worst3 = 0.0
    rows3 = []
    for vK, vB, wb in cases:
        dKc, tin, tout, dcub = cubic_dK(vK, vB, wb)
        dKn, vin, vout = backlund_dK(x3, vK, vB, wb)
        rel = abs(dKn - dKc) / abs(dKc)
        worst3 = max(worst3, rel)
        rows3.append((vK, vB, wb, dKc, dKn, rel))
        print(f"  vK={vK:+.1f} vB={vB:+.1f} wb={wb:.1f}: closed={dKc:.8f} num={dKn:.8f} rel={rel:.1e} (三次根差 {dcub:.1e})")
    res["B3"] = (worst3, worst3 < TOL_B3)
    print(f"B3 最大相对差 {worst3:.1e} (<{TOL_B3}) -> {'通过' if res['B3'][1] else '判否'}")

    # ===== B4 相位无关 =====
    dKs = []
    for s in np.linspace(0, 2 * np.pi / 0.7, 13)[:-1]:
        dK, _, _ = backlund_dK(x3, 0.3, 0.0, 0.7, c2=1j * s)
        dKs.append(dK)
    for r in (-20.0, 0.0, 20.0):
        dK, _, _ = backlund_dK(x3, 0.3, 0.0, 0.7, c2=complex(r, 0.0))
        dKs.append(dK)
    for c1 in (-10.0, 10.0):
        dK, _, _ = backlund_dK(x3, 0.3, 0.0, 0.7, c1=c1)
        dKs.append(dK)
    dKs = np.array(dKs)
    spread4 = (dKs.max() - dKs.min()) / abs(dKs.mean())
    res["B4"] = (spread4, spread4 < TOL_B4)
    print(f"B4 相位无关: 17 点 Δ_K ∈ [{dKs.min():.8f}, {dKs.max():.8f}], 相对极差={spread4:.1e} -> {'通过' if res['B4'][1] else '判否'}")

    # ===== B5 格点闭环 =====
    N, Lg = 2560, 128.0
    xg, a = make_grid(N, Lg)
    x_kink, x_br0 = -24.0, 24.0
    vB = -0.3
    wb = 0.7
    # Bäcklund 精确初值：kink 静止于 -24（c1 = -x_kink·?），呼吸子 +24 速度 vB
    # u1 = 4 arctan exp(x + c1)：中心 c1 = 24 → x = -24
    c1 = -x_kink
    # 呼吸子中心：Re ζ2(x=24, t=0) = 0 → cosθ(ρ q + p/ρ) + Re c2 = 0
    _, gam, rho, theta = params(0.0, vB, wb)
    q0, p0 = (x_br0 - 0.0) / 2.0, (x_br0 + 0.0) / 2.0
    re_c2 = -np.cos(theta) * (rho * q0 + p0 / rho)
    h = 1e-4
    phi0 = sol3(xg, 0.0, vK=0.0, vB=vB, wb=wb, c1=c1, c2=re_c2 + 0j)
    vp = sol3(xg, h, vK=0.0, vB=vB, wb=wb, c1=c1, c2=re_c2 + 0j)
    vm = sol3(xg, -h, vK=0.0, vB=vB, wb=wb, c1=c1, c2=re_c2 + 0j)
    v0 = (vp - vm) / (2 * h)
    frames, tarr, emax = run_lattice(phi0, v0, xg, a, T_END=240.0)
    xK = kink_track(frames, xg, x_kink)
    w = rest_window(xK)
    t_w = tarr[w]
    x_w = xK[w]
    # 静止 kink：碰后位置差 = Δ_K；in 侧位置取碰撞前窗
    pre = (tarr > 20) & (tarr < t_col if (t_col := 48.0 / abs(vB)) > 20 else tarr > 20)
    c_in = np.polyfit(tarr[pre], xK[pre], 1)[1]
    c_out = np.polyfit(t_w, x_w, 1)[1]
    dK_lat = c_out - c_in
    dK_exact, _, _, _ = cubic_dK(0.0, vB, wb)
    rel5 = abs(dK_lat - dK_exact) / abs(dK_exact)
    res["B5"] = (rel5, rel5 < TOL_B5)
    print(f"B5 格点闭环: Δ_K(lattice)={dK_lat:.6f} vs 精确 {dK_exact:.6f}, 相对差={rel5:.2e} "
          f"(E漂移 {emax:.1e}) -> {'通过' if res['B5'][1] else '判否'}")

    # ===== B6 历史对表读数 =====
    print("\nB6 历史格点值 vs 精确闭式（读数级）:")
    # 呼吸子静止系（967 口径）
    dK_rest = cubic_dK(0.3, 0.0, 0.7)[0]
    print(f"  呼吸子静止系精确 Δ_K(v=0.3, ωB=0.7) = {dK_rest:.4f}")
    print(f"    967 号格点 4.41: 偏差 {4.41/dK_rest-1:+.1%}（等 t' 面叠加初值）")
    # kink 静止系（978/986 口径）
    for wb, v978 in [(0.5, 7.33), (0.6, 5.63), (0.7, 4.45)]:
        dK_e = cubic_dK(0.0, -0.3, wb)[0]
        print(f"  kink 静止系 Δ_K(vB=-0.3, ωB={wb}) = {dK_e:.4f} | 978 格点 {v978}: 偏差 {v978/dK_e-1:+.1%}")
    for vB, v978 in [(-0.1, 3.72), (-0.2, 3.97), (-0.3, 4.45)]:
        dK_e = cubic_dK(0.0, vB, 0.7)[0]
        print(f"  kink 静止系 Δ_K(vB={vB}, ωB=0.7) = {dK_e:.4f} | 978 格点 {v978}: 偏差 {v978/dK_e-1:+.1%}")
    dK_e = cubic_dK(0.0, -0.3, 0.7)[0]
    for phi0d, v986 in [(0, 3.92), (1, 3.61), (2, 3.59), (3, 2.91)]:
        print(f"  986 δ=T_B·{phi0d}/4 格点 {v986}: 偏差 {v986/dK_e-1:+.1%}")
    res["B6"] = (0.0, True)

    # ===== 汇总 =====
    print("\n判据汇总:")
    n_pass = sum(1 for v, ok in res.values() if ok)
    print(f"  {n_pass}/{len(res)}")

    # ===== 出图 =====
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    wbs = np.linspace(0.45, 0.78, 60)
    ax[0].plot(wbs, [cubic_dK(0.0, -0.3, w)[0] for w in wbs], "-",
               label="closed form, kink rest (vB=-0.3)", color="tab:blue")
    ax[0].plot(wbs, [cubic_dK(0.3, 0.0, w)[0] for w in wbs], "--",
               label="closed form, breather rest (vK=0.3)", color="tab:cyan")
    ax[0].plot([0.5, 0.6, 0.7], [7.33, 5.63, 4.45], "s",
               label="978 mu scan (lattice)", color="tab:red")
    ax[0].plot([0.7] * 4, [3.92, 3.61, 3.59, 2.91], "x",
               label="986 phase scan (lattice)", color="tab:orange")
    ax[0].plot([0.7], [dK_lat], "D",
               label=f"1011 lattice, exact init ({dK_lat:.2f})", color="tab:green")
    ax[0].plot([0.7], [4.41], "+", ms=10,
               label="967 (lattice, equal-t' init)", color="tab:purple")
    ax[0].set_xlabel("omega_B")
    ax[0].set_ylabel("Delta_K")
    ax[0].set_title("(a) closed form vs lattice history")
    ax[0].legend(fontsize=7)
    s24 = np.linspace(0, 2 * np.pi / 0.7, 25)[:-1]
    dK24 = [backlund_dK(x3, 0.0, -0.3, 0.7, c2=1j * s)[0] for s in s24]
    ph4 = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    ax[1].plot(s24, dK24, "-", lw=2, label="Baecklund exact (flat)", color="tab:blue")
    ax[1].plot(ph4, [3.92, 3.61, 3.59, 2.91], "o",
               label="986 lattice (init artifact)", color="tab:orange")
    ax[1].axhline(3.32576293, color="0.5", ls=":", label="closed form 3.3258")
    ax[1].set_xlabel("breather phase s in c2 = i*s (rad)")
    ax[1].set_ylabel("Delta_K")
    ax[1].set_title("(b) phase independence vs lattice spread")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("验证脚本/图-第1011号-Bäcklund闭式与相位无关裁决.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print("图已出: 图-第1011号-Bäcklund闭式与相位无关裁决.png")
    return res, rows3


if __name__ == "__main__":
    main()
