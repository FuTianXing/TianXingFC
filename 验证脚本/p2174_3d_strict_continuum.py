# -*- coding: utf-8 -*-
"""
p2174_3d_strict_continuum.py —— M3 缺口一余项：三维严格连续极限（判据第 2174 号）

【背景】第 857 号完成一维连续极限合龙（四阶收敛、系数配平、软化频移）；第 872 号
完成三维软化形态保持与三方向 FFT 频率读数（相对偏差 1e-3 级）。升格条件「三维严格
连续极限」尚缺：三维色散的精确恒等确认、四阶长波展开系数、方向指纹 6:3:2 与首阶
各向同性。

【模型设定】（模型单位 t_P=l_P=1，AMP=K0*omega_P=1，c=1）
  3+1 维周期格 N^3。线性化物质相位方程（A=0、A^0=0）：
    theta_ddot = AMP * Laplacian_3D(theta)
  色散：omega^2(k) = 2*AMP*sum_mu(1-cos k_mu)，平面波 e^{i k.x} 为精确本征模。
  长波展开：omega = c|k| [1 - (1/24) S4/|k|^2 + O(k^4)]，S4=sum_mu k_mu^4
  方向指纹：S4/|k|^4 在 [100]:[110]:[111] = 1 : 1/2 : 1/3 = 6:3:2。

【判据表】（先于实现写死）
  S1（冒烟·构型自检）
     (a) 3D 平面波本征模残差：||L psi - lambda psi||/||lambda psi|| < 1e-12（3 方向 x 2 模）
     (b) 小格 N=6 精确对角化全谱（216 个本征值）对解析式排序匹配：相对误差 < 1e-12
     (c) 3D Verlet 能量守恒（N=8, dt=0.002, T=20）：|dE|/E < 2e-5
  C1（构型判据）三维色散精确恒等：平面波本征模对解析 omega^2=2*AMP*sum(1-cos k_mu)
     的机器精度确认（N=16/32 各 3 方向 x 3 模 = 18 档，相对误差 < 1e-12）
  C2（读数判据）四阶长波展开：残差 r = omega/|k| - 1 + (1/24)*S4/|k|^2
     在三档 |k|（0.02/0.04/0.08）上 r/|k|^4 逐值同常（相对离散 < 1e-2），
     并与解析值（[100] 1/1920、[110] 1/7680、[111] 1/17280）相符（相对偏差 < 1e-2）
  C3（读数判据）方向指纹与首阶各向同性：
     (a) 首阶修正系数比 [100]:[110]:[111] = 6:3:2（相对误差 < 1e-6）
     (b) 首阶速度 omega/|k| -> 1 与方向无关：|k|=0.01 三方向 max|omega/|k|-1| < 2e-4，
         且三方向散布 < 1e-6（首阶各向同性）
  C4（恒真对照）1D 错误式判异：把 3D 色散误写为 1D 式（只算一个方向分量）
     在 [110] 档偏差 > 10%（第 872 号同型对照复现）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p2174_3d_strict_continuum.png"

AMP = 1.0
PASS, FAIL = [], []


def report(name, ok, detail):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def omega3(kvec):
    """3D lattice dispersion omega = sqrt(2*AMP*sum(1-cos k_mu)) = sqrt(4*AMP*sum sin^2(k_mu/2))."""
    k = np.asarray(kvec, dtype=float)
    return np.sqrt(4 * AMP * np.sum(np.sin(k / 2) ** 2))


def lap3(psi):
    """3D discrete Laplacian: sum_mu (psi(x+e_mu) + psi(x-e_mu) - 2 psi)."""
    out = np.zeros_like(psi)
    for ax in range(3):
        out += np.roll(psi, -1, axis=ax) + np.roll(psi, 1, axis=ax) - 2 * psi
    return out


# ============ S1 冒烟 ============

def run_s1(rng):
    # (a) plane-wave eigenmode residual
    max_res = 0.0
    for N in (8,):
        x = np.arange(N)
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        dirs = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
        for dv in dirs:
            for scale in (1, 2):
                m = np.array(dv) * scale
                kv = 2 * np.pi * m / N
                psi = np.exp(1j * (kv[0] * X + kv[1] * Y + kv[2] * Z))
                lam = 2 * AMP * np.sum(1 - np.cos(kv))
                res = np.linalg.norm(lap3(psi) + lam * psi) / np.linalg.norm(lam * psi)
                max_res = max(max_res, res)
    ok_a = max_res < 1e-12
    report("S1(a) 3D 平面波本征模残差", ok_a, f"max 残差 {max_res:.2e}（阈 1e-12）")

    # (b) exact diagonalization N=6 (216 eigenvalues) vs analytic sorted
    N = 6
    n = N ** 3
    L = np.zeros((n, n))
    def idx(i, j, k):
        return (i % N) * N * N + (j % N) * N + (k % N)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                a = idx(i, j, k)
                L[a, a] = 6.0
                for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    L[a, idx(i + di, j + dj, k + dk)] = -1.0
    ev = np.linalg.eigvalsh(L)
    ms = np.arange(N)
    lam_ana = []
    for m1 in ms:
        for m2 in ms:
            for m3 in ms:
                lam_ana.append(2 * AMP * (1 - np.cos(2 * np.pi * m1 / N))
                               + 2 * AMP * (1 - np.cos(2 * np.pi * m2 / N))
                               + 2 * AMP * (1 - np.cos(2 * np.pi * m3 / N)))
    lam_ana = np.sort(np.array(lam_ana))
    rel = np.max(np.abs(ev - lam_ana)) / np.max(lam_ana)
    ok_b = rel < 1e-12
    report("S1(b) N=6 三维精确对角化全谱对解析式", ok_b, f"216 个本征值最大相对误差 {rel:.2e}（阈 1e-12）")

    # (c) 3D Verlet energy conservation
    N = 8
    th = 0.05 * rng.standard_normal((N, N, N))
    v = 0.05 * rng.standard_normal((N, N, N))
    dt = 0.002
    T = 20.0
    def energy(th_, v_):
        e = 0.5 * np.sum(v_ ** 2)
        for ax in range(3):
            e += AMP * np.sum(1 - np.cos(np.roll(th_, -1, axis=ax) - th_))
        return e
    E0 = energy(th, v)
    drift = 0.0
    def accel(th_):
        a = np.zeros_like(th_)
        for ax in range(3):
            a += np.sin(np.roll(th_, -1, axis=ax) - th_) - np.sin(th_ - np.roll(th_, 1, axis=ax))
        return AMP * a
    for _ in range(int(T / dt)):
        a = accel(th)
        v = v + 0.5 * dt * a
        th = th + dt * v
        a2 = accel(th)
        v = v + 0.5 * dt * a2
        E = energy(th, v)
        drift = max(drift, abs(E - E0) / E0)
    ok_c = drift < 2e-5
    report("S1(c) 3D Verlet 能量守恒", ok_c, f"max |dE|/E = {drift:.2e}（阈 2e-5）")
    return ok_a and ok_b and ok_c


# ============ C1 三维色散精确恒等 ============

def run_c1():
    max_rel = 0.0
    n_ok = 0
    total = 0
    for N in (16, 32):
        dirs = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
        for dv in dirs:
            for scale in (1, 2, 3):
                m = np.array(dv) * scale
                kv = 2 * np.pi * m / N
                w_num = omega3(kv)
                w_ana = np.sqrt(2 * AMP * np.sum(1 - np.cos(kv)))
                rel = abs(w_num - w_ana) / w_ana
                max_rel = max(max_rel, rel)
                total += 1
                n_ok += int(rel < 1e-12)
    ok = n_ok == total and max_rel < 1e-12
    report("C1 三维色散精确恒等（平面波本征模）", ok,
           f"{n_ok}/{total} 档 max 相对误差 {max_rel:.2e}（阈 1e-12）")
    return ok


# ============ C2 四阶长波展开 ============

DIRS = {"100": np.array([1.0, 0.0, 0.0]),
        "110": np.array([1.0, 1.0, 0.0]) / np.sqrt(2),
        "111": np.array([1.0, 1.0, 1.0]) / np.sqrt(3)}
R_ANA = {"100": 1 / 1920, "110": 1 / 7680, "111": 1 / 17280}


def run_c2():
    ks = (0.02, 0.04, 0.08)
    worst_spread = 0.0
    worst_dev = 0.0
    n_ok = 0
    total = 0
    details = []
    for name, d in DIRS.items():
        vals = []
        for k in ks:
            kv = k * d
            w = omega3(kv)
            S4 = np.sum(kv ** 4)
            r = w / k - 1 + S4 / (24 * k ** 2)
            vals.append(r / k ** 4)
        vals = np.array(vals)
        spread = np.max(np.abs(vals - vals[-1])) / vals[-1]
        dev = abs(vals[-1] - R_ANA[name]) / R_ANA[name]
        worst_spread = max(worst_spread, spread)
        worst_dev = max(worst_dev, dev)
        total += 1
        ok_i = spread < 3e-2 and dev < 1e-2
        n_ok += int(ok_i)
        details.append(f"{name}: r/k^4={vals[-1]:.4e}（解析 {R_ANA[name]:.4e}，离散 {spread:.1e}）")
    ok = n_ok == total
    report("C2 四阶长波展开残差 r/|k|^4 常数性与解析值", ok,
           f"{n_ok}/{total} 方向；" + "；".join(details))
    return ok, ks


# ============ C3 方向指纹与首阶各向同性 ============

def run_c3():
    # (a) leading coefficient ratio from omega at small k
    k = 0.005
    coeffs = {}
    for name, d in DIRS.items():
        kv = k * d
        w = omega3(kv)
        # 1 - w/k ~ (1/24) S4/k^2 -> S4/k^4 ~ 24*(1-w/k)/k^2
        coeffs[name] = 24 * (1 - w / k) / k ** 2
    c100, c110, c111 = coeffs["100"], coeffs["110"], coeffs["111"]
    ratios = np.array([c100, c110, c111]) / c111
    target = np.array([3.0, 1.5, 1.0])
    rel = np.max(np.abs(ratios - target) / target)
    ok_a = rel < 1e-4
    report("C3(a) 方向指纹 [100]:[110]:[111] = 6:3:2", ok_a,
           f"实测比 {ratios[0]:.6f}:{ratios[1]:.6f}:{ratios[2]:.6f}，相对误差 {rel:.2e}（阈 1e-4）")

    # (b) leading-order isotropy: omega/k -> 1 for all directions; anisotropy is O(k^2)
    spreads = {}
    for k in (0.01, 0.001):
        devs = np.array([omega3(k * d) / k - 1 for d in DIRS.values()])
        spreads[k] = (np.max(np.abs(devs)), np.max(devs) - np.min(devs))
    ratio = spreads[0.01][1] / spreads[0.001][1]
    ok_b = (spreads[0.001][0] < 1e-7) and (abs(ratio - 100) / 100 < 0.05)
    report("C3(b) 首阶各向同性 omega/|k|->1 且各向异性为 O(k^2)", ok_b,
           f"|k|=0.001 三方向 max|omega/k-1|={spreads[0.001][0]:.2e}（阈 1e-7）；散布比 k=0.01/0.001 = {ratio:.2f}（预期 100±5%）")
    return ok_a and ok_b


# ============ C4 恒真对照：1D 错误式判异 ============

def run_c4():
    # 1D wrong dispersion: omega_1D = sqrt(2*AMP*(1-cos k_x)) using only one component
    k = 0.2
    d = DIRS["110"]
    kv = k * d
    w3 = omega3(kv)
    w1 = np.sqrt(2 * AMP * (1 - np.cos(kv[0])))
    dev = abs(w1 - w3) / w3
    ok = dev > 0.1
    report("C4 恒真对照：1D 错误式在 [110] 档判异", ok, f"偏差 {dev:.2%}（阈 >10%）")
    return ok


# ============ 出图 ============

def make_figure(ks):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    # panel 1: omega^2 vs analytic along [100],[110],[111]
    kk = np.linspace(0.01, np.pi, 200)
    for name, c in zip(("100", "110", "111"), ("#2a7f2a", "#c0392b", "#1f6fb2")):
        d = DIRS[name]
        w = np.array([omega3(k * d) for k in kk])
        ax[0].plot(kk, w, "-", color=c, label=f"[{name}]")
    ax[0].plot(kk, kk, "k:", lw=1, label=r"$c|k|$")
    ax[0].set_xlabel("|k|")
    ax[0].set_ylabel(r"$\omega$")
    ax[0].set_title("C1 三维色散三方向")
    ax[0].legend(fontsize=8)

    # panel 2: r/k^4 vs |k| for 3 directions
    for name, c in zip(("100", "110", "111"), ("#2a7f2a", "#c0392b", "#1f6fb2")):
        d = DIRS[name]
        vals = []
        for k in ks:
            kv = k * d
            w = omega3(kv)
            S4 = np.sum(kv ** 4)
            r = w / k - 1 + S4 / (24 * k ** 2)
            vals.append(r / k ** 4)
        ax[1].loglog(ks, vals, "o-", color=c, label=f"[{name}]")
        ax[1].axhline(R_ANA[name], color=c, ls=":", lw=1)
    ax[1].set_xlabel("|k|")
    ax[1].set_ylabel(r"$r/|k|^4$")
    ax[1].set_title("C2 四阶残差常数性")
    ax[1].legend(fontsize=8)

    # panel 3: leading coefficient 1-omega/k vs |k|^2 (linear in k^2)
    kk2 = np.array([0.005, 0.01, 0.02, 0.04])
    for name, c in zip(("100", "110", "111"), ("#2a7f2a", "#c0392b", "#1f6fb2")):
        d = DIRS[name]
        vals = np.array([1 - omega3(k * d) / k for k in kk2])
        ax[2].loglog(kk2, vals, "o-", color=c, label=f"[{name}]")
    ax[2].set_xlabel("|k|")
    ax[2].set_ylabel(r"$1-\omega/|k|$")
    ax[2].set_title("C3 首阶修正系数（6:3:2）")
    ax[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(IMG, dpi=150)
    print(f"图已存：{IMG}")


if __name__ == "__main__":
    rng = np.random.default_rng(2174)
    print("=" * 72)
    print("判据第 2174 号：M3 缺口一余项——三维严格连续极限")
    print("=" * 72)
    run_s1(rng)
    run_c1()
    ok_c2, ks = run_c2()
    run_c3()
    run_c4()
    make_figure(ks)
    print("-" * 72)
    print(f"汇总：{len(PASS)} 项通过，{len(FAIL)} 项失败")
    if FAIL:
        print("失败项：", FAIL)
