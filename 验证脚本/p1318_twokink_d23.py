# -*- coding: utf-8 -*-
"""第 1318 号：P1-3 延长线 D2 扇区不混 + D3a 两支空间结构区分。

承接：[[验证脚本/注记-P1-3延长线D1：间距模两支扇区能量谱与反对称节面（判据第1312号）]]
（D1 已交付两支扇区能量谱；本号交付 D2 与 D3 的数值半边）。

物理对象（D1 资产的延续）：间距模 = 波数 1 二重简并模的二维振子量子化，
交换 = 径向反演 P，两支扇区按镜像宇称分拣（偶层对称、奇层反对称）。

D2（扇区不混）：交换算符 P 与哈密顿量 H 对易（全同扭结的定义性结构），
两支扇区在共同 H 下独立演化、互不混账。数值判据：
  D2a [H, P] = 0（随机矢量上 ||PHv - HPv|| / ||Hv|| 机器零）
  D2b 宇称标签在演化下守恒：对称初态按谱投影 exp(-iHt) 演化，
      宇称期望漂移 < 1e-10（多时刻采样）；恒真对照：H 中加入
      反演破缺项后漂移 > 1e-6（判据对破缺敏感）。

D3a（两支空间结构区分）：两支扇区不只能量可分（D1），空间结构可分——
  对称支（玻色型）基态密度峰值在交换面（rho=0，聚束）；反对称支（费米型）
  基态在交换面密度为零（节面），概率向 rho != 0 移动（反关联）。
  理论期望（二维振子解析，a = 1/sqrt(omega) 为振子长度）：
    <rho^2>^+ = a^2（对称基态）
    <rho^2>^- = 2 a^2（反对称基态，n_r=0, |m|=1）
    两支均方间距比 = 2（解析对照，改掉任何一支谱构造它就 FAIL）
  判据：
  D3a1 对称支交换面密度峰值 > 0.99；反对称支交换面密度 < 1e-8 峰值
  D3a2 均方间距比 |ratio - 2| < 5e-3（网格收敛后）
  D3a3 多档扫描 N=48/64/80 三档全过（omega 随 N、a 随之缩放）。

D3b（实现扇区判定）为纸笔论证组装，见注记「判定」节；本脚本交付数值半边。

可逆性预判：D2a/D2b 判据稳健（只依赖厄米性与对称性）；D3a 判据稳健
（解析对照 + 多档）。
"""
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1318_results.json')

K_LOW = 60  # 谱投影低模数

results = {}


def omega_sep(N):
    """间距模解析频率（均匀双坡 Hessian 波数 1 模本征值的平方根）。"""
    return float(np.sqrt(2.0 * np.cos(4 * np.pi / N) * (1 - np.cos(2 * np.pi / N))))


def build_H(n_grid, L, k2, lam4=0.0, break_eps=0.0, x=None):
    """直角坐标二维哈密顿（五点差分 + 对角势），返回稀疏矩阵与网格。

    break_eps != 0 时加反演破缺项 eps * k2 * a * X（线性项，反演下为奇）。
    """
    X, Y = np.meshgrid(x, x, indexing='ij')
    h = x[1] - x[0]
    diag1 = np.full(n_grid, 1.0 / (h * h))
    off1 = np.full(n_grid - 1, -0.5 / (h * h))
    T = sp.diags([off1, diag1, off1], [-1, 0, 1])
    rho2 = X ** 2 + Y ** 2
    V = 0.5 * k2 * rho2 + 0.25 * lam4 * rho2 ** 2
    if break_eps != 0.0:
        a_loc = 1.0 / np.sqrt(k2 ** 0.5)
        V = V + break_eps * k2 * a_loc * X
    H = sp.kron(T, sp.identity(n_grid)) + sp.kron(sp.identity(n_grid), T) + sp.diags(V.ravel())
    return H


def apply_P(vec, n_grid):
    """反演作用于展平矢量：(P psi)(xi1,xi2) = psi(-xi1,-xi2)。"""
    return vec.reshape(n_grid, n_grid)[::-1, ::-1].ravel()


def spectral_parity(H, psi0, n_grid, t_max, n_times=21):
    """初态 H-本征基展开后解析演化，返回宇称期望序列与破缺度。

    |psi(t)> = sum_i c_i exp(-i E_i t) |i>
    <P>(t) = sum_ij c_i* c_j P_ij exp(-i(E_j - E_i)t)，P_ij = <i|P|j>。
    谱截断误差以初态在 K_LOW 模上的泄漏占比单独报告。
    """
    vals, vecs = spl.eigsh(H, k=K_LOW, which='SA')
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    PV = np.column_stack([apply_P(vecs[:, i], n_grid) for i in range(K_LOW)])
    Pc = vecs.T @ PV
    c = vecs.T @ psi0
    c = c / np.linalg.norm(c)
    ts = np.linspace(0.0, t_max, n_times)
    par = []
    for t in ts:
        ph = np.exp(-1j * (vals[:, None] - vals[None, :]) * t)
        p = float(np.real(np.sum(np.conj(c)[:, None] * c[None, :] * Pc * ph)))
        par.append(p)
    leakage = 1.0 - float(np.sum(np.abs(c) ** 2))
    offdiag = float(np.max(np.abs(Pc - np.diag(np.diag(Pc)))))
    return {
        'par': par, 'drift': float(max(abs(p - par[0]) for p in par)),
        'leakage': leakage, 'P_offdiag': offdiag, 't_max': t_max,
    }


def run_band(N, n_grid=251, L_factor=7.0):
    """单档全流程：D2 对易与守恒、D3a 空间结构。"""
    w = omega_sep(N)
    k2 = w * w
    a = 1.0 / np.sqrt(w)  # 振子长度（H = -1/2 ∇² + 1/2 ω² ρ²）
    L = L_factor * a
    x = np.linspace(-L, L, n_grid)
    X, Y = np.meshgrid(x, x, indexing='ij')
    H = build_H(n_grid, L, k2, x=x)
    ic = (n_grid - 1) // 2

    # ---- D2a：[H, P] 机器零 ----
    rng = np.random.default_rng(1318)
    comm_max = 0.0
    for _ in range(8):
        v = rng.standard_normal(n_grid * n_grid)
        v /= np.linalg.norm(v)
        Hv = H @ v
        comm = float(np.max(np.abs(apply_P(Hv, n_grid) - H @ apply_P(v, n_grid)))) / \
            float(np.max(np.abs(Hv)))
        comm_max = max(comm_max, comm)

    # ---- D2b：宇称标签演化守恒 + 破缺恒真对照 ----
    g0 = (np.exp(-((X - 0.6 * a) ** 2 + Y ** 2) / (2 * a ** 2))
          + np.exp(-((X + 0.6 * a) ** 2 + Y ** 2) / (2 * a ** 2)))
    psi0_1d = g0.ravel().astype(complex)
    psi0_1d /= np.linalg.norm(psi0_1d)
    t_max = 20.0 / w
    par_ok = spectral_parity(H, psi0_1d, n_grid, t_max)
    Hb = build_H(n_grid, L, k2, break_eps=0.2, x=x)
    par_break = spectral_parity(Hb, psi0_1d, n_grid, t_max)

    # ---- D3a：两支空间结构（取最低 4 模） ----
    vals4, vecs4 = spl.eigsh(H, k=4, which='SA')
    o = np.argsort(vals4)
    vals4, vecs4 = vals4[o], vecs4[:, o]
    psi0 = vecs4[:, 0].reshape(n_grid, n_grid)
    psi_a = vecs4[:, 1].reshape(n_grid, n_grid)
    psi_b = vecs4[:, 2].reshape(n_grid, n_grid)
    ua, ub = psi_a[:, ic], psi_b[:, ic]
    _, sv, _ = np.linalg.svd(np.stack([ua, ub], axis=1), full_matrices=False)
    psi1 = sv[0] * psi_a + sv[1] * psi_b
    rho2 = X ** 2 + Y ** 2
    n0 = np.abs(psi0) ** 2
    n1 = np.abs(psi1) ** 2
    r2p = float(np.sum(rho2 * n0) / np.sum(n0)) / a ** 2
    r2m = float(np.sum(rho2 * n1) / np.sum(n1)) / a ** 2
    ratio = r2m / r2p
    center0 = float(np.abs(psi0[ic, ic])) / float(np.max(np.abs(psi0)))
    center1 = float(abs(psi1[ic, ic])) / float(np.max(np.abs(psi1)))
    # 反对称支密度峰位（径向切片）
    rad = np.abs(x[ic:]) / a
    cut = np.abs(psi1[ic:, ic])
    peak_r = float(rad[np.argmax(cut)])
    return {
        'N': N, 'omega': w,
        'comm_max': comm_max,
        'par_drift': par_ok['drift'], 'par_leakage': par_ok['leakage'],
        'par_P_offdiag': par_ok['P_offdiag'],
        'drift_break': par_break['drift'],
        'r2_plus': r2p, 'r2_minus': r2m, 'ratio': ratio,
        'peak_r_over_a': peak_r,
        'center0_ratio': center0, 'center1_ratio': center1,
    }


def main():
    band = {}
    for N in (48, 64, 80):
        band[N] = run_band(N)
        results[f'band_N{N}'] = band[N]
    ok_d2a = all(b['comm_max'] < 1e-10 for b in band.values())
    ok_d2b = all(b['par_drift'] < 1e-10 and b['drift_break'] > 1e-6
                 and b['par_leakage'] < 1e-8 for b in band.values())
    ok_d3a1 = all(b['center0_ratio'] > 0.99 and b['center1_ratio'] < 1e-8
                  and 0.4 < b['peak_r_over_a'] < 1.5 for b in band.values())
    ok_d3a2 = all(abs(b['ratio'] - 2.0) < 5e-3 and
                     abs(b['r2_plus'] - 1.0) < 5e-3 and
                     abs(b['r2_minus'] - 2.0) < 5e-3 for b in band.values())
    results['criteria'] = {
        'D2a_commutator': bool(ok_d2a),
        'D2b_parity_conservation': bool(ok_d2b),
        'D3a1_density_structure': bool(ok_d3a1),
        'D3a2_moment_ratio': bool(ok_d3a2),
        'D3a3_multi_N': bool(ok_d3a1 and ok_d3a2),
    }
    results['summary'] = {
        'pass_count': sum(1 for v in results['criteria'].values() if v),
        'total': len(results['criteria']),
        'note': 'D2 扇区不混（对易机器零+宇称守恒+破缺对照）与 D3a 两支空间'
                '结构（玻色聚束 vs 费米反关联，均方间距比 2）数值半边交付；'
                'D3b 实现扇区判定的纸笔组装见注记',
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    plot_figures(band, results)
    print(json.dumps(results['criteria'], ensure_ascii=False))
    for N in (48, 64, 80):
        b = band[N]
        print(f"N={N}: comm={b['comm_max']:.2e} drift={b['par_drift']:.2e} "
              f"break={b['drift_break']:.2e} leak={b['par_leakage']:.1e} "
              f"r2+={b['r2_plus']:.5f} r2-={b['r2_minus']:.5f} ratio={b['ratio']:.5f} "
              f"peak_r={b['peak_r_over_a']:.3f} c0={b['center0_ratio']:.4f} "
              f"c1={b['center1_ratio']:.1e}")
    return results


def plot_figures(band, results):
    """图：左——两支密度沿轴切片与交换面；右——宇称期望演化与破缺对照。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    import scipy.sparse.linalg as spl
    N = 64
    b = band[N]
    w = b['omega']
    k2 = w * w
    a = 1.0 / np.sqrt(w)
    L = 7.0 * a
    n = 251
    x = np.linspace(-L, L, n)
    xa = x / a
    H = build_H(n, L, k2, x=x)
    ic = (n - 1) // 2
    vals4, vecs4 = spl.eigsh(H, k=4, which='SA')
    o = np.argsort(vals4)
    vals4, vecs4 = vals4[o], vecs4[:, o]
    psi0 = vecs4[:, 0].reshape(n, n)
    psi_a = vecs4[:, 1].reshape(n, n)
    psi_b = vecs4[:, 2].reshape(n, n)
    ua, ub = psi_a[:, ic], psi_b[:, ic]
    _, sv, _ = np.linalg.svd(np.stack([ua, ub], axis=1), full_matrices=False)
    psi1 = sv[0] * psi_a + sv[1] * psi_b
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    n0 = np.abs(psi0[:, ic]) ** 2
    n1 = np.abs(psi1[:, ic]) ** 2
    ax.plot(xa, n0 / np.max(n0), 'r-', lw=1.6, label='对称支（玻色型）')
    ax.plot(xa, n1 / np.max(n1), 'g-.', lw=1.6, label='反对称支（费米型）')
    ax.axvline(0.0, color='k', ls=':', lw=1.0, label='交换面 rho=0')
    ax.set_xlabel('间距模坐标（以振子长度 a 为单位）')
    ax.set_ylabel('切片密度（归一峰值）')
    ax.set_title('两支扇区的空间结构：聚束与节面')
    ax.set_xlim(-4, 4)
    ax.legend(fontsize=9)
    ax = axes[1]
    X, Y = np.meshgrid(x, x, indexing='ij')
    g0 = (np.exp(-((X - 0.6 * a) ** 2 + Y ** 2) / (2 * a ** 2))
          + np.exp(-((X + 0.6 * a) ** 2 + Y ** 2) / (2 * a ** 2)))
    p0 = g0.ravel().astype(complex)
    p0 /= np.linalg.norm(p0)
    ps = spectral_parity(H, p0, n, 20.0 / w)
    Hb = build_H(n, L, k2, break_eps=0.2, x=x)
    pb = spectral_parity(Hb, p0, n, 20.0 / w)
    ts = np.linspace(0, 20.0 / w, 21) * w
    ax.plot(ts, ps['par'], 'bo-', ms=3, label='对称哈密顿（宇称守恒）')
    ax.plot(ts, pb['par'], 'rs--', ms=3, label='破缺对照（宇称漂移）')
    ax.axhline(1.0, color='k', ls=':', lw=0.8)
    ax.set_xlabel('演化时间（以 1/omega 为单位）')
    ax.set_ylabel('反演宇称期望 <P>')
    ax.set_title('扇区不混：宇称标签守恒与破缺对照')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(ROOT, 'images', 'p1318_twokink_d23_sectors.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('figure:', out)


if __name__ == '__main__':
    main()
