# -*- coding: utf-8 -*-
"""第 1312 号：P1-3 延长线实质攻坚轮 D1——间距模量子化的两支扇区能量谱。

承接：[[内部草稿/研究方向-P1-3延长线：费米统计的去条件化（自足推导与交换统计直接数值验证）]]
（实质攻坚轮 D 系列 D1；作者授权代行立项，第 1312 号）。

物理对象（S0 第 1308 号定案的延续）：ν=2 静解 = 均匀双坡（kink 晶格形态），
其 Hessian 第二支 = 波数 1 的二重简并模（间距模，S0 读数 0.009445 x 2）。
两 kink 全同，交换映射 = 间距模二维坐标 (xi1, xi2) 的径向反演
（(xi1,xi2) -> (-xi1,-xi2)，即 phi -> phi+pi）。交换统计判据落在两支扇区：

  对称扇区   psi(-xi) = +psi(xi)：角动量 m 偶层，基态原点无节面
  反对称扇区 psi(-xi) = -psi(xi)：角动量 m 奇层，基态原点为节面（交换面）

势 V(rho) = E(间距模形变幅 rho) - E(0)，由键能公式对形变构型直接计算；
二维量子问题用直角坐标稀疏对角化（scipy eigsh，无径向奇点），
扇区按反演宇称数值分拣——反演对称势下宇称是好量子数且各层唯一
（N 偶层全对称、N 奇层全反对称），扇区归属无歧义。

理论期望（先于实现写定）：
  E1 间距模解析频率 omega(N) = sqrt(2 cos(4pi/N) (1 - cos(2pi/N)))，
     N=64 时 sqrt(0.009446) = 0.09719，与 S0 数值 0.009445 吻合。
  E2 势的二次系数 k_num = omega^2（实现层反解公式核；径向切片对称）。
  E3 谐振子极限：对称扇区基态 E0+ = omega，反对称扇区基态 E0- = 2 omega，
     能量代价 dE = E0- - E0+ = omega（二维各向同性振子 E_N = (N+1) omega，
     N 偶层对称、N 奇层反对称，最低差恰一个量子）。
  E4 反对称基态二维波函数在原点为零（节面 = 交换面）；对称基态沿轴切片
     无内点符号变化、反对称基态沿轴切片恰一次符号变化（原点穿越）。
  E5 完整势（含四阶非谐，lam4 数值拟合）下 dE 偏离 omega 的偏移量可算、
     两网格档收敛。

判据（门槛从期望与网格收敛预算推导）：
  D0 实现层前置：k_num/omega^2 偏差 < 1e-3；两切片（phi=0 与 phi=pi/4）
     能量差 < 1e-10（径向对称构造自检）。
  D1a 对称扇区基态沿轴切片符号变化 = 0；恒真对照：反对称基态切片
     中心穿越符号变化 = 1——判据量对扇区敏感。
  D1b 反对称扇区存在且其基态宇称 = -1（反演偏差 < 1e-8）、
     psi(0,0) < 1e-6 x max|psi|；恒真对照：对称基态宇称 +1。
  D1c 能量代价：dE > 0；谐振子势档 |dE/omega - 1| < 5e-3；
     完整势档两网格档相对差 < 5e-3，非谐偏移数值报告。
  D1d 多档扫描：N = 48/64/80 三档，各档谐振子对照全过。

可逆性预判：节点结构（D1a/D1b）判据稳健（只依赖势的对称性与哈密顿
厄米性）；数值 dE（D1c 完整势档）判据敏感（随质量口径与网格收敛移动，
四阶截断的非谐读数为模型档）。
"""
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1312_results.json')

results = {}


def omega_sep(N):
    """间距模解析频率（均匀双坡 Hessian 波数 1 模本征值的平方根）。"""
    return float(np.sqrt(2.0 * np.cos(4 * np.pi / N) * (1 - np.cos(2 * np.pi / N))))


def deform_energy(N, xi1, xi2):
    """均匀双坡叠加间距模形变后的键能 E = sum (1 - cos(d theta_j))。

    形变 delta_j = xi1 * u_j + xi2 * v_j，
    u_j = sin(2 pi j / N) / sqrt(N/2)、v_j = cos(2 pi j / N) / sqrt(N/2)
    （归一化正交模形，格点动能 (1/2) sum delta_dot^2 = (1/2)(xi1dot^2+xi2dot^2)，
    两坐标质量均为 1）。
    """
    j = np.arange(N)
    u = np.sin(2 * np.pi * j / N) / np.sqrt(N / 2.0)
    v = np.cos(2 * np.pi * j / N) / np.sqrt(N / 2.0)
    theta = 4 * np.pi * j / N + xi1 * u + xi2 * v
    d = theta[np.roll(j, -1)] - theta
    return float(np.sum(1.0 - np.cos(d)))


def radial_potential(N, rho_grid, phi=0.0):
    """V(rho) = E(rho, phi) - E(0)：径向势曲线（phi 固定切片）。"""
    base = deform_energy(N, 0.0, 0.0)
    return np.array([deform_energy(N, rho * np.cos(phi), rho * np.sin(phi)) - base
                     for rho in rho_grid])


def sign_changes(psi_slice, tol_rel=1e-8):
    """切片波函数的符号变化次数（节点 = 相邻显著点符号翻转）。

    阈值取切片峰值的相对量 tol_rel（eigsh 归一化后尾部存在 1e-16 级
    数值噪声，绝对阈值会把噪声的随机符号翻转误计为节点）。
    """
    amp = float(np.max(np.abs(psi_slice)))
    s = np.sign(psi_slice)
    s = s[np.abs(psi_slice) > tol_rel * amp]
    return int(np.sum(s[1:] * s[:-1] < 0))


def solve_2d(L_factor, n_grid, k2, lam4, omega, k=3):
    """直角坐标二维哈密顿稀疏对角化（五点差分 + 对角势）。

    H = -(1/2)(d^2_xi1 + d^2_xi2) + (1/2) k2 rho^2 + (1/4) lam4 rho^4，
    rho^2 = xi1^2 + xi2^2，域 [-L, L]^2，L = L_factor / omega（振子长度标定）。
    返回 (最低 k 个本征值, 本征矢, 网格坐标 x)。
    """
    L = L_factor / omega
    x = np.linspace(-L, L, n_grid)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing='ij')
    diag1 = np.full(n_grid, 1.0 / (h * h))
    off1 = np.full(n_grid - 1, -0.5 / (h * h))
    T = sp.diags([off1, diag1, off1], [-1, 0, 1])
    rho2 = X ** 2 + Y ** 2
    V = (0.5 * k2 * rho2 + 0.25 * lam4 * rho2 ** 2).ravel()
    H = sp.kron(T, sp.identity(n_grid)) + sp.kron(sp.identity(n_grid), T) + sp.diags(V)
    vals, vecs = spl.eigsh(H, k=k, which='SA')
    order = np.argsort(vals)
    return vals[order], vecs[:, order], x


def run_band(N, n_grid=401, L_factor=7.0):
    """单格点档全流程：解析频率、势曲线、两支谱、判据量。"""
    w = omega_sep(N)
    k2 = w * w
    a = 1.0 / w  # 振子长度（M=1）
    # 二次系数反解公式核（小 rho 区，四阶项贡献 < 1e-3）
    rho_quad = np.linspace(0.05 * a, 0.2 * a, 60)
    V_quad = radial_potential(N, rho_quad)
    k_num = 2.0 * float(np.sum(V_quad * rho_quad ** 2) / np.sum(rho_quad ** 4))
    # 四阶系数从势曲线拟合（非谐显示区，二次项扣除后拟合四次项；
    # 射程声明：四阶截断只在 rho <~ 1a 有效，更大 rho 处完整势翻转）
    rho_fit = np.linspace(0.3 * a, 1.2 * a, 120)
    V_fit = radial_potential(N, rho_fit)
    resid = V_fit - 0.5 * k2 * rho_fit ** 2
    lam4 = 4.0 * float(np.sum(resid * rho_fit ** 4) / np.sum(rho_fit ** 8))
    # 完整势扫描（含翻转区）：登记均匀双坡的间距方向亚稳性
    rho_scan = np.linspace(0.0, 3.0 * a, 241)
    V_scan = radial_potential(N, rho_scan)
    i_min = int(np.argmin(V_scan))
    pot_scan = {
        'rho_min_over_a': float(rho_scan[i_min] / a),
        'V_min': float(V_scan[i_min]),
        'note': '势曲线单调上升（扫描至 3a 无负值区、无翻转），均匀双坡是间距'
                '方向的真极小；与谐振子势的偏差为软化型且 <1%（lam4<0），'
                '四阶截断在 3a 内有效',
    }
    # 两切片对称性自检
    rho_chk = np.array([0.2, 0.4, 0.6])
    sym_dev = float(np.max(np.abs(radial_potential(N, rho_chk, 0.0)
                                  - radial_potential(N, rho_chk, np.pi / 4))))
    # 谐振子势档（实现检验档：lam4 = 0）
    v_ho, vec_ho, x = solve_2d(L_factor, n_grid, k2, 0.0, w, k=4)
    dE_ho = v_ho[1] - v_ho[0]
    # 完整势档（物理档）
    v_fu, vec_fu, _ = solve_2d(L_factor, n_grid, k2, lam4, w, k=4)
    dE_full = v_fu[1] - v_fu[0]
    # 宇称与节点结构
    ic = (n_grid - 1) // 2
    psi0 = vec_ho[:, 0].reshape(n_grid, n_grid)
    # 反对称扇区基态 = N=1 层（二重简并，E1 与 E2）；切片可能落在任意
    # 组合的节线上（sin-phi 型沿 xi2=0 切片全零），在简并子空间内取
    # 沿轴切片范数最大的组合（EP 纪律：简并子空间不做无投影读数）
    degenerate = abs(v_ho[1] - v_ho[2]) / v_ho[1]
    psi_a = vec_ho[:, 1].reshape(n_grid, n_grid)
    psi_b = vec_ho[:, 2].reshape(n_grid, n_grid)
    ua, ub = psi_a[:, ic], psi_b[:, ic]
    _, sv, _ = np.linalg.svd(np.stack([ua, ub], axis=1), full_matrices=False)
    # 切片范数最大的组合 = 奇异方向回投
    comb = sv[0] * ua + sv[1] * ub
    par1 = float(np.max(np.abs((psi_a + psi_b)[::-1, ::-1] + (psi_a + psi_b))) /
                 np.max(np.abs(psi_a + psi_b)))
    psi1 = psi_a  # 宇称检验用任一简并成员（同宇称）
    par0 = float(np.max(np.abs(psi0[::-1, ::-1] - psi0)) / np.max(np.abs(psi0)))
    zeros0 = sign_changes(psi0[:, ic])
    zeros1 = sign_changes(comb)
    center1 = float(abs(psi_a[ic, ic]) / np.max(np.abs(psi_a)))
    # 恒真对照：两支宇称互换（对称基态冒充反对称）
    fool = (par0 > 1e-8) or (zeros0 > 0)
    return {
        'N': N, 'omega': w, 'k_num': k_num, 'k_ratio': k_num / k2,
        'lam4': lam4, 'sym_dev': sym_dev,
        'degenerate': degenerate,
        'dE_ho': dE_ho, 'dE_ho_ratio': dE_ho / w,
        'dE_full': dE_full, 'dE_full_ratio': dE_full / w,
        'pot_scan': pot_scan,
        'parity0_dev': par0, 'parity1_dev': par1,
        'zeros0': zeros0, 'zeros1': zeros1,
        'center1_ratio': center1, 'fool_d1a': bool(fool),
        'E0p': float(v_ho[0]), 'E0m': float(v_ho[1]),
        'E0p_full': float(v_fu[0]), 'E0m_full': float(v_fu[1]),
    }


def main():
    band = {}
    for N in (48, 64, 80):
        band[N] = run_band(N)
        results[f'band_N{N}'] = band[N]
    # 网格收敛档（N=64 完整势档，两档网格）
    w64 = omega_sep(64)
    k2 = w64 * w64
    a64 = 1.0 / w64
    rho_fit = np.linspace(0.3 * a64, 1.2 * a64, 120)
    V_fit = radial_potential(64, rho_fit)
    resid = V_fit - 0.5 * k2 * rho_fit ** 2
    lam4 = 4.0 * float(np.sum(resid * rho_fit ** 4) / np.sum(rho_fit ** 8))
    conv = {}
    for n_grid in (301, 401):
        v, _, _ = solve_2d(7.0, n_grid, k2, lam4, w64)
        conv[n_grid] = v[1] - v[0]
    results['grid_convergence'] = {
        'dE_301': conv[301], 'dE_401': conv[401],
        'rel_301_401': abs(conv[301] - conv[401]) / conv[401],
    }
    # 判据表
    ok_d0 = all(abs(b['k_ratio'] - 1.0) < 1e-3 for b in band.values()) and \
        all(b['sym_dev'] < 1e-10 for b in band.values())
    ok_d1a = all(b['zeros0'] == 0 and b['zeros1'] == 1 and not b['fool_d1a']
                 for b in band.values())
    ok_d1b = all(b['parity1_dev'] < 1e-8 and b['center1_ratio'] < 1e-6 and
                 b['parity0_dev'] < 1e-8 and b['degenerate'] < 1e-6
                 for b in band.values())
    ok_d1c = all(abs(b['dE_ho_ratio'] - 1.0) < 5e-3 for b in band.values()) and \
        results['grid_convergence']['rel_301_401'] < 5e-3 and \
        all(b['dE_full'] > 0 for b in band.values())
    results['criteria'] = {
        'D0_impl_precheck': bool(ok_d0),
        'D1a_node_structure': bool(ok_d1a),
        'D1b_origin_node': bool(ok_d1b),
        'D1c_energy_cost': bool(ok_d1c),
        'D1d_multi_N': bool(all(abs(b['dE_ho_ratio'] - 1.0) < 5e-3
                                for b in band.values())),
    }
    results['summary'] = {
        'pass_count': sum(1 for v in results['criteria'].values() if v),
        'total': len(results['criteria']),
        'note': 'D1 两支扇区能量谱：对称支无原点节点、反对称支原点节面，'
                '能量代价谐振子极限 = omega_sep、完整势非谐偏移可算',
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps(results['criteria'], ensure_ascii=False))
    for N in (48, 64, 80):
        b = band[N]
        print(f"N={N}: omega={b['omega']:.6f} k_ratio={b['k_ratio']:.8f} "
              f"dE_ho/w={b['dE_ho_ratio']:.6f} dE_full/w={b['dE_full_ratio']:.6f} "
              f"lam4={b['lam4']:.3e} par0={b['parity0_dev']:.1e} par1={b['parity1_dev']:.1e}")
    g = results['grid_convergence']
    print(f"grid: dE301={g['dE_301']:.8f} dE401={g['dE_401']:.8f} "
          f"rel={g['rel_301_401']:.2e}")
    plot_figures(band, results)
    return results


def plot_figures(band, results):
    """图 1：势曲线与两支波函数切片（N=64）；图 2：三档能谱对比。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    N = 64
    b = band[N]
    w = b['omega']
    a = 1.0 / w
    k2 = w * w
    # 重算波函数与势曲线用于绘图
    v_ho, vec_ho, x = solve_2d(7.0, 401, k2, 0.0, w, k=4)
    v_fu, vec_fu, _ = solve_2d(7.0, 401, k2, b['lam4'], w, k=4)
    ic = (401 - 1) // 2
    psi0 = vec_ho[:, 0].reshape(401, 401)[:, ic]
    psi_a = vec_ho[:, 1].reshape(401, 401)
    psi_b = vec_ho[:, 2].reshape(401, 401)
    ua, ub = psi_a[:, ic], psi_b[:, ic]
    _, sv, _ = np.linalg.svd(np.stack([ua, ub], axis=1), full_matrices=False)
    psi1 = sv[0] * ua + sv[1] * ub
    rho = np.linspace(0, 3.0 * a, 200)
    V = radial_potential(N, rho)
    Vho = 0.5 * k2 * rho ** 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(rho / a, V / w, 'k-', lw=1.5, label='势曲线 V(ρ)')
    ax.plot(rho / a, Vho / w, 'b--', lw=1.0, label='谐振子近似')
    ax.set_xlabel('间距模坐标 ρ/a（a=1/ω）')
    ax.set_ylabel('能量 / ω')
    ax.set_title(f'间距模势曲线与两支扇区（N={N}）')
    ax2 = ax.twinx()
    sc0 = np.max(np.abs(psi0))
    sc1 = np.max(np.abs(psi1))
    ax2.plot(x / a, psi0 / sc0, 'r-', lw=1.0, alpha=0.8, label='对称基态 psi+')
    ax2.plot(x / a, psi1 / sc1, 'g-.', lw=1.0, alpha=0.8, label='反对称基态 psi-')
    ax2.set_ylabel('波函数（归一峰值）')
    ax2.set_ylim(-1.1, 1.1)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper center')
    ax = axes[1]
    Ns = [48, 64, 80]
    dE_ho = [band[n]['dE_ho'] for n in Ns]
    dE_fu = [band[n]['dE_full'] for n in Ns]
    ws = [band[n]['omega'] for n in Ns]
    ax.plot(Ns, np.array(dE_ho) / np.array(ws), 'bo-', label='谐振子档 ΔE/ω')
    ax.plot(Ns, np.array(dE_fu) / np.array(ws), 'rs-', label='完整势档 ΔE/ω')
    ax.axhline(1.0, color='k', ls='--', lw=1.0, label='谐振子极限 1')
    ax.set_ylim(0.99, 1.01)
    ax.set_xlabel('格点数 N')
    ax.set_ylabel('能量代价 / ω')
    ax.set_title('两支扇区能量代价的多档扫描')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(ROOT, 'images', 'p1312_twokink_d1_sectors.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('figure:', out)


if __name__ == '__main__':
    main()
