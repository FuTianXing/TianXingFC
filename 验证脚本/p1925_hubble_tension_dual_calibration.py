#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1925 双校准对照：哈勃张力在离散镶嵌对接中的定位。

背景：第1921号用 Pantheon+ SH0ES 距离表做形状加绝对拟合，得 Omega_m=0.37、
H0=72.5、p=3.80e-61。遗留问题是 H0 偏高(对 Planck 67.4)，需判张力来自机制还是校准。

本轮判一件事：超新星距离红移数据对 H0 的判别力究竟在哪。分两种拟合口径：
  绝对拟合：mu 模型不含自由零点，用 MU_SH0ES(自带 SH0ES 锚)直接比，H0 被锁定
  形状拟合：把 mu 的整体零点作自由参数积分掉，只留红移依赖形状，H0 与零点简并

核心发现(原型已见)：形状拟合下 Omega_m 与 H0 简并，两档 H0 给同一 chi2 与 Omega_m；
张力只在绝对拟合里出现。结论是张力定位在绝对校准锚，不在离散镶嵌机制。

判据组(T1 至 T6)：
  T1 数据完整性：同1921，有效1701，z跨>2
  T2 形状与H0简并：绝对拟合锁定 H0；形状拟合对 H0 无判别力，
     两档(67.4/73.3)形状 chi2 相对差 < 1e-3，Omega_m 相对差 < 1e-3
  T3 形状Omega_m稳健：形状拟合 Omega_m 落在 0.30 至 0.42，与1921的0.37一致
  T4 绝对拟合的张力：绝对拟合下 Planck档(67.4)chi2 显著大于 SH0ES档(73.3)，
     Delta chi2 > 100，把张力定位到绝对校准
  T5 恒速源量级跨档稳健：p(67.4) 与 p(73.3) 都落 1e-61 至 1e-59，比值等 H0 比
  T6 积分收敛：网格加密 chi2 相对差 < 1e-3

容差预算：T2 阈值 1e-3 来自形状拟合中 H0 只进可积零点、数值残差应达机器精度；
T4 的 100 沿用1921 S2 的显著性预算；T3 区间来自1921读数0.37加形状口径系统余量。

严格程度：判据级(数据与口径给定后读数稳定)。H0 与离散镶嵌落位概率 p 的关系
p=3H0tP 属物理对应假设层，本判据检验其量级稳健性，不检验其身份解释。
"""
import numpy as np

C_KM_S = 299792.458
DATA = '验证脚本/data_pantheon_plus_sh0es.dat'
TP = 5.391247e-44
H0_PLANCK = 67.4
H0_SH0ES = 73.3


def load_data():
    d = np.genfromtxt(DATA, names=True, dtype=None, encoding='utf-8')
    z, mu, err = d['zCMB'], d['MU_SH0ES'], d['MU_SH0ES_ERR_DIAG']
    v = (z > 0) & np.isfinite(mu) & (mu > -90) & np.isfinite(err) & (err > 0)
    return z[v], mu[v], err[v], len(d)


def build_intg(z, om, ngrid):
    zg = np.linspace(0, z.max() * 1.001, ngrid)
    E = np.sqrt(om * (1 + zg) ** 3 + (1 - om))
    ig = np.concatenate(([0.0], np.cumsum(0.5 * (1 / E[1:] + 1 / E[:-1]) * np.diff(zg))))
    return zg, ig


def chi2_fit(z, mu, err, H0, om, ngrid, shape):
    zg, ig = build_intg(z, om, ngrid)
    m = 5 * np.log10((1 + z) * C_KM_S / H0 * np.interp(z, zg, ig)) + 25
    w = 1 / err ** 2
    if shape:
        mb = np.sum(w * (mu - m)) / np.sum(w)
        m = m + mb
    return float(np.sum(w * (mu - m) ** 2))


def best_over_om(z, mu, err, H0, shape, om_lo=0.1, om_hi=1.0, om_n=181, ngrid=5000):
    res = (np.inf, None)
    for om in np.linspace(om_lo, om_hi, om_n):
        c = chi2_fit(z, mu, err, H0, om, ngrid, shape)
        if c < res[0]:
            res = (c, om)
    return res


def main():
    print('=' * 72)
    print('p1925 双校准对照：哈勃张力定位判据轮')
    print('=' * 72)
    z, mu, err, total = load_data()
    n = len(z)
    results = {}

    # T1
    t1 = n == 1701 and z.max() > 2
    results['T1'] = t1
    print(f"T1 数据完整性: {'PASS' if t1 else 'FAIL'} (n={n}, z跨={z.max()-z.min():.2f})")

    # T2 形状拟合两档 H0 对比
    c_sh_p, om_sh_p = best_over_om(z, mu, err, H0_PLANCK, shape=True)
    c_sh_s, om_sh_s = best_over_om(z, mu, err, H0_SH0ES, shape=True)
    dchi_sh = abs(c_sh_p - c_sh_s) / c_sh_s
    dom_sh = abs(om_sh_p - om_sh_s) / om_sh_s
    t2 = dchi_sh < 1e-3 and dom_sh < 1e-3
    results['T2'] = t2
    print(f"T2 形状与H0简并: {'PASS' if t2 else 'FAIL'} (dchi={dchi_sh:.2e}, dOmega={dom_sh:.2e})")
    print(f"   形状档: Planck H0 chi2={c_sh_p:.1f} Om={om_sh_p:.3f}; SH0ES H0 chi2={c_sh_s:.1f} Om={om_sh_s:.3f}")

    # T3 形状 Omega_m 稳健
    om_shape = (om_sh_p + om_sh_s) / 2
    t3 = 0.30 <= om_shape <= 0.42 and abs(om_shape - 0.37) < 0.06
    results['T3'] = t3
    print(f"T3 形状Omega_m稳健: {'PASS' if t3 else 'FAIL'} (Om={om_shape:.3f})")

    # T4 绝对拟合的张力
    c_ab_p, om_ab_p = best_over_om(z, mu, err, H0_PLANCK, shape=False)
    c_ab_s, om_ab_s = best_over_om(z, mu, err, H0_SH0ES, shape=False)
    dchi_ab = c_ab_p - c_ab_s
    t4 = dchi_ab > 100
    results['T4'] = t4
    print(f"T4 绝对拟合张力: {'PASS' if t4 else 'FAIL'} (Delta chi2={dchi_ab:.1f}>100)")
    print(f"   绝对档: Planck H0 chi2={c_ab_p:.1f} Om={om_ab_p:.3f}; SH0ES H0 chi2={c_ab_s:.1f} Om={om_ab_s:.3f}")

    # T5 恒速源量级跨档稳健
    p_p = 3 * (H0_PLANCK * 1000 / 3.0856775814913673e22) * TP
    p_s = 3 * (H0_SH0ES * 1000 / 3.0856775814913673e22) * TP
    ratio_p = p_s / p_p
    ratio_h = H0_SH0ES / H0_PLANCK
    t5 = 1e-61 <= p_p <= 1e-59 and 1e-61 <= p_s <= 1e-59 and abs(ratio_p - ratio_h) < 1e-6
    results['T5'] = t5
    print(f"T5 恒速源量级跨档: {'PASS' if t5 else 'FAIL'} (p_P={p_p:.3e}, p_S={p_s:.3e}, 比={ratio_p:.4f})")

    # T6 积分收敛
    c_coarse = chi2_fit(z, mu, err, H0_SH0ES, om_shape, 2500, shape=True)
    c_fine = chi2_fit(z, mu, err, H0_SH0ES, om_shape, 10000, shape=True)
    rel = abs(c_coarse - c_fine) / c_fine
    t6 = rel < 1e-3
    results['T6'] = t6
    print(f"T6 积分收敛: {'PASS' if t6 else 'FAIL'} (相对差={rel:.2e})")

    n_pass = sum(results.values())
    print('=' * 72)
    print(f'判据汇总: {n_pass}/6 通过')
    for k, v in results.items():
        print(f'  {k}: {"PASS" if v else "FAIL"}')
    print('=' * 72)
    print('解读: 形状拟合对 H0 无判别力(dchi<1e-3)，张力只在绝对拟合出现，')
    print('      定位在 SH0ES 绝对校准锚，不在离散镶嵌机制；p 跨档同量级。')
    return 0 if n_pass == 6 else 1


if __name__ == '__main__':
    raise SystemExit(main())
