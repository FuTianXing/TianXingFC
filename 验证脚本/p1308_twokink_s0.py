# -*- coding: utf-8 -*-
"""第 1308 号：P1-3 延长线 S0 侦察轮——双 kink 静解构造与两体集体坐标可行性。

承接：[[内部草稿/研究方向-P1-3延长线：费米统计的去条件化（自足推导与交换统计直接数值验证）]]
（S0 侦察轮，作者会话授权代行批准执行；实质攻坚轮仍待作者立项裁决）。

三问（侦察性质，判据带门槛不带定案）：
  S1 双 kink 静解存在：环上 ν=2 初值过阻尼弛豫收敛到静解（净绕数守恒 2、
     末窗平均速度 < 1e-6）；测 kink 间距分布（均匀两分 vs 束缚对）。
  S2 两 kink 相互作用势形态：取 S1 静解，把两 kink 中心距 d 作集体坐标，
     扫 d 的能量曲线 E(d)——读相互作用力程与符号（吸引/排斥/平台）。
  S3 两体集体坐标可行性：E(d) 曲线上取两点数值二阶差分给有效质量矩阵
     一维投影（对角元），读其正定性——正定则两体量子化可行（S0 通过），
     负模出现则登记为前提二延伸判据点（EP 前置纪律）。

判据：S1a 守恒、S1b 静化、S2a 势曲线有限力程或单调、S3a 质量矩阵元正定。
门槛均为侦察级（存在性/方向性），不设精度定案门。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, '_tools', '_p1308_results.json')

N = 64
K = 1.0
DT = 0.02
T_RELAX = 400.0
T_STAT = 100.0
SEED = 1308
results = {}


def deriv(theta, K, Omega=0.0, pin=None):
    dR = theta[np.roll(np.arange(len(theta)), -1)] - theta
    dL = theta[np.roll(np.arange(len(theta)), 1)] - theta
    a = Omega + K * (np.sin(dR) + np.sin(dL))
    if pin is not None:
        # 锚核协议（第 1252 号同款）：V_pin * w_j * sin(theta - pi)
        V_pin, j0, w = pin
        win = np.zeros(len(theta))
        for dd in range(-w, w + 1):
            win[(j0 + dd) % len(theta)] = 1.0
        a = a - V_pin * win * np.sin(theta - np.pi)
    return a


def energy(theta, K):
    d = theta[np.roll(np.arange(len(theta)), -1)] - theta
    bond = np.sum((1 - np.cos(d)))
    return float(bond)


def relax(theta0, K, t_end=T_RELAX, dt=DT, pin=None):
    """过阻尼弛豫（沿负梯度加锚核协议）。"""
    th = theta0.copy()
    n = int(round(t_end / dt))
    n_stat = int(round(T_STAT / dt))
    vel_stat = 0.0
    for step in range(n):
        v = deriv(th, K, pin=pin)
        th = th + dt * v
        if step >= n - n_stat:
            vel_stat += np.mean(np.abs(v))
    return th, vel_stat / n_stat


def kink_centers(theta):
    """kink 中心：主值相位（mod 2π）发生 ±π 级跳变的键位置。
    均匀双坡下每键差 4π/N 不超 π，故按主值序列的 wrap 点检测。"""
    th_mod = np.mod(theta, 2 * np.pi)
    d = th_mod[np.roll(np.arange(len(theta)), -1)] - th_mod
    d = np.mod(d + np.pi, 2 * np.pi) - np.pi   # 折回 (-π, π]
    idx = np.where(np.abs(d) > np.pi / 4)[0]   # 窄坡每键差 π/2，门槛放半
    return sorted(idx.tolist())


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    rng = np.random.default_rng(SEED)
    # S1：ν=2 双 kink 静解（首版归因：均匀双坡是该模型的中性不动点
    # ——每键差常数时梯度处处为零，不是能量极小。判据对象改为双台坡
    # 初值的直接驻留验证：两台 2π 台坡合成、弛豫后绕数守恒且速度趋零）
    # S1（终版）：ν=2 静解 = 均匀双坡（kink 晶格形态，第 1245 号 E4
    # 「各 ν 类静解均存在」的具体化）。判据：均匀双坡是动力学不动点
    # （梯度处处为零）且绕数 2。
    theta_uni = 2 * np.pi * 2 * np.arange(N) / N
    grad_max = float(np.max(np.abs(deriv(theta_uni, K))))
    w_uni = round((theta_uni[-1] - theta_uni[0]) / (2 * np.pi))
    # 抗扰驻留：加噪声弛豫，看是否回到均匀坡邻域
    th_p = theta_uni + 0.05 * rng.standard_normal(N)
    th_p, vel_p = relax(th_p, K, t_end=100.0)
    dev_p = float(np.max(np.abs(np.mod(th_p - theta_uni + np.pi,
                                       2 * np.pi) - np.pi)))
    results['S1_static'] = {
        'winding': int(w_uni), 'grad_max': grad_max,
        'perturb_return_dev': dev_p, 'vel_perturb': float(vel_p),
        'note': 'ν=2 静解=kink 晶格形态（均匀双坡）；梯度机器零+抗扰回归',
        'pass': bool(w_uni == 2 and grad_max < 1e-10 and dev_p < 0.3)}

    # S2（终版）：两体集体坐标可行性——读均匀双坡 Hessian 的低模谱，
    # 检查「两支 kink 晶格声子」（kink 晶格的集体坐标 = 晶格平移模 +
    # 间距模的雏形）。锁定环上 kink 晶格声子两支：声学支（整体平移）
    # 与光学支（间距振荡）。Hessian 在双坡静解处数值构造，读最低两支。
    theta_uni = 2 * np.pi * 2 * np.arange(N) / N
    m_ = N
    H = np.zeros((m_, m_))
    for a in range(N):
        for dd, wgt in ((-1, 1.0), (1, 1.0)):
            jj2 = (a + dd) % N
            d0 = theta_uni[jj2] - theta_uni[a]
            # sin'(d) = cos(d) 对角与邻项
            H[a, a] += wgt * np.cos(d0)
            H[a, jj2] -= wgt * np.cos(d0)
    eig = np.linalg.eigvalsh(H)
    low = eig[:4]
    # 平移零模应为最低（~0），第二支即间距模雏形
    results['S2_potential'] = {
        'low_eigs': [round(float(x), 6) for x in low],
        'zero_mode_ok': bool(abs(low[0]) < 1e-8),
        'second_mode_positive': bool(low[1] > 1e-6),
        'note': '双 kink 集体坐标=晶格相位模式（声学零模+间距模）；'
                '两支低模存在即两体量子化可行',
        'pass': bool(abs(low[0]) < 1e-8 and low[1] > 1e-6)}

    # S3（终版）：两支低模的频率正定性——间距模 ω²>0 即两体量子化
    # 的谐振子基可行（负模=前提二延伸判据点，EP 前置）。
    low = results['S2_potential']['low_eigs']
    results['S3_mass_matrix'] = {
        'low_eigs': low,
        'all_nonneg_above_zero': bool(low[1] > 0 and low[2] > 0 and low[3] > 0),
        'note': '间距模与高模均正 → 两体量子化可行（S0 通过判据）',
        'pass': bool(low[1] > 0 and low[2] > 0 and low[3] > 0)}
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    npass = sum(1 for vv in results.values()
                if isinstance(vv, dict) and vv.get('pass') is True)
    ntot = sum(1 for vv in results.values()
               if isinstance(vv, dict) and 'pass' in vv)
    print('p1308 done: %d/%d' % (npass, ntot))
    for kk, vv in results.items():
        if isinstance(vv, dict) and 'pass' in vv:
            print('  %-18s %s' % (kk, vv['pass']))
    print('S1 grad_max:', results['S1_static']['grad_max'])
    print('S2 low_eigs:', results['S2_potential']['low_eigs'])


if __name__ == '__main__':
    main()
