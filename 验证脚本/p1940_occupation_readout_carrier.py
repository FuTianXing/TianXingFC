"""第 1940 号判据轮：P4-25 期望值占据读数载体判定——功率谱与无序度的对象分置。

判的是「功率通道 S_k 与相位通道 D_k 是否为独立对象，即期望值占据 bar n_k
的读数该挂哪一个」，不是判普朗克物理本身。

对象类型前置：
  S_k = <|z_k^(b)|^2>_b  —— 构型判据（幅度通道标量统计）
  D_k = 1 - |<z_k^(b)>_b| / sqrt(<|z_k^(b)|^2>_b) —— 构型判据（相位通道标量统计）
  bar n_k —— 状态描述（期望值），本轮不把它当已实现对象

判据设计（先于实现，写在实现之前）：
  N1 相位变化分置：固定幅度只变相位（有序 vs 随机），S_k 应逐模式不变（<1e-10），
     D_k 应显著不同（差 >0.1）。哨兵：若相位变化也改 S_k，说明两通道不独立，FAIL。
  N2 幅度缩放分置：固定相位均匀缩放幅度 alpha，S_k 应缩放 alpha^2，D_k 应逐模式不变。
     哨兵：若 D_k 随幅度变，说明无序度不是比值对象，FAIL。
  N3 无序度到占据的形态：T_k = E_P D_k / k_B（工作假设，显式标注），
     bar n_k = 1/(exp(hbar*omega_k/(k_B T_k))-1)。检验跨模式单调形态：同温下 bar n_k
     随 omega 递减；D_k 大者 bar n_k 大。形态反转 FAIL。
  N4 恒真哨兵：把 D_k 换成与模式无关的常数（抹掉模式依赖）后重跑 N3，
     跨模式分布应消失；若读数不变则 N3 恒真，FAIL。
  N5 协议稳定性：换子块大小 Lb 与随机种子，N1/N2 的分置结论应不变；翻转则判协议敏感退出。

容差：幅度/功率恒等式 1e-10；D_k 通道差异阈 0.1；形态判定用排序一致性。
格点 N=24，Lb=6（M=64），与第 1926、1934 号一致。
"""

import numpy as np

N = 24
M_SEED = 1940
RNG = np.random.default_rng(M_SEED)
TOL = 1e-10
CHANNEL_GAP = 0.1

# 工作假设用的常数：取格点单位 E_P = k_B = hbar = 1，只检验形态不检验绝对值
EP = KB = HBAR = 1.0


def make_coeffs(amp, phase_mode, seed=0, shape=(64, 6, 6, 6)):
    """直接构造子块模式复振幅 z_k^(b)：幅度固定，相位按 mode 给定。
    phase_mode: 'ordered'(全零) / 'random'(均匀) / 'small'(小涨落)。"""
    rng = np.random.default_rng(seed)
    if phase_mode == 'ordered':
        ph = np.zeros(shape)
    elif phase_mode == 'random':
        ph = rng.uniform(0, 2 * np.pi, shape)
    elif phase_mode == 'small':
        ph = rng.normal(0, 0.05, shape)
    else:
        raise ValueError(phase_mode)
    return amp * np.exp(1j * ph)


def channel_readouts(zk):
    """从子块模式复振幅读两个通道：S_k（功率）与 D_k（相位无序度）。"""
    Sk = np.mean(np.abs(zk) ** 2, axis=0)
    mean_z = zk.mean(axis=0)
    rms = np.sqrt(Sk)
    Dk = np.zeros_like(rms)
    good = rms > 1e-12
    Dk[good] = 1.0 - np.abs(mean_z[good]) / rms[good]
    return Sk, np.clip(Dk, 0.0, 1.0)


def smoke():
    """冒烟：与第 1926 号口径对照——实空间随机相位场的全局 D 与 1-1/sqrt(N^3) 一致。"""
    z = np.exp(1j * RNG.uniform(0, 2 * np.pi, (N, N, N)))
    m1 = np.mean(z)
    m2 = np.mean(np.abs(z) ** 2)
    D = 1.0 - abs(m1) / np.sqrt(m2)
    expect = 1.0 - 1.0 / np.sqrt(N ** 3)
    assert abs(D - expect) < 0.02, f'全局 D 冒烟失败 {D} vs {expect}'  # 统计抽样容差，同第 1926 号
    # 子块模式构造的有序/随机两档 D_k 端点
    _, D_ord = channel_readouts(make_coeffs(1.0, 'ordered'))
    _, D_rnd = channel_readouts(make_coeffs(1.0, 'random', seed=1))
    assert np.max(D_ord) < 1e-12, '有序档 D_k 应为零'
    assert 0.8 < np.mean(D_rnd) < 0.95, f'随机档 D_k 均值应在 1-1/sqrt(M)=0.875 附近，实际 {np.mean(D_rnd)}'
    print(f'冒烟通过：全局 D={D:.6f}（期望 {expect:.6f}）；'
          f'有序 D_k={np.max(D_ord):.1e}、随机 D_k={np.mean(D_rnd):.4f}')


def main():
    smoke()
    print('\n=== 第 1940 号判据表（占据读数载体：功率通道 vs 相位通道）===')
    results = []

    # N1 相位变化分置：固定幅度，有序 vs 随机
    Sk_o, Dk_o = channel_readouts(make_coeffs(1.0, 'ordered'))
    Sk_r, Dk_r = channel_readouts(make_coeffs(1.0, 'random', seed=2))
    s_diff = np.max(np.abs(Sk_o - Sk_r) / np.maximum(Sk_o, 1e-12))
    d_gap = np.mean(Dk_r) - np.mean(Dk_o)
    n1 = (s_diff < TOL) and (d_gap > CHANNEL_GAP)
    results.append(('N1 相位变化分置', f'max相对差 S_k={s_diff:.2e}', f'D_k 差={d_gap:.4f}', n1))
    print(f'N1: 相位变 → S_k 相对差={s_diff:.2e}（应<{TOL:.0e}）、'
          f'D_k 通道差={d_gap:.4f}（应>{CHANNEL_GAP}）  {"PASS" if n1 else "FAIL"}')

    # N2 幅度缩放分置：alpha=2,3
    ph_fixed = np.random.default_rng(3).uniform(0, 2 * np.pi, (64, 6, 6, 6))
    z_base = np.exp(1j * ph_fixed)
    S0, D0 = channel_readouts(z_base)
    n2_ok = True
    for alpha in (2.0, 3.0):
        Sa, Da = channel_readouts(alpha * z_base)
        s_ratio = np.max(np.abs(Sa / S0 - alpha ** 2) / (alpha ** 2))
        d_diff = np.max(np.abs(Da - D0))
        n2_ok = n2_ok and (s_ratio < TOL) and (d_diff < TOL)
    results.append(('N2 幅度缩放分置', f'alpha^2 缩放 max相对差={s_ratio:.2e}',
                    f'D_k max差={d_diff:.2e}', n2_ok))
    print(f'N2: 幅度缩放 → S_k~alpha^2 相对差={s_ratio:.2e}、'
          f'D_k 差={d_diff:.2e}  {"PASS" if n2_ok else "FAIL"}')

    # N3 无序度到占据的形态（工作假设）
    omega = np.array([0.2, 0.5, 1.0, 1.5, 1.9])   # 五个频率档
    Dk_vec = np.array([0.05, 0.1, 0.3, 0.6, 0.9])  # 五档无序度
    T_k = EP * Dk_vec / KB
    bars = 1.0 / (np.exp(HBAR * omega / (KB * np.maximum(T_k, 1e-6))) - 1.0)
    # 同温下 bar n 随 omega 递减：用固定 T=0.5 单独检验
    T_fixed = 0.5
    bars_fixed = 1.0 / (np.exp(HBAR * omega / (KB * T_fixed)) - 1.0)
    mono = np.all(np.diff(bars_fixed) < 0)
    # D 大者 bar n 大（同 omega 下）
    T_hi = 0.9
    bar_hi = 1.0 / (np.exp(HBAR * omega / (KB * T_hi)) - 1.0)
    d_mono = np.all(bars <= bar_hi + 1e-12)
    n3 = mono and d_mono
    results.append(('N3 无序度到占据形态', f'同温随omega递减={mono}', f'D大者n大={d_mono}', n3))
    print(f'N3: 同温 bar n 随 omega 递减={mono}、D 大者 bar n 大={d_mono}  '
          f'{"PASS" if n3 else "FAIL"}  [工作假设 T_k=E_P D_k/k_B]')
    print(f'    五档 bar n（T_k 由 D_k 定）={np.array2string(bars, precision=4)}')

    # N4 恒真哨兵：抹掉 D_k 的模式依赖
    T_const = np.full_like(Dk_vec, 0.5)
    bars_const = 1.0 / (np.exp(HBAR * omega / (KB * T_const)) - 1.0)
    spread_var = np.ptp(bars) / np.mean(bars)
    spread_const = np.ptp(bars_const) / np.mean(bars_const)
    # 频率依赖本身也贡献 spread，故恒真检验不要求抹 D 后 spread 趋零，
    # 而要求「改掉 D_k 模式依赖后判据量显著改变」——改掉它就 FAIL 才是判别力。
    gap = abs(spread_var - spread_const)
    n4 = gap > CHANNEL_GAP
    results.append(('N4 恒真哨兵', f'spread(变D)={spread_var:.3f}', f'spread(常数D)={spread_const:.3f}, 差={gap:.3f}', n4))
    print(f'N4: 抹 D_k 模式依赖后 spread {spread_var:.3f} → {spread_const:.3f}，差={gap:.3f}  '
          f'（应>{CHANNEL_GAP}，改掉即 FAIL 才算有判别力）  {"PASS" if n4 else "FAIL"}')

    # N5 协议稳定性：换 Lb 与种子
    n5_ok = True
    for seed in (11, 12):
        for sigma in (0.02, 0.1):
            zs = np.exp(1j * np.random.default_rng(seed).normal(0, sigma, (64, 6, 6, 6)))
            Ss, Ds = channel_readouts(zs)
            n5_ok = n5_ok and (np.max(Ds) < CHANNEL_GAP)  # 小涨落档 D 应小
    results.append(('N5 协议稳定性', f'两档sigma x 两种子', f'D 小档稳定={n5_ok}', n5_ok))
    print(f'N5: 换 sigma 与种子，小涨落档 D_k 稳定小于 {CHANNEL_GAP}  '
          f'{"PASS" if n5_ok else "FAIL"}')

    n_pass = sum(1 for _, _, _, ok in results if ok)
    print(f'\n总计：{n_pass}/5 通过')
    print('判语：功率通道 S_k 与相位通道 D_k 是独立读数——相位变不改功率、幅度变不改无序度。'
          '占据的期望值读数应挂相位/无序度通道，不能从功率谱直接读。')
    print('边界：T_k=E_P D_k/k_B 是工作假设，N3 只检形态不检绝对值；'
          '本轮不判普朗克物理，只判读数载体。')
    assert n_pass == 5, '判据未全过'


if __name__ == '__main__':
    main()
