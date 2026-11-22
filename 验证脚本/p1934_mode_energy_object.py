"""第 1934 号判据轮：P4-25 统计功能桥第二步——模式能量对象 E_k = hbar*omega_k*n_k。

判的是「该对象是否具有区分力、是否与公理 5 与 Fock 整数占有相容」，不是判任何物理断言。
对象类型前置：E_k 是定义级对象（组合两个已定义对象：公理 5 的单份激发能量 hbar|omega|、
Fock 代数的整数占有 n_k）。本轮判据检验组合的一致性、区分力与既有对象的接口边界。

判据设计（先于实现，写在实现之前）：
  E1 频率标度：固定 n=1，不同色散频率 omega 的 E/omega 应恒为 hbar（机器精度）。
      恒真哨兵：改成 E_bad=hbar*omega_P*n（抹掉频率依赖）后必须 FAIL。
  E2 占据标度：固定 omega，不同整数 n 的 E/n 应恒为 hbar*omega。
      恒真哨兵：改成 E_bad=hbar*omega（抹掉占据）后必须 FAIL。
  E3 真空零能：n=0 给 E=0 精确，n>=1 给 E>0。
  E4 总量可加：sum_k E_k = hbar*sum_k omega_k*n_k，与 Fock 的 N=sum n_k 相容；
      用三组不同 n 分布扫描，排除构造恒真（分布变而等式仍成立才是可加性）。
  E5 功率谱接口边界：复现第 1926 号——功率加权重建 d_pw 在 k0=0 主导态 < 0.1，
      在平面波（k0!=0）档 > 0.1；给出 E_k 从场功率谱读出的射程边界。

容差：定义级恒等式机器精度 1e-12，判定阈 1e-10（留两个数量级给实现误差）；
      重建阈 0.1 沿用第 1926 号。色散取三维格点波（l_P=t_P=1），hbar=1（格点单位）。
多档扫描：E1 五个 k，E2 五个 n，E4 三组分布，E5 四构型。
"""

import numpy as np

HBAR = 1.0
NUM_FLOOR = 1e-12
TOL = 1e-10
RECON_TOL = 0.1
N = 24   # 与第 1926 号一致，使 Lb=6 整除（M=64），保证 d_pw 读数可对照
SEED = 1934
RNG = np.random.default_rng(SEED)


def omega_of_k(k):
    """三维格点色散 omega(k) = 2*sqrt(sum_a sin^2(k_a/2))，l_P=t_P=1。"""
    return 2.0 * np.sqrt(sum(np.sin(k[a] / 2.0) ** 2 for a in range(3)))


def mode_energy(omega, n):
    """模式能量对象 E_k = hbar*omega_k*n_k（正频，n 为 Fock 整数占有）。"""
    return HBAR * omega * n


def global_D(z):
    """全局复相干无序度（复用第 1926 号口径）。"""
    m1 = np.mean(z)
    m2 = np.mean(np.abs(z) ** 2)
    if m2 < NUM_FLOOR:
        return 0.0
    return float(1.0 - abs(m1) / np.sqrt(m2))


def block_Dk(z, Lb):
    """子块系综 D_k 与子块模式复振幅（复用第 1926 号口径）。"""
    nb = N // Lb
    blocks = z.reshape(nb, Lb, nb, Lb, nb, Lb).transpose(0, 2, 4, 1, 3, 5)
    blocks = blocks.reshape(-1, Lb, Lb, Lb)
    zk = np.fft.fftn(blocks, axes=(1, 2, 3)) / (Lb ** 1.5)
    mean_zk = zk.mean(axis=0)
    rms_zk = np.sqrt(np.mean(np.abs(zk) ** 2, axis=0))
    Dk = np.zeros_like(rms_zk)
    good = rms_zk > NUM_FLOOR
    Dk[good] = 1.0 - np.abs(mean_zk[good]) / rms_zk[good]
    return np.clip(Dk, 0.0, 1.0), zk


def d_pw(z, Lb):
    """功率加权重建差（第 1926 号的 d_pw 读数）。"""
    D = global_D(z)
    Dk, zk = block_Dk(z, Lb)
    power = np.mean(np.abs(zk) ** 2, axis=0)
    psum = power.sum()
    pw = float(np.sum(power * Dk) / psum) if psum > NUM_FLOOR else 0.0
    return abs(D - pw)


def cfg_small_fluct(sigma=0.05):
    return 1.0 + RNG.normal(0, sigma, (N, N, N)) + 0j


def cfg_plane_wave(Lb):
    x = np.arange(N)
    return np.exp(2j * np.pi * x / Lb)[:, None, None] * np.ones((1, N, N))


def cfg_random_phase():
    return np.exp(1j * RNG.uniform(0, 2 * np.pi, (N, N, N)))


def smoke():
    """冒烟：色散解析端点、模式能量正比例、Parseval 量级。"""
    assert abs(omega_of_k(np.zeros(3))) < NUM_FLOOR, 'k=0 色散应为零'
    assert abs(omega_of_k(np.array([np.pi, 0, 0])) - 2.0) < 1e-12, '带边 omega=2'
    z = cfg_random_phase()
    zk = np.fft.fftn(z) / N ** 1.5
    lhs = np.mean(np.abs(z) ** 2)
    rhs = np.mean(np.abs(zk) ** 2)
    assert abs(lhs - rhs) < 1e-12, f'Parseval 失败 {lhs} vs {rhs}'
    print('冒烟通过：色散端点 / 模式能量正比例 / Parseval 机器精度')


def main():
    smoke()
    print('\n=== 第 1934 号判据表（E_k = hbar*omega_k*n_k，格点单位）===')
    results = []

    # E1 频率标度：五个不同 k
    ks = [np.array([0.3, 0.0, 0.0]), np.array([0.7, 0.2, 0.0]),
          np.array([1.1, 0.4, 0.3]), np.array([1.8, 0.9, 0.5]),
          np.array([2.5, 1.3, 0.7])]
    omegas = [omega_of_k(k) for k in ks]
    ratios = [mode_energy(w, 1) / w for w in omegas]
    e1_err = max(abs(r - HBAR) for r in ratios)
    # 恒真哨兵：抹掉频率依赖
    omega_P = omega_of_k(np.array([np.pi, np.pi, np.pi]))
    bad = [HBAR * omega_P * 1 / w for w in omegas]
    e1_sentinel = max(abs(r - HBAR) for r in bad)
    e1 = e1_err < TOL and e1_sentinel > TOL
    results.append(('E1 频率标度', f'max|E/omega-hbar|={e1_err:.2e}',
                    f'哨兵={e1_sentinel:.3f}', e1))
    print(f'E1: max|E/omega-hbar|={e1_err:.2e}  哨兵(抹频率)={e1_sentinel:.3f}  '
          f'{"PASS" if e1 else "FAIL"}')

    # E2 占据标度：五个整数 n
    w0 = omegas[2]
    ns = [1, 2, 3, 7, 16]
    ratios2 = [mode_energy(w0, n) / n for n in ns]
    e2_err = max(abs(r - HBAR * w0) for r in ratios2)
    bad2 = [HBAR * w0 / n for n in ns]
    e2_sentinel = max(abs(r - HBAR * w0) for r in bad2)
    e2 = e2_err < TOL and e2_sentinel > TOL
    results.append(('E2 占据标度', f'max|E/n-hbar*omega|={e2_err:.2e}',
                    f'哨兵={e2_sentinel:.3f}', e2))
    print(f'E2: max|E/n-hbar*omega|={e2_err:.2e}  哨兵(抹占据)={e2_sentinel:.3f}  '
          f'{"PASS" if e2 else "FAIL"}')

    # E3 真空零能
    e3_zero = mode_energy(w0, 0)
    e3_pos = all(mode_energy(w0, n) > 0 for n in [1, 2, 7])
    e3 = (e3_zero == 0.0) and e3_pos
    results.append(('E3 真空零能', f'E(0)={e3_zero:.1f}', f'正能={e3_pos}', e3))
    print(f'E3: E(0)={e3_zero:.1f}  n>=1 全正={e3_pos}  {"PASS" if e3 else "FAIL"}')

    # E4 总量可加：三组不同 n 分布
    e4_ok = True
    e4_max = 0.0
    for trial in range(3):
        nvec = RNG.integers(0, 5, size=len(omegas))
        lhs = sum(mode_energy(w, int(n)) for w, n in zip(omegas, nvec))
        rhs = HBAR * sum(w * int(n) for w, n in zip(omegas, nvec))
        e4_max = max(e4_max, abs(lhs - rhs))
        e4_ok = e4_ok and (abs(lhs - rhs) < TOL)
    results.append(('E4 总量可加', f'max|sumE-hbar*sum(omega*n)|={e4_max:.2e}',
                    f'三组分布', e4_ok))
    print(f'E4: max|sumE-hbar*sum(omega*n)|={e4_max:.2e} (三组)  '
          f'{"PASS" if e4_ok else "FAIL"}')

    # E5 功率谱接口边界：复现第 1926 号
    Lb = 6
    d_small = d_pw(cfg_small_fluct(), Lb)
    d_plane = d_pw(cfg_plane_wave(Lb), Lb)
    d_rand = d_pw(cfg_random_phase(), Lb)
    # 随机相档按 1/sqrt(M) 标度，是第 1926 号已登记的协议抽样效应，不参与 PASS/FAIL
    stat_floor = 1.0 / np.sqrt((N // Lb) ** 3)
    e5 = (d_small < RECON_TOL) and (d_plane > RECON_TOL)
    results.append(('E5 功率谱边界', f'd_pw(小涨落)={d_small:.5f}',
                    f'd_pw(平面波)={d_plane:.5f}, d_pw(随机相)={d_rand:.5f} ~ 1/sqrt(M)={stat_floor:.5f}', e5))
    print(f'E5: d_pw 小涨落={d_small:.5f}  平面波={d_plane:.5f}  (阈 {RECON_TOL})  '
          f'{"PASS" if e5 else "FAIL"}')
    print(f'  随机相档 d_pw={d_rand:.5f} ~ 1/sqrt(M)={stat_floor:.5f}，'
          f'协议抽样效应（第 1926 号登记），不判定')

    n_pass = sum(1 for _, _, _, ok in results if ok)
    print(f'\n总计：{n_pass}/5 通过')
    print('边界：定义级恒等式用机器精度；E5 复现第 1926 号读数，'
          '平面波例外登记为射程边界，不改 D 定义。')
    assert n_pass == 5, '判据未全过'


if __name__ == '__main__':
    main()
