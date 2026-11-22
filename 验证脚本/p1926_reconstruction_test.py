#!/usr/bin/env python3
"""第 1926 号判据轮：统计功能桥重建条件判据。

判：全局复相干无序度 D 是否等于模式级 D_k 的按模式数加权平均
    D = (1/Nk) sum_k D_k ？ 另测按模式功率加权的备选重建。

对象类型前置：构型判据（对给定格点复振幅场取两个标量读数之差）。
期望（先于实现写下，可被实现推翻）：
  R0 均匀档：D≈0、模式平均≈0，重建差≈0；
  R1 平面波档：D≈1 而模式平均≈0，重建差≈1（判重建不成立）；
  R2 随机相位档：D≈1-1/sqrt(N^3)，模式平均≈1-1/sqrt(M)，差≈1/sqrt(M)；
  R3 小涨落档：g 加权差大、功率加权差小（两权重分叉）；
  R4 协议稳定：换 Lb 后 R2/R3 的差按 1/sqrt(M) 标度变化；
  R5 恒真对照：把 D_k 换成常数后差读数必须改变，否则判据恒真。

容差预算：统计采样标准差 ~1/sqrt(M)；数值地板 1e-12；
R1/R3 的判定阈 0.1（远大于统计涨落），R0 阈 1e-3。
"""
import sys
import numpy as np

sys.path.insert(0, '验证脚本/检验器')

N = 24
RNG = np.random.default_rng(1926)
NUM_FLOOR = 1e-12


def global_D(z):
    """全局复相干无序度：1 - |<z>| / sqrt(<|z|^2>)。"""
    m1 = np.mean(z)
    m2 = np.mean(np.abs(z) ** 2)
    if m2 < NUM_FLOOR:
        return 0.0
    return float(1.0 - abs(m1) / np.sqrt(m2))


def block_Dk(z, Lb):
    """子块系综 D_k：把平均载体从元相子换成子块。返回 (Lb,Lb,Lb) 的 D_k 图。"""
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


def readouts(z, Lb):
    D = global_D(z)
    Dk, zk = block_Dk(z, Lb)
    g_mean = float(np.mean(Dk))
    power = np.mean(np.abs(zk) ** 2, axis=0)
    psum = power.sum()
    pw_mean = float(np.sum(power * Dk) / psum) if psum > NUM_FLOOR else 0.0
    return {
        'D': D, 'g_recon': g_mean, 'pw_recon': pw_mean,
        'd_g': abs(D - g_mean), 'd_pw': abs(D - pw_mean),
        'M': (N // Lb) ** 3,
    }


def config_uniform():
    return np.full((N, N, N), 1.0 + 0j)


def config_plane_wave(Lb):
    """沿 x 方向、每块一个周期的平面波；k0*Lb=2π 使跨块同相。"""
    x = np.arange(N)
    return np.exp(2j * np.pi * x / Lb)[:, None, None] * np.ones((1, N, N))


def config_random_phase():
    ph = RNG.uniform(0, 2 * np.pi, (N, N, N))
    return np.exp(1j * ph)


def config_small_fluctuation(sigma=0.05):
    eps = RNG.normal(0, sigma, (N, N, N))
    return 1.0 + eps + 0j


def smoke():
    """冒烟：随机相位全局 D 对解析 1-1/sqrt(N^3)，并核 Parseval 量级。"""
    z = config_random_phase()
    D = global_D(z)
    expect = 1.0 - 1.0 / np.sqrt(N ** 3)
    ok = abs(D - expect) < 0.02
    print(f'SMOKE random-phase global D={D:.6f}, analytic~{expect:.6f}, ok={ok}')
    Lb = 6
    Dk, zk = block_Dk(z, Lb)
    # Parseval: 块内 sum|z|^2 = sum|zk|^2
    nb = N // Lb
    blocks = z.reshape(nb, Lb, nb, Lb, nb, Lb).transpose(0, 2, 4, 1, 3, 5).reshape(-1, Lb, Lb, Lb)
    lhs = np.sum(np.abs(blocks) ** 2)
    rhs = np.sum(np.abs(zk) ** 2)
    pok = abs(lhs - rhs) / lhs < 1e-10
    print(f'SMOKE Parseval rel-diff={abs(lhs-rhs)/lhs:.2e}, ok={pok}, Dk range=[{Dk.min():.3f},{Dk.max():.3f}]')
    return ok and pok


def main():
    if not smoke():
        print('SMOKE FAILED')
        return 1

    print('\n=== 主判据表（Lb=6, M=64） ===')
    Lb = 6
    rows = {}
    for name, z in [
        ('R0_uniform', config_uniform()),
        ('R1_plane_wave', config_plane_wave(Lb)),
        ('R2_random_phase', config_random_phase()),
        ('R3_small_fluct', config_small_fluctuation()),
    ]:
        r = readouts(z, Lb)
        rows[name] = r
        print(f'{name:18s} D={r["D"]:.5f} gRecon={r["g_recon"]:.5f} '
              f'pwRecon={r["pw_recon"]:.5f} |d_g|={r["d_g"]:.5f} |d_pw|={r["d_pw"]:.5f} M={r["M"]}')

    print('\n=== R4 协议稳定：换 Lb（随机相位） ===')
    for lb in (4, 6, 8):
        r = readouts(config_random_phase(), lb)
        print(f'Lb={lb} M={r["M"]:4d} |d_g|={r["d_g"]:.5f} '
              f'1/sqrt(M)={1/np.sqrt(r["M"]):.5f} ratio={r["d_g"]*np.sqrt(r["M"]):.4f}')

    print('\n=== R4b 协议稳定：小涨落的两种权重（换 Lb） ===')
    for lb in (4, 6, 8):
        r = readouts(config_small_fluctuation(), lb)
        print(f'Lb={lb} M={r["M"]:4d} d_g={r["d_g"]:.5f} d_pw={r["d_pw"]:.5f}')

    print('\n=== R5 恒真对照：把 D_k 换成常数 ===')
    z = config_random_phase()
    r0 = readouts(z, Lb)
    D = r0['D']
    Dk, zk = block_Dk(z, Lb)
    fake = np.full_like(Dk, 0.5)
    power = np.mean(np.abs(zk) ** 2, axis=0)
    fake_g = float(np.mean(fake))
    fake_pw = float(np.sum(power * fake) / power.sum())
    changed = (abs(fake_g - r0['g_recon']) > 0.05) and (abs(fake_pw - r0['pw_recon']) > 0.05)
    print(f'real gRecon={r0["g_recon"]:.5f} -> fake={fake_g:.5f}; '
          f'real pwRecon={r0["pw_recon"]:.5f} -> fake={fake_pw:.5f}; changed={changed}')

    print('\n=== 判语 ===')
    # R0：均匀档重建差须近零
    r00 = rows['R0_uniform']
    print(f'R0 均匀档 |d_g|={r00["d_g"]:.2e} (阈 1e-3): {"PASS" if r00["d_g"]<1e-3 else "FAIL"}')
    # R1：平面波档重建差须显著
    r1 = rows['R1_plane_wave']
    print(f'R1 平面波 |d_g|={r1["d_g"]:.4f} (阈 0.1): {"PASS" if r1["d_g"]>0.1 else "FAIL"}')
    # R2：随机相位差须显著
    r2 = rows['R2_random_phase']
    print(f'R2 随机相位 |d_g|={r2["d_g"]:.4f} (阈 0.1): {"PASS" if r2["d_g"]>0.1 else "FAIL"}')
    # R3：两权重分叉须显著
    r3 = rows['R3_small_fluct']
    print(f'R3 小涨落 d_g={r3["d_g"]:.4f} d_pw={r3["d_pw"]:.4f} '
          f'分叉={r3["d_g"]-r3["d_pw"]:.4f} (阈 0.1): {"PASS" if (r3["d_g"]-r3["d_pw"])>0.1 else "FAIL"}')
    print(f'R5 恒真对照 changed={changed}: {"PASS" if changed else "FAIL"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
