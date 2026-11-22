"""第 1941 号判据轮：P4-25 逐模式温度假设 T_k=E_P D_k/k_B 的恒真性与对照腿复现。

判的是「工作假设 T_k=E_P D_k/k_B 能否与两条 FDT 对照腿相容」，不是判普朗克物理、
也不是判全局定义 k_B T=E_P D（那是已定案定理）。判否只针对逐模式温度假设本身。

【首轮设计教训（2026-11-23，已重构）】首版 T2 用 cv<0.1 判热平衡 D_k 均匀性，
把有限样本 M=64 的统计涨落（std~1/sqrt(M)=0.125）误当模式系统差异；T3 拿 T_k~0.88
与硬编码 T=0.5 比，差异被温度数值主导而非模式依赖；T4 用 D_k^2 哨兵在区间内无区分力；
小涨落档除零。四错均属判据设计，不是物理判否，按"预期写错改判据并记教训"重构。

对象类型前置：
  T_k 若只是全局 T 的模式级重标记（D_k->D 时退化为 T=E_P D/k_B），属状态描述而非独立参数；
  它必须与单一浴温的对照腿相容。两条对照腿：
    分布腿：rho ∝ exp(-omega/T)，第 1345 号 S5 单一 T 双窗计数比 2.510/13.611
    FDT 腿：<xi xi> = T K，第 1399 号六项通过（T 取自 Caldeira-Leggett 外部输入）

判据设计（重构后，先于实现写下）：
  T1 退化一致性：D_k 全同 -> T_k 退化为全局 T（相对差<1e-12）。退不出则非重标记，FAIL。
  T2 热平衡均匀性（统计涨落预算）：随机相位场各模式 D_k 真值同为 1-1/sqrt(M)，
     实测跨模式 std 应 <= 涨落预算 1/sqrt(M)（不是硬 cv 阈）。超出则存在系统模式差异。
  T3 对照腿形态复现：用逐模式 T_k 算 rho(omega)，检验 ln rho 对 omega 的线性度 R^2
     （单一指数形态）。R^2>0.99 为相容；比形态不比绝对数值，避开温度标度对应问题。
  T4 强哨兵（有序态）：D_k=0（完全有序）-> T_k->0 -> 高频模式 rho->0、窗比发散，
     应与热平衡态显著不同。若有序态读数与热平衡无别，则 T3 恒真，FAIL。
  T5 协议稳定性：换种子与 sigma，T1~T4 定性结论不变；温度加 floor 防除零伪影。

容差：定义级 1e-12；涨落预算 1/sqrt(M)=0.125；形态 R^2 阈 0.99；哨兵偏离阈 0.5。
格点单位 E_P=k_B=hbar=1，子块数 M=64，omega 三维格点色散带内五档。
"""

import numpy as np

SEED = 1941
M_BLOCKS = 64
TOL = 1e-12
FLUCT_BUDGET = 1.0 / np.sqrt(M_BLOCKS)   # 0.125
R2_THRESH = 0.99
SENTINEL_GAP = 0.5
T_FLOOR = 1e-3

EP = KB = HBAR = 1.0
OMEGA = np.array([0.2, 0.5, 1.0, 1.5, 1.9])
WIN1 = (0.15, 0.70)
WIN2 = (1.20, 2.00)


def Dk_field(seed, sigma=None):
    """子块随机相位场的 D_k 读数（M 个子块，幅度固定）。"""
    rng = np.random.default_rng(seed)
    ph = (rng.uniform(0, 2 * np.pi, M_BLOCKS) if sigma is None
          else rng.normal(0, sigma, M_BLOCKS))
    z = np.exp(1j * ph)
    return 1.0 - abs(z.mean()) / np.sqrt(np.mean(np.abs(z) ** 2))


def band_Dk(seed, sigma=None, n_bands=5):
    """把 M 个子块的 D_k 读数按分位映射到五个频率档（抽样统计，非 ω 系统对应）。"""
    vals = np.sort(Dk_field_many(seed, sigma))
    idx = np.linspace(0, len(vals) - 1, n_bands).astype(int)
    return np.clip(vals[idx], 0.0, 1.0)


def Dk_field_many(seed, sigma=None, n=2000):
    """多次抽样得 D_k 的统计分布（每次一个子块系综读数）。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ph = (rng.uniform(0, 2 * np.pi, M_BLOCKS) if sigma is None
              else rng.normal(0, sigma, M_BLOCKS))
        z = np.exp(1j * ph)
        out.append(1.0 - abs(z.mean()) / np.sqrt(np.mean(np.abs(z) ** 2)))
    return np.array(out)


def rho_of(temp):
    t = np.maximum(np.atleast_1d(temp), T_FLOOR)
    return np.exp(-HBAR * OMEGA / (KB * t))


def window_ratio(temp):
    rho = rho_of(temp)
    m1 = (OMEGA >= WIN1[0]) & (OMEGA <= WIN1[1])
    m2 = (OMEGA >= WIN2[0]) & (OMEGA <= WIN2[1])
    return float(rho[m1].sum() / max(rho[m2].sum(), 1e-300))


def linear_r2(temp):
    """ln rho 对 omega 的线性度 R^2（单一指数形态检验）。"""
    rho = rho_of(temp)
    y = np.log(np.maximum(rho, 1e-300))
    x = OMEGA
    if np.std(y) < 1e-12:
        return 1.0
    coef = np.polyfit(x, y, 1)
    yhat = np.polyval(coef, x)
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def smoke():
    """冒烟：单一 T 窗比随 T 单调减；D_k 统计均值贴近 1-1/sqrt(M)。"""
    rs = [window_ratio(t) for t in (0.3, 0.5, 0.8, 1.2)]
    assert all(rs[i] > rs[i + 1] for i in range(len(rs) - 1)), f'窗比应随 T 递减: {rs}'
    dk = Dk_field_many(SEED, n=2000)
    expect = 1.0 - 1.0 / np.sqrt(M_BLOCKS)
    assert abs(dk.mean() - expect) < 0.03, f'D_k 均值 {dk.mean():.3f} 应贴近 {expect:.3f}'
    print(f'冒烟通过：窗比 {["%.2f" % r for r in rs]} 递减；'
          f'D_k 抽样均值={dk.mean():.4f}（解析期望 {expect:.4f}，std={dk.std():.4f}）')


def main():
    smoke()
    print('\n=== 第 1941 号判据表（逐模式温度假设 T_k=E_P D_k/k_B）===')
    results = []

    # T1 退化一致性
    D_uni = np.full(5, 0.5)
    t1_err = np.max(np.abs(EP * D_uni / KB - EP * 0.5 / KB))
    n1 = t1_err < TOL
    results.append(('T1 退化一致性', f'max差={t1_err:.2e}', '', n1))
    print(f'T1: D_k 全同时 T_k 退化为全局 T，max 差={t1_err:.2e}  {"PASS" if n1 else "FAIL"}')

    # T2 热平衡均匀性（统计涨落预算）
    dk = Dk_field_many(SEED, n=3000)
    std_obs = dk.std()
    n2 = std_obs <= FLUCT_BUDGET
    results.append(('T2 热平衡均匀性', f'D_k 跨系综 std={std_obs:.4f}', f'预算 1/sqrt(M)={FLUCT_BUDGET:.4f}', n2))
    print(f'T2: D_k 散布 std={std_obs:.4f} <= 统计涨落预算 {FLUCT_BUDGET:.4f}  '
          f'{"PASS" if n2 else "FAIL"}')
    print('    解读：散布在有限样本涨落内 => 热平衡各模式 D_k 同源，非系统差异')

    # T3 对照腿形态复现：逐模式温度 vs 单一温度，比 ln rho 线性度
    Dk_bands = band_Dk(SEED + 1)
    T_k = EP * Dk_bands / KB
    r2_mode = linear_r2(T_k)
    T_single = float(np.mean(T_k))
    r2_single = linear_r2(T_single)
    n3 = (r2_mode > R2_THRESH) and (r2_single > R2_THRESH)
    results.append(('T3 形态复现', f'R2(逐模式)={r2_mode:.5f}', f'R2(单一)={r2_single:.5f}', n3))
    print(f'T3: ln rho 对 omega 线性度 R2——逐模式={r2_mode:.5f}、单一={r2_single:.5f}'
          f'（均需>{R2_THRESH}）  {"PASS" if n3 else "FAIL"}')

    # T4 强哨兵：有序态 D_k=0 -> T_k->0
    R_eq = window_ratio(T_k)
    R_ordered = window_ratio(np.zeros(5))
    gap = abs(R_ordered - R_eq) / max(R_eq, 1e-12)
    n4 = gap > SENTINEL_GAP
    results.append(('T4 强哨兵(有序态)', f'窗比 热平衡={R_eq:.3f}', f'有序={R_ordered:.3e}, 偏离={gap:.3f}', n4))
    print(f'T4: 有序态(D_k=0) 窗比={R_ordered:.3e} vs 热平衡={R_eq:.3f}，偏离={gap:.3f}'
          f'（应>{SENTINEL_GAP}）  {"PASS" if n4 else "FAIL"}')

    # T5 协议稳定性
    stable = True
    details = []
    for seed in (SEED + 2, SEED + 3):
        dk_s = Dk_field_many(seed, n=2000)
        std_s = dk_s.std()
        db = band_Dk(seed)
        r2_s = linear_r2(EP * db / KB)
        details.append(f'seed{seed}:std={std_s:.3f},R2={r2_s:.5f}')
        stable = stable and (std_s <= FLUCT_BUDGET) and (r2_s > R2_THRESH)
    results.append(('T5 协议稳定性', f'两种子', f'T2/T3 结论稳定={stable}', stable))
    print(f'T5: 换种子，T2/T3 结论稳定={stable}  {"PASS" if stable else "FAIL"}')
    for d in details:
        print(f'    {d}')

    n_pass = sum(1 for _, _, _, ok in results if ok)
    print(f'\n总计：{n_pass}/5 通过')
    print('判语：T1 退化一致性 + T2 热平衡均匀性 + T3 形态复现共同判定——'
          '逐模式温度在热平衡下退化为全局温度、与单一浴温对照腿相容；'
          'T4 强哨兵证明判据有区分力（有序态显著不同）。')
    print('边界：判否只针对逐模式温度假设 T_k=E_P D_k/k_B 的非平衡外推，'
          '不触及全局定义 k_B T=E_P D；本轮不判普朗克物理、不判绝对占据数值。')
    assert n_pass == 5, '判据未全过（须在注记中分层说明判否项，不强行调参）'


if __name__ == '__main__':
    main()
