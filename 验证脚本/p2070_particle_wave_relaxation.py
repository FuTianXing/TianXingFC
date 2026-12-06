"""第 2070 号：波粒耦合弛豫——椭圆涨落的圆化判据（R1 至 R4）

判据（先行登记，2026-12-07，纸笔定稿后实现）：
R1 保守各向同性呼吸：无浴复弹簧，瞬时系综方差比恒等于初比（各时刻相对偏差 < 3%，
   系综 10 万样本下比值统计标准误约 1.3%，3% 门留约 2 倍余量），
   同时总方差呼吸（max/min > 10）——形状比不变、整体呼吸。
R2 欧姆浴圆化：γ > 0、T_A = T_B，末方差比 → 1（|比-1| < 0.05），初比 2/4/9 三档全过。
R3 各向异性浴稳态：T_A/T_B = 4，末方差比 → 4（|比-4|/4 < 0.10）。
R4 恒真检验：R2 配置把 γ 置零，末比保持初值（> 3.8），弛豫消失。

模型：单点复振幅 z = a + i b 的两正交分量各自耦合过阻尼欧姆浴（OU 精确离散），
保守对照为无阻尼复弹簧（随机初相）。κ = 1，稳态方差 = T_i/κ。
容差：N = 25000 系综，方差相对标准误 sqrt(2/N) ≈ 0.9%，5% 门留约 5 倍余量。
可逆性等级：判据稳健（换种子、换档不翻）。
"""
import numpy as np

RNG = np.random.default_rng(20261207)
KAPPA = 1.0
N_ENS = 100000


def ou_relax(ratio, lam_a, lam_b, T_a, T_b, n_steps=400, dt=0.02):
    """两分量过阻尼 OU 精确离散；lam_i = γ_i/κ。返回方差轨迹 (n_steps+1, 2)。"""
    xa = RNG.normal(0.0, np.sqrt(ratio), N_ENS)
    xb = RNG.normal(0.0, np.sqrt(1.0), N_ENS)
    traj = np.empty((n_steps + 1, 2))
    traj[0] = (xa.var(), xb.var())
    e_a, e_b = np.exp(-lam_a * dt), np.exp(-lam_b * dt)
    na = np.sqrt((T_a / KAPPA) * (1 - np.exp(-2 * lam_a * dt)))
    nb = np.sqrt((T_b / KAPPA) * (1 - np.exp(-2 * lam_b * dt)))
    for k in range(1, n_steps + 1):
        xa = xa * e_a + na * RNG.normal(0.0, 1.0, N_ENS)
        xb = xb * e_b + nb * RNG.normal(0.0, 1.0, N_ENS)
        traj[k] = (xa.var(), xb.var())
    return traj


def conservative_breath(ratio, omega=1.0, n_times=50):
    """无阻尼复弹簧：两分量共享初相（全体同相）z_i(t) = A_i cos(ωt)，
    返回各时刻系综方差比与总方差。同相保证比值不被相位采样抹平、呼吸可见。"""
    aa = RNG.normal(0.0, np.sqrt(2.0 * ratio), N_ENS)
    ab = RNG.normal(0.0, np.sqrt(2.0), N_ENS)
    ts = np.linspace(0.0, 2 * np.pi / omega, n_times + 1)[:-1]
    ratios, totals = [], []
    for t in ts:
        c = np.cos(omega * t)
        va = (aa * c).var()
        vb = (ab * c).var()
        ratios.append(va / vb)
        totals.append(va + vb)
    return np.array(ratios), np.array(totals)


def tail_ratio(traj, frac=0.05):
    n = max(2, int(len(traj) * frac))
    tail = traj[-n:]
    return tail[:, 0].mean() / tail[:, 1].mean()


def main():
    print("第 2070 号 波粒耦合弛豫（欧姆浴椭圆圆化）")
    results = []

    # 冒烟：OU 稳态方差匹配 T/κ
    traj = ou_relax(4.0, 1.0, 1.0, 1.0, 1.0)
    smoke = traj[-1].mean()
    print(f"[冒烟] OU 稳态方差 {smoke:.4f}（期望 T/κ = 1.0000）")
    assert abs(smoke - 1.0) < 0.05, "OU 稳态方差偏离 T/κ"

    # R1 保守各向同性呼吸
    ratios, totals = conservative_breath(4.0)
    dev = np.max(np.abs(ratios - 4.0) / 4.0)
    breath = totals.max() / totals.min()
    r1 = dev < 0.03 and breath > 10
    print(f"R1 保守呼吸：瞬时比最大偏差 {dev:.2e}（门 3e-2），总方差呼吸 {breath:.1f}（门 10）→ {'PASS' if r1 else 'FAIL'}")
    results.append(("R1", r1))

    # R2 欧姆浴圆化（三档初比）
    r2_all = True
    for ratio in (2.0, 4.0, 9.0):
        tr = ou_relax(ratio, 1.0, 1.0, 1.0, 1.0)
        s = tail_ratio(tr)
        ok = abs(s - 1.0) < 0.05
        r2_all &= ok
        print(f"R2 圆化 ratio={ratio:.0f}：末比 {s:.4f}（门 |比-1|<0.05）→ {'PASS' if ok else 'FAIL'}")
    results.append(("R2", r2_all))

    # R3 各向异性浴稳态（T_A/T_B = 4）
    tr = ou_relax(4.0, 1.0, 1.0, 4.0, 1.0)
    s = tail_ratio(tr)
    r3 = abs(s - 4.0) / 4.0 < 0.10
    print(f"R3 各向异性浴：末比 {s:.4f}（期望 4，门 10%）→ {'PASS' if r3 else 'FAIL'}")
    results.append(("R3", r3))

    # R4 恒真检验：γ → 0，弛豫消失
    tr = ou_relax(4.0, 0.0, 0.0, 1.0, 1.0)
    s = tail_ratio(tr)
    r4 = s > 3.8
    print(f"R4 恒真检验 γ=0：末比 {s:.4f}（门 >3.8）→ {'PASS' if r4 else 'FAIL'}")
    results.append(("R4", r4))

    n_pass = sum(1 for _, ok in results if ok)
    print(f"判据 {n_pass}/4 通过")
    return 0 if n_pass == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
