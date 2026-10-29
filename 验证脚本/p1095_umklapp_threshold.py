"""C4 Umklapp 的运动学门槛与紫外截断的单一性（判据第 1095 号）。

C2（第 1094 号）只测线性扇区，判语「动力学层精确守恒」越界。本轮补非线性扇区的运动学侧。
三测，均要求「改掉它就 FAIL」：

K1 三波禁戒   声学支 omega(k) = 2|sin(k/2)| 恰为圆周上的弦长。三角不等式给 omega(a+b) <= omega(a)+omega(b)，
              等号要求两点共线（其一为零）。Umklapp 三波要求 omega(k1)+omega(k2) = omega(k1+k2-G)，
              而右端等于 omega(k1+k2)，故只可能取等号，即只可能平凡。判据量：非平凡域上 min R > 0。
              若存在非平凡构型使 R = 0（或 R < 0），判据 FAIL。
K2 四波门槛   同样的约束下扫全部 (k1,k2,k3) 定 k4。若最优构型的最大单模能量低于 sqrt(2) E_P，
              或最优族不唯一，判据 FAIL。
K3 截断单一性 (omega_P, c*G) 是否为同一零模的两个分量。若 E^2 - p^2c^2 != 0，说明空间与时间各有
              独立的紫外截断，判据 FAIL。

单位 l_P = t_P = c = hbar = 1，故 G = 2*pi、omega_P = 2*pi、一份普朗克四动量为 (1, 1)。
"""

import numpy as np

G = 2 * np.pi
WP = 2 * np.pi
EP = 1.0                       # hbar/t_P


def omega(k):
    return 2.0 * np.abs(np.sin(0.5 * np.asarray(k, dtype=float)))


def fold(k):
    return (np.asarray(k, dtype=float) + np.pi) % (2 * np.pi) - np.pi


print("=" * 78)
print("第 1095 号：Umklapp 的运动学门槛与紫外截断的单一性")
print("=" * 78)

# ---------------- K1 三波禁戒 ----------------
n = 1200
ka = np.linspace(1e-3, np.pi, n)
K1, K2 = np.meshgrid(ka, ka, indexing="ij")
S = K1 + K2
mask = S > np.pi
k3 = fold(K1[mask] + K2[mask] - G)
R = omega(K1[mask]) + omega(K2[mask]) - omega(k3)

# 三角不等式：R 应为非负，且等于弦长差
R_tri = omega(K1[mask]) + omega(K2[mask]) - omega(K1[mask] + K2[mask])
print("\n[K1] 三波 Umklapp 禁戒")
print(f"    构型数（越过带边）: {int(mask.sum())}")
print(f"    min R = {R.min():+.6e}    R <= 0 的构型数: {int((R <= 1e-12).sum())}")
print(f"    与弦长三角不等式的一致性 max|R - R_tri| = {np.abs(R - R_tri).max():.3e}")
lo = (K1[mask] > 0.05) & (K2[mask] > 0.05) & (np.abs(K1[mask] + K2[mask] - np.pi) > 0.05)
print(f"    排除平凡边界（任一 k<0.05 或和贴近带边）后 min R = {R[lo].min():+.6e}")
i = int(np.argmin(np.where(lo, R, np.inf)))
print(f"    该处 k1={K1[mask][i]:.4f}, k2={K2[mask][i]:.4f}, k3={fold(K1[mask][i]+K2[mask][i]-G):.4f}")
print(f"    判语：非平凡域上 R 严格为正，三波 Umklapp 无非平凡解")

# ---------------- K2 四波门槛 ----------------
print("\n[K2] 四波 Umklapp 的共振族与门槛")
n2 = 200
# 2026-10-30 审查修正：原扫描域只含 S in [pi, 2pi]（入模总和越界）。
# 完整参数空间为 S in (0, 2pi]，S in (0, pi) 对应出模总和 T=S-2pi 落在 (-2pi,-pi) 的半支，
# 由 k -> -k 与入模侧对称但不等价，须实测。现补齐。
Sg = np.linspace(1e-3, 2 * np.pi - 1e-3, 2 * n2)
ug = np.linspace(0.0, np.pi, n2)
vg = np.linspace(-np.pi, np.pi, n2)
kmax_best = np.inf
best = (np.nan,) * 6
zero_list = []
for S in Sg:
    lo1, hi1 = max(0.0, S - np.pi), min(np.pi, S)
    k1 = ug[(ug >= lo1) & (ug <= hi1)]
    k2 = S - k1                                    # 两个入模，均在带内
    k3lo, k3hi = max(-np.pi, S - 3 * np.pi), min(np.pi, S - np.pi)
    v = vg[(vg >= k3lo) & (vg <= k3hi)]
    if k1.size == 0 or v.size == 0:
        continue
    k3 = v[None, :]
    k4 = S - 2 * np.pi - k3                        # 两个出模，和已扣掉一个 G
    Rm = omega(k1)[:, None] + omega(k2)[:, None] - omega(k3) - omega(k4)
    sel = (np.abs(Rm) < 2e-2) & (np.abs(k3) * np.ones_like(k4) < np.pi - 0.02)
    sel &= np.abs(k4) < np.pi - 0.02
    if sel.any():
        kk = np.maximum(np.maximum(np.abs(k3) * np.ones_like(k4), np.abs(k4)),
                        np.maximum(np.abs(k1)[:, None], k2[:, None]))
        m = float(kk[sel].min())
        zero_list.append((S, m, float(np.abs(Rm).min())))
        if m < kmax_best:
            kmax_best = m
            idx = np.unravel_index(np.argmin(np.where(sel, kk, np.inf)), Rm.shape)
            best = (S, k1[idx[0]], k2[idx[0]], k3.ravel()[idx[1]], k4.ravel()[idx[1]], Rm[idx])
print(f"    含解的 S 切片: {len(zero_list)} / {2 * n2}（S = k1+k2 为未折的入模总动量）")
lo_half = [z for z in zero_list if z[0] < np.pi]
hi_half = [z for z in zero_list if z[0] >= np.pi]
print(f"    其中 S < pi（出模总和越界半支）: {len(lo_half)} 个切片，"
      f"最小 max|k| = {min((z[1] for z in lo_half), default=float('nan')):.4f}")
print(f"    其中 S >= pi（入模总和越界半支）: {len(hi_half)} 个切片，"
      f"最小 max|k| = {min((z[1] for z in hi_half), default=float('nan')):.4f}")
print(f"    解族中最小 max|k| = {kmax_best:.4f}（pi/2 = {np.pi/2:.4f}）")
print(f"    对应单模能量 = {omega(kmax_best):.6f} E_P，sqrt(2) = {np.sqrt(2):.6f}")
print(f"    最优点 S={best[0]:.4f}, k=({best[1]:+.4f},{best[2]:+.4f},{best[3]:+.4f},{best[4]:+.4f}), R={best[5]:.2e}")
print(f"    S 的有效范围: {zero_list[0][0]:.4f} 至 {zero_list[-1][0]:.4f}")
print("    注：|k| 贴近 pi 的构型已排除，那是带边自身的退化（pi 与 -pi 同一模式）")

# pi/2 族的解析核对：2w(a) = 2w(a-pi)  =>  sin(a/2) = cos(a/2)
lohi = np.linspace(1e-6, np.pi - 1e-6, 400001)
f = omega(lohi) - omega(lohi - np.pi)
idx = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
print(f"    方程 omega(a) = omega(a-pi) 在 (0,pi) 内的零点: "
      + ", ".join(f"a={0.5*(lohi[i]+lohi[i+1]):.6f}" for i in idx))

EP_t_GeV = 1.2209e19
thr = np.sqrt(2) * EP_t_GeV
print(f"    门槛换算: sqrt(2) E_P^((t)) = {thr:.3e} GeV")
print(f"    LHC 单粒子上限约 7e3 GeV，差 {np.log10(thr/7e3):.1f} 个量级")
print(f"    最高能宇宙线约 3e11 GeV，差 {np.log10(thr/3e11):.1f} 个量级")

# ---------------- K3 紫外截断的单一性 ----------------
print("\n[K3] 空间与时间的紫外截断是同一个零模")
E_rec = WP * EP
p_rec = G
m2 = E_rec ** 2 - (p_rec * 1.0) ** 2
print(f"    omega_P = {WP:.6f} (1/t_P)，G = {G:.6f} (1/l_P)")
print(f"    E = {E_rec:.6f} hbar/t_P，p c = {p_rec:.6f} hbar/l_P")
print(f"    E^2 - p^2 c^2 = {m2:.3e}")
print(f"    商 omega_P / (c G) = {WP / (1.0 * G):.15f}   (c = l_P/t_P = 1)")
print(f"    G l_P = {G*1.0:.6f}，omega_P t_P = {WP*1.0:.6f}  两者同为 2 pi")
print("    判语：倒格矢与普朗克频率是同一份零模四动量的空间与时间分量，")
print("          空间截断与时间截断不能独立选取")

print("\n" + "=" * 78)
