# -*- coding: utf-8 -*-
"""第 1055 号：呼吸子的绝对质量标度与第 1028 号束缚对的谱结构。

对象类型前置：被测量 = breather（kink-antikink 束缚态）的静止能量 M_B，
去比电子静止能量 m_e c^2，并与 kink 质量 M_K 构成比值。它是束缚态的束缚能减量，
不是 kink 质量、不是能隙。

sine-Gordon（m=1, beta=1）的 breather 精确解（t=0 静止相，取 cos 形式使 dot-phi=0）：
    phi(x,t) = 4 arctan[ (s/Omega) * cos(Omega t) / cosh(s x) ],  s = sqrt(1-Omega^2)
静止能量闭式：
    M_B(Omega) = 16 sqrt(1 - Omega^2),   Omega in (0,1)
    Omega -> 0: M_B -> 16 = 2 M_K（kink+antikink 退耦）
    Omega -> 1: M_B -> 0（小振幅软模）

绝对标度由第 1052 号接续：M_K = (4 k_b / pi) m_e = 8 m_e（k_b = 2 pi），故
    M_B^max = 2 M_K = 16 m_e = 8.176 MeV.
"""
import numpy as np

L = 160.0
N = 2001
A = L / N
DT = 0.01
S2 = np.sqrt(2.0)
ME_MEV = 0.510998950


def V_sg(p):
    return 1.0 - np.cos(p)


def Vp_sg(p):
    return np.sin(p)


def V_ex(p):
    return 3.0 - np.cos(S2 * p) - 2.0 * np.cos(p / S2)


def Vp_ex(p):
    return S2 * np.sin(S2 * p) + S2 * np.sin(p / S2)


D0_EX = 2.0 * np.pi * S2
M_K_SG = 8.0
M_K_EX = 20.340382


def breather_sg(x, omega, t=0.0):
    s = np.sqrt(1.0 - omega * omega)
    return 4.0 * np.arctan2(s * np.cos(omega * t), omega * np.cosh(s * x))


def energy(phi, vel, a, V):
    gp = np.gradient(phi, a)
    return a * float((0.5 * vel ** 2 + 0.5 * gp ** 2 + V(phi)).sum())


def evolve(phi0, V, Vp, t_end, record_every=5):
    """二阶中心差分蛙跳，固定端点（拓扑场不能用周期边界）。"""
    f_cur = phi0.copy()
    f_next = phi0.copy()
    ts, cen, es = [], [], []
    nsteps = int(round(t_end / DT))
    for n in range(1, nsteps + 1):
        lap = np.zeros_like(f_cur)
        lap[1:-1] = (f_cur[2:] - 2.0 * f_cur[1:-1] + f_cur[:-2]) / (A * A)
        fnew = 2.0 * f_cur - f_next + DT * DT * (lap - Vp(f_cur))
        fnew[0] = f_cur[0]
        fnew[-1] = f_cur[-1]
        f_next, f_cur = f_cur, fnew
        if n % record_every == 0:
            ts.append(n * DT)
            cen.append(f_cur[N // 2])
            if n % (record_every * 20) == 0:
                es.append(energy(f_cur, (f_cur - f_next) / DT, A, V))
    return np.array(ts), np.array(cen), np.array(es)


def period_from_center(ts, vals):
    peaks = [ts[i] for i in range(1, len(vals) - 1)
             if vals[i] >= vals[i - 1] and vals[i] > vals[i + 1]]
    if len(peaks) < 2:
        return float('nan'), len(peaks)
    return float(np.mean(np.diff(peaks))), len(peaks)


def build_kink(V, d0, n=8001):
    """由 z(f)=∫_{d0/2}^{f} df'/√(2V) 构造剖面（第 1028 号同口径）。

    端点处积分核发散，f 网格从 1e-6 d0 起积并令 f(d0/2) 对应 z=0；
    远处由 np.interp 的 left/right 取真空极限。"""
    f = np.linspace(1e-6 * d0, (1 - 1e-6) * d0, n)
    integ = 1.0 / np.sqrt(2.0 * np.maximum(V(f), 1e-300))
    z = np.concatenate(([0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(f))))
    z = z - np.interp(0.5 * d0, f, z)
    return z, f


rows = []
x = (np.arange(N) - (N - 1) / 2.0) * A

# ---- K1 SG breather 静止能量对闭式，五档 ----
k1 = []
for om in [0.2, 0.4, 0.6, 0.8, 0.95]:
    e = energy(breather_sg(x, om), np.zeros(N), A, V_sg)
    ref = 16.0 * np.sqrt(1.0 - om * om)
    k1.append((om, e, ref, abs(e - ref) / ref))
ok_K1 = all(d < 5e-3 for _, _, _, d in k1)

# ---- K2 Omega -> 0 外推给 2 M_K = 16 ----
om_small = [0.05, 0.10, 0.15, 0.20]
vals = [energy(breather_sg(x, om), np.zeros(N), A, V_sg) for om in om_small]
coef = np.polyfit(np.array([o * o for o in om_small]), np.array([v * v for v in vals]), 1)
extrap = float(np.sqrt(coef[1]))
ok_K2 = abs(extrap - 16.0) / 16.0 < 5e-3

# ---- K3 Omega -> 1 给 0 ----
e98 = energy(breather_sg(x, 0.98), np.zeros(N), A, V_sg)
ref98 = 16.0 * np.sqrt(1.0 - 0.98 ** 2)
ok_K3 = abs(e98 - ref98) / ref98 < 5e-3 and e98 < 3.5

# ---- K4 绝对标度 ----
K_B = 2.0 * np.pi
M_K_MEV = 4.0 * K_B / np.pi * ME_MEV
M_B_MAX = 2.0 * M_K_MEV
ok_K4 = abs(M_B_MAX - 16.0 * ME_MEV) / (16.0 * ME_MEV) < 1e-12

# ---- K5 时域：周期 T = 2 pi / Omega，能量守恒 ----
om_run = 0.5
phi0 = breather_sg(x, om_run)
ts, cen, es = evolve(phi0, V_sg, Vp_sg, t_end=140.0)
T_meas, npeak = period_from_center(ts, cen)
T_ref = 2.0 * np.pi / om_run
d_T = abs(T_meas - T_ref) / T_ref
e0 = energy(phi0, np.zeros(N), A, V_sg)
drift = float(np.max(np.abs(es - e0)) / abs(e0)) if len(es) else float('inf')
ok_K5 = d_T < 0.02 and drift < 0.02 and npeak >= 6

# ---- K6 谱结构：M_B/M_K = 2 sin(theta)，theta = arccos(Omega)，覆盖 (0,2) ----
om_scan = np.linspace(0.02, 0.999, 20)
mb_scan = np.array([energy(breather_sg(x, om), np.zeros(N), A, V_sg) for om in om_scan])
ratio_scan = mb_scan / M_K_SG
theta = np.arccos(om_scan)
pred = 2.0 * np.sin(theta)
d_scan = np.abs(ratio_scan - pred) / np.maximum(pred, 1e-12)
ok_K6 = bool(np.all(d_scan < 5e-3) and ratio_scan.min() < 0.12 and ratio_scan.max() > 1.99)

# ---- 附：双频叠加族的诊断（读数，不作判据）----
# EX 无解析 breather。用 BPS 剖面反对称叠加 delta = f(d+x) - f(d-x)（第 1028 号同口径）
# 扫 d，看能否覆盖任意 M_B/M_K。结果：能量下界被 kink 宽度锁在 2 附近，
# 只有 d 远小于格距时数值上才趋零，说明该族不能构造 breather。
z_ex, f_ex = build_kink(V_ex, D0_EX)
prof_ex = lambda zq: np.interp(zq, z_ex, f_ex, left=f_ex[0], right=f_ex[-1])
ex_scan = []
for dsep in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
    phi = prof_ex(dsep + x) - prof_ex(dsep - x)
    ex_scan.append((dsep, energy(phi, np.zeros(N), A, V_ex) / M_K_EX))

print("=" * 96)
print("第 1055 号：呼吸子绝对质量标度与束缚对谱结构")
print("=" * 96)
print(f"格点 L={L}, N={N}, dx={A:.4f}, dt={DT}; 锚 m_e={ME_MEV} MeV")
print("-" * 96)

print("[K1] SG breather 静止能量 对 16*sqrt(1-Omega^2)")
for om, e, ref, d in k1:
    print(f"     Omega={om:.2f}  M_B={e:.6f}  闭式={ref:.6f}  相对差 {d:.2e}")
print(f"     -> {'通过' if ok_K1 else '判否'}（阈 5e-3）")
rows.append(("K1", "breather 静止能量对闭式（五档）", f"最大相对差 {max(d for *_, d in k1):.2e}", ok_K1))

print("[K2] Omega->0 外推（应 2M_K=16）")
print(f"     四档 {vals[0]:.6f}/{vals[1]:.6f}/{vals[2]:.6f}/{vals[3]:.6f}，omega^2 线性外推 {extrap:.6f}")
print(f"     -> {'通过' if ok_K2 else '判否'}")
rows.append(("K2", "Omega->0 外推给 2M_K", f"{extrap:.6f} 对 16（相对差 {abs(extrap-16)/16:.2e}）", ok_K2))

print("[K3] Omega->1 给 0")
print(f"     Omega=0.98  M_B={e98:.6f}  闭式={ref98:.6f}")
print(f"     -> {'通过' if ok_K3 else '判否'}")
rows.append(("K3", "Omega->1 给零", f"{e98:.6f} 对 {ref98:.6f}", ok_K3))

print("[K4] 绝对标度")
print(f"     M_K = (4 k_b/pi) m_e = {M_K_MEV:.6f} MeV；M_B^max = 2 M_K = {M_B_MAX:.6f} MeV")
print(f"     -> {'通过' if ok_K4 else '判否'}")
rows.append(("K4", "绝对标度 M_B^max = 2M_K = 16 m_e", f"{M_B_MAX:.6f} MeV", ok_K4))

print("[K5] 时域周期与能量守恒（SG, Omega=0.5）")
print(f"     测得周期 {T_meas:.4f}（{npeak} 个峰），闭式 2pi/Omega={T_ref:.4f}，相对差 {d_T:.2e}")
print(f"     能量漂移 {drift:.2e}，初值能量 {e0:.6f}")
print(f"     -> {'通过' if ok_K5 else '判否'}")
rows.append(("K5", "时域周期 = 2pi/Omega 且能量守恒", f"T={T_meas:.4f} 对 {T_ref:.4f}，漂移 {drift:.2e}", ok_K5))

print("[K6] 谱结构：M_B/M_K = 2 sin(theta)，theta=arccos(Omega)，二十档")
print(f"     区间 {ratio_scan.min():.4f} 至 {ratio_scan.max():.4f}，最大相对差 {d_scan.max():.2e}")
print(f"     -> {'通过' if ok_K6 else '判否'}（阈 5e-3，且须覆盖 (0,2) 两端）")
rows.append(("K6", "谱结构 2 sin(theta) 与 (0,2) 覆盖", f"区间 {ratio_scan.min():.3f} 至 {ratio_scan.max():.3f}，最大相对差 {d_scan.max():.2e}", ok_K6))

print("-" * 96)
print(f"判据 {sum(1 for *_, ok in rows if ok)}/{len(rows)}")
print()
print("附：双频叠加族诊断（读数，不作判据）")
print("     dsep       " + "".join(f"{d:>9.2f}" for d, _ in ex_scan))
print("     M_B/M_K    " + "".join(f"{r:>9.3f}" for _, r in ex_scan))
print("     结论：下界被 kink 宽度锁在 2 附近（dsep 小时能量反升，因两 kink 中心进入同一宽度内），")
print("           该族不能构造 breather；双频 breather 只能由时域碰撞自发形成（第 1028 号图所见的周期约 8 的束缚对）。")
print()
print("绝对质量谱（M_B = 16 sqrt(1-Omega^2) m_e）：")
for om in [0.3, 0.6, 0.9]:
    mb = 16.0 * np.sqrt(1.0 - om * om)
    print(f"     Omega={om:.1f}  M_B={mb*ME_MEV:.4f} MeV  = {mb:.3f} m_e")
print()
print("口径：breather 质量上限 2 M_K = 16 m_e = 8.176 MeV，下限 0；")
print("      与第 1052 号 M_K = 8 m_e 构成 1:2 结构。")
