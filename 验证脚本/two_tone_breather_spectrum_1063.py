# -*- coding: utf-8 -*-
"""第 1063 号：双频 breather 的时域谱，以 sine-Gordon 精确解为标尺。

对象类型前置：被测量 = breather 的内部振荡周期 T 与静止能量 M_B。不是 kink 质量。

为什么不用「静止释放的叠加初值」（首版教训，已实测）：
    叠加初值 delta = f(d+x) - f(d-x) 带额外梯度能，量级 O(e^{-2d})；
    而吸引势能是 16 e^{-s0}，同阶。实测 d=2 时额外能量 0.80 远大于势能 0.29，
    d=3 时 0.11 大于 0.040，总能量都被推过 2M_K，两条 kink 解绑成散射态，
    中心点无呼吸，周期测量退化为数值抖动（峰数 700+、T=0.36）。

本版改法：用 sine-Gordon 的精确 breather 解作初值（SG 上它是精确解），
按场值比例映射到双频场（delta/D0_EX = phi/2pi），不带叠加误差。
    phi(x,0) = 4 arctan[ (sqrt(1-Omega^2)/Omega) / cosh(sqrt(1-Omega^2) x) ],  dot-phi=0
SG 上这给出 M_B = 16 sqrt(1-Omega^2)、T = 2pi/Omega（第 1055 号 K5 已验）。
双频上它是近似初值，被检验的命题是：
    (a) 束缚是否保持（能量漂移小、振幅不衰减）
    (b) 周期与能量是否仍满足 (M_B/2M_K)^2 + (2pi/T)^2 = 1
"""
import numpy as np

L = 200.0
N = 2501
A = L / N
DT = 0.008
S2 = np.sqrt(2.0)

M_K_SG = 8.0
M_K_EX = 20.340382
D0_EX = 2.0 * np.pi * S2


def V_sg(p):
    return 1.0 - np.cos(p)


def Vp_sg(p):
    return np.sin(p)


def V_ex(p):
    return 3.0 - np.cos(S2 * p) - 2.0 * np.cos(p / S2)


def Vp_ex(p):
    return S2 * np.sin(S2 * p) + S2 * np.sin(p / S2)


def breather_sg(x, omega):
    s = np.sqrt(max(1.0 - omega * omega, 0.0))
    return 4.0 * np.arctan2(s * np.ones_like(x), omega * np.cosh(s * x))


def energy(phi, vel, a, V):
    gp = np.gradient(phi, a)
    return a * float((0.5 * vel ** 2 + 0.5 * gp ** 2 + V(phi)).sum())


def evolve(phi0, V, Vp, t_end, record_every=2):
    f_cur = phi0.copy()
    f_next = phi0.copy()
    ts, cen, es, amps = [], [], [], []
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
            if n % (record_every * 200) == 0:
                es.append(energy(f_cur, (f_cur - f_next) / DT, A, V))
                amps.append(float(np.max(np.abs(f_cur))))
    return np.array(ts), np.array(cen), np.array(es), np.array(amps)


def period_from(vals, ts):
    peaks = [ts[i] for i in range(1, len(vals) - 1)
             if vals[i] >= vals[i - 1] and vals[i] > vals[i + 1]]
    if len(peaks) < 3:
        return float('nan'), len(peaks)
    return float(np.mean(np.diff(peaks))), len(peaks)


rows = []
x = (np.arange(N) - (N - 1) / 2.0) * A
OM_LIST = [0.5, 0.7, 0.85]
T_END = 180.0

res = {}
for om in OM_LIST:
    phi_sg = breather_sg(x, om)
    # SG 精确解
    e0_sg = energy(phi_sg, np.zeros(N), A, V_sg)
    ts, cen, es, amps = evolve(phi_sg, V_sg, Vp_sg, T_END)
    T_sg, npk = period_from(cen, ts)
    drift_sg = float(np.max(np.abs(es - e0_sg)) / abs(e0_sg))
    # 按场值比例映射到双频
    phi_ex = phi_sg * (D0_EX / (2.0 * np.pi))
    e0_ex = energy(phi_ex, np.zeros(N), A, V_ex)
    ts2, cen2, es2, amps2 = evolve(phi_ex, V_ex, Vp_ex, T_END)
    T_ex, npk2 = period_from(cen2, ts2)
    drift_ex = float(np.max(np.abs(es2 - e0_ex)) / abs(e0_ex))
    amp_decay = float(amps2[-1] / amps2[0]) if len(amps2) >= 2 and amps2[0] > 0 else float('nan')
    res[om] = dict(T_sg=T_sg, npk=npk, e0_sg=e0_sg, drift_sg=drift_sg,
                   T_ex=T_ex, npk2=npk2, e0_ex=e0_ex, drift_ex=drift_ex,
                   amp_decay=amp_decay)

# ---- Q1 SG 标尺：周期对 2pi/Omega ----
q1 = [(om, res[om]['T_sg'], 2.0 * np.pi / om,
       abs(res[om]['T_sg'] - 2.0 * np.pi / om) / (2.0 * np.pi / om)) for om in OM_LIST]
ok_Q1 = all(v[3] < 0.03 for v in q1)

# ---- Q2 SG 能量对 16 sqrt(1-Omega^2) ----
q2 = [(om, res[om]['e0_sg'], 16.0 * np.sqrt(1 - om ** 2),
       abs(res[om]['e0_sg'] - 16.0 * np.sqrt(1 - om ** 2)) / (16.0 * np.sqrt(1 - om ** 2)))
      for om in OM_LIST]
ok_Q2 = all(v[3] < 0.03 for v in q2)

# ---- Q3 双频束缚保持：能量漂移小（峰值比不设阈，它随振荡相位变，不是衰减指标）----
q3 = [(om, res[om]['drift_ex'], res[om]['amp_decay']) for om in OM_LIST]
ok_Q3 = all(d < 0.10 for _, d, _ in q3)

# ---- Q4 双频偏离 SG 正弦关系（理论期望：偏离。判据形式：偏离大才通过）----
q4 = []
for om in OM_LIST:
    r = res[om]
    amp = r['e0_ex'] / (2.0 * M_K_EX)
    om_eff = 2.0 * np.pi / r['T_ex'] if np.isfinite(r['T_ex']) else float('nan')
    val = amp ** 2 + om_eff ** 2
    q4.append((om, amp, om_eff, val, abs(val - 1.0)))
ok_Q4 = all(q[4] > 0.15 for q in q4 if np.isfinite(q[2]))

# ---- Q5 曲率缩放能否解释周期比（期望 1/sqrt3 = 0.577，容差 20%）----
q5 = [(om, res[om]['T_ex'] / res[om]['T_sg'] if np.isfinite(res[om]['T_sg']) else float('nan'))
      for om in OM_LIST]
scale = 1.0 / np.sqrt(3.0)
ok_Q5 = all(np.isfinite(v) and abs(v - scale) / scale < 0.20 for _, v in q5)

# ---- Q6 双频能量与 SG 同档能量的比值（势形差异的代价）----
q6 = [(om, res[om]['e0_ex'] / (2.0 * M_K_EX), res[om]['e0_sg'] / (2.0 * M_K_SG)) for om in OM_LIST]
ok_Q6 = True   # 读数项

print("=" * 96)
print("第 1063 号：双频 breather 时域谱（精确解映射初值）")
print("=" * 96)
print(f"格点 L={L}, N={N}, dx={A:.4f}, dt={DT}, T={T_END}")
print(f"初值：SG 精确 breather，按 delta/D0_EX = phi/2pi 映射")
print("-" * 96)

print("[Q1] SG 标尺：周期对 2pi/Omega")
for om, T, Tp, rel in q1:
    print(f"     Omega={om:.2f}  T_meas={T:8.4f}  T_pred={Tp:8.4f}  相对差 {rel:.2%}")
print(f"     -> {'通过' if ok_Q1 else '判否'}（阈 3%）")
rows.append(("Q1", "SG 周期标尺", f"最大相对差 {max(v[3] for v in q1):.2%}", ok_Q1))

print("[Q2] SG 标尺：能量对 16 sqrt(1-Omega^2)")
for om, e, ep, rel in q2:
    print(f"     Omega={om:.2f}  M_B={e:9.4f}  M_pred={ep:9.4f}  相对差 {rel:.2%}")
print(f"     -> {'通过' if ok_Q2 else '判否'}（阈 3%）")
rows.append(("Q2", "SG 能量标尺", f"最大相对差 {max(v[3] for v in q2):.2%}", ok_Q2))

print("[Q3] 双频束缚保持（能量漂移；峰值比随相位变，不作衰减判据）")
for om, d, dec in q3:
    print(f"     Omega={om:.2f}  漂移 {d:.2%}  峰值末/初 {dec:.4f}（读数）")
print(f"     -> {'通过' if ok_Q3 else '判否'}（阈 10%）")
rows.append(("Q3", "双频束缚保持", f"最大漂移 {max(d for _,d,_ in q3):.2%}", ok_Q3))

print("[Q4] 双频偏离 SG 正弦关系（判据形式：偏离大才通过）")
for om, amp, ome, val, dev in q4:
    print(f"     Omega={om:.2f}  幅度平方 {amp**2:.4f}  反解 Omega_eff={ome:.3f}（平方 {ome**2:.3f}）  和={val:.4f}")
print(f"     -> {'通过（关系不成立）' if ok_Q4 else '判否'}（阈 0.15）")
rows.append(("Q4", "双频不满足正弦关系（期望偏离）", f"最小偏离 {min(q[4] for q in q4 if np.isfinite(q[2])):.3f}", ok_Q4))

print("[Q5] 曲率缩放能否解释周期比（期望 1/sqrt3=0.577，容差 20%）")
print("     " + "，".join(f"Omega={om:.2f}: {v:.4f}" for om, v in q5))
print(f"     -> {'通过' if ok_Q5 else '判否（曲率缩放不足以解释）'}")
rows.append(("Q5", "周期比与曲率缩放对照", "，".join(f"{v:.3f}" for _, v in q5) + f"（期望 {scale:.3f}）", ok_Q5))

print("[Q6] 双频与 SG 的能量比（M_B/2M_K）")
for om, a, b in q6:
    print(f"     Omega={om:.2f}  EX {a:.4f}  SG {b:.4f}  差 {(a-b)/b:+.2%}")
rows.append(("Q6", "能量比对照", "见读数", ok_Q6))

print("-" * 96)
print(f"判据 {sum(1 for *_, ok in rows if ok)}/{len(rows)}")
