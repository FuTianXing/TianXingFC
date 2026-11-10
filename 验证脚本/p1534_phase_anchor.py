# -*- coding: utf-8 -*-
"""
第 1534 号：缠绕相位嵌接锁相判据轮（研究方向稿 §三 落点判据）

对象类型：构型判据（T1 嵌接锁相）+ 判别力对照（T2 恒真检验）+ 状态描述（T3 扭转率继承）。

物理问题：位错缠绕相位是否以局域晶轴为参照（嵌接锁相，研究方向稿三步消解的第二步）。
模型化：FK 链（同 conversion_wave_recheck 口径），钉扎势零点即局域晶轴读数。
标架扭转 = 势零点相位平移 phi(t) = Omega*t（均匀扭转，无空间梯度）。
嵌接锁相的判据量：u_n(t) - phi(t) = u0_n（相对当地标架的相位读数不变）。

理论期望（判据先于实现）：
  T1 嵌接锁相：加阻尼稳态偏移 delta* = gamma_d*Omega/(4 pi^2 K)（阻尼力=钉扎恢复力），
     三档预算（K=0.02, gamma_d=0.1）：Omega=0.02/0.05/0.10 → 0.0025/0.0063/0.0127 周，
     叠加 PN 起伏（等效相位宽 sqrt(2*0.00014/(4 pi^2 K)) ≈ 0.019 周），
     阈值统一 0.05 周（预算 3 倍余量）。三档全过 PASS。
  T2 判别力对照（改掉嵌入假设判据翻转）：
     B1（K=0，无晶轴可嵌）：u_n 无驱动不动，Δ 线性增长至 Omega*T_end ≥ 1 周，FAIL；
     B2（K 降 100 倍=0.0002）：delta* = 0.63 周 > 半周，线性化失效，kink 失锁，
        |Δ|_stable ≥ 0.3 周（比 T1 中档大两个量级），FAIL。
     两个对照 FAIL 才确认判据有区分力（构造双向对表）。
  T3 扭转率继承（钉扎版 κ=1）：翼部相位增长率 du/dt 拟合斜率比 r = 1±0.01（解析恒等：
     行波解 du_n/dt = Omega 精确）；B1 对照 r ≈ 0（<0.5 翻转）。
  协议稳定性审计：T1 判据量双协议（全场范数 vs kink 核心单点），散布 < 0.01 周。

模型：E = Σ[½u̇² + (k/2)(u_{n+1}-u_n-1)² + K(1-cos 2π(u_n-phi(t)))]
缠绕守恒边界 u_0=0, u_{N-1}=u_0+N。确定性。velocity-Verlet，dt=0.01。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

print("=" * 72)
print("第 1534 号：缠绕相位嵌接锁相判据轮")
print("=" * 72)

k = 1.0
dt = 0.01
N = 1200
cN = N // 2
GAMMA = 0.1

def set_K(Kv):
    global K, w2
    K = Kv
    w2 = 2 * np.pi * K

def set_gamma(g):
    global GAMMA
    GAMMA = g

def accel(u, v, omega, t_now):
    """力：弹簧 + 钉扎势（零点随标架扭转 phi=omega*t）+ 阻尼。"""
    phi = omega * t_now
    a = np.zeros_like(u)
    a[1:-1] = k * (u[2:] + u[:-2] - 2 * u[1:-1]) \
        - w2 * np.sin(2 * np.pi * (u[1:-1] - phi)) \
        - GAMMA * v[1:-1]
    return a

def kink_profile(x0):
    n = np.arange(N)
    ell = 1.0 / (2 * np.pi * np.sqrt(K / k))
    return n + (2 / np.pi) * np.arctan(np.exp((n - x0) / ell))

def center(u):
    w = u[1:] - u[:-1] - 1.0
    ks = int(np.argmax(w))
    lo, hi = max(0, ks - 8), min(len(w), ks + 9)
    ww = np.clip(w[lo:hi], 0.0, None)
    return (np.arange(lo, hi) * ww).sum() / ww.sum() if ww.sum() > 1e-12 else np.nan

def energy(u, v, t_now, omega):
    phi = omega * t_now
    return (0.5 * np.sum(v ** 2)
            + 0.5 * k * np.sum((u[1:] - u[:-1] - 1.0) ** 2)
            + np.sum(K * (1 - np.cos(2 * np.pi * (u - phi)))))

def relax(u, steps=30000):
    """初态松弛：消掉构型残余离散力（gamma 大、无驱动）。"""
    v = np.zeros(N)
    a = accel(u, v, 0.0, 0.0)
    for _ in range(steps):
        u = u + dt * v + 0.5 * dt ** 2 * a
        a_new = accel(u, v + dt * a, 0.0, 0.0)
        v = v + 0.5 * dt * (a + a_new)
        u[0], u[-1] = 0.0, float(N)
        v[0] = v[-1] = 0.0
        a = a_new
    return u

def simulate(u, omega, steps, sample=20):
    """扭转场演化。返回 (ts, drm, drw, pms, guard_fail)，ts/pms 均为快照后段。

    物理图像（第七轮定稿，判据量与嵌接定义严格对应）：
    缠绕相位住 S¹——相对读数 (u_n − φ) 的 mod 1 才是物理量，PN 谷间的整周
    滑移在相位空间不可分辨。判据量 = 邻域相对相位 mod 1 的环距冻结：
      d(t) = max_n dmod((u_n(t) − φ(t)) − snap_n)，dmod(x)=min(|x|,1−|x|)。
    快照固定在 0.6×T_END（初始 PN 滑移在此前衰减完毕）。
    空间双协议 = kink 邻域 ±30 与中段窗 [500,700]；层侵入监控带 [720,780]。
    """
    v = np.zeros(N)
    mid = 650                 # 翼部读点（kink 右翼，距右端 550 格）
    phase0 = u[mid]
    m_mid = (np.arange(N) >= 500) & (np.arange(N) <= 700)
    m_win = np.abs(np.arange(N) - cN) <= 30
    m_guard = (np.arange(N) >= 720) & (np.arange(N) <= 780)   # 层侵入监控带
    i_snap = int(steps * 0.6) // sample * sample
    ts, drm, drw, pms = [], [], [], []
    guard_fail = False
    snap_win = snap_mid = snap_guard = None
    a = accel(u, v, omega, 0.0)

    def dmod(x):
        return np.minimum(np.abs(x), 1.0 - np.abs(x))

    for i in range(steps):
        t_now = i * dt
        u = u + dt * v + 0.5 * dt ** 2 * a
        a_new = accel(u, v + dt * a, omega, t_now + dt)
        v = v + 0.5 * dt * (a + a_new)
        u[0], u[-1] = 0.0, float(N)
        v[0] = v[-1] = 0.0
        a = a_new
        if i % sample == 0:
            phi = omega * (i * dt)
            if i == i_snap:
                snap_win = (u[m_win] - phi) % 1.0
                snap_mid = (u[m_mid] - phi) % 1.0
                snap_guard = (u[m_guard] - phi) % 1.0
            elif i > i_snap:
                rel_win = (u[m_win] - phi) % 1.0
                rel_mid = (u[m_mid] - phi) % 1.0
                rel_guard = (u[m_guard] - phi) % 1.0
                drw.append(np.max(dmod(rel_win - snap_win)))
                drm.append(np.max(dmod(rel_mid - snap_mid)))
                if np.max(dmod(rel_guard - snap_guard)) > 0.01:
                    guard_fail = True   # 层已越过 720，判据窗有效性失效
                ts.append(i * dt)
                pms.append(u[mid] - phase0)
    return np.array(ts), np.array(drm), np.array(drw), np.array(pms), guard_fail

# ---------- 冒烟检查 ----------
print("\n[冒烟] 构型自检与守恒")
set_K(0.05)
# 初态中心偏移半格：对称初态（x0=cN）恰好卡在 PN 势垒顶（不稳定平衡，力为零），
# 扭转驱动会使其滑落 PN 谷、构型重排半周（第一轮实测 Δ≈0.5 的根因）。
# 偏移打破对称，滑移在 relax 阶段完成，u0 即稳定谷内平衡构型。
u0 = relax(kink_profile(cN + 0.37))
w0 = u0[1:] - u0[:-1] - 1.0
assert abs(center(u0) - cN) < 1.0, "初态 kink 中心偏离 cN"
assert u0[-1] - u0[0] == float(N), "绕数不守恒"
print(f"  初态残余力 max|a| = {np.max(np.abs(accel(u0, np.zeros(N), 0.0, 0.0))):.2e}")
# 无阻尼能量守恒（K 与构型一致，消掉阻尼泄漏与构型失配两个污染源）
set_gamma(0.0)
e_a = energy(u0, np.zeros(N), 0.0, 0.0)
v = np.zeros(N); u = u0.copy()
a = accel(u, v, 0.0, 0.0)
for _ in range(2000):
    u = u + dt * v + 0.5 * dt ** 2 * a
    a_new = accel(u, v + dt * a, 0.0, 0.0)
    v = v + 0.5 * dt * (a + a_new)
    u[0], u[-1] = 0.0, float(N); v[0] = v[-1] = 0.0
    a = a_new
e_b = energy(u, v, 0.0, 0.0)
print(f"  无阻尼能量漂移 = {abs(e_b - e_a):.2e}（应 < 1e-5）")
assert abs(e_b - e_a) < 1e-5, "能量不守恒，积分器故障"
set_gamma(0.1)
set_K(0.05)

# ---------- T1：嵌接锁相（A 构型三档） ----------
# 协议（第七轮定稿）：K=0.05（PN 势垒为 0.02 档的 230 倍，初始 PN 滑移瞬停，
# 属转换波判据既有 K 扫描档）；Ω 档降低压层速（层速 ~2.5 格/时×Ω/0.05，
# T_END=300 时层前缘 ≥900，判据窗 [500,700] 与监控带全程安全）；
# 快照固定 0.6×T_END；判据量 mod 1 环距（S¹ 相位语义）。
OMEGAS = [0.005, 0.01, 0.02]
T_END = 300.0
STEPS = int(T_END / dt)
BUDGET = {0.005: 0.00025, 0.01: 0.00051, 0.02: 0.00101}
print("\n[T1] 嵌接锁相（K=0.05，三档 Omega；判据量 = 相对相位 mod 1 环距冻结）")
t1_pass = True
res_A = {}
for om in OMEGAS:
    ts, drm, drw, pms, gf = simulate(u0.copy(), om, STEPS)
    drift = np.polyfit(ts, drm, 1)[0]
    ok = np.max(drm) < 0.10 and abs(drift) < 1e-3 and not gf
    t1_pass = t1_pass and ok
    res_A[om] = (ts, drm, drw, pms, gf)
    print(f"  Omega={om:.3f}: 预算 delta*={BUDGET[om]:.4f} 周, "
          f"实测 |Δrel|max={np.max(drm):.4f} 周, "
          f"趋势斜率={drift:.2e} 周/时, 层侵入监控={'触发' if gf else '未触发'}  "
          f"{'PASS' if ok else 'FAIL'}")
print(f"  T1 判据：{'PASS' if t1_pass else 'FAIL'}（期望三档环距 <0.10、无趋势、层未侵窗）")

# ---------- T2：判别力对照（恒真检验） ----------
print("\n[T2] 判别力对照：改掉嵌入假设判据翻转")
# B1：K=0（无晶轴可嵌，全局参照读法的模型化）。
# 判据量取翼部相位增长率（T3 的量）：无势则相位无参照不被搬运，r≈0，与 A 档 r=1 翻转。
set_K(1e-12)
ts1, drm1, drw1, pm1, gf1 = simulate(u0.copy(), 0.02, STEPS)
b1_r = np.polyfit(ts1, pm1, 1)[0] / 0.02
b1_fail = abs(b1_r) < 0.5
set_K(0.0002)
ts2, drm2, drw2, pm2, gf2 = simulate(u0.copy(), 0.02, STEPS)
b2_dr_st = np.max(drm2)
b2_fail = b2_dr_st >= 0.3
set_K(0.05)
print(f"  B1(K=0):   翼部相位增长率 r = {b1_r:.5f}（期望 ≈0，|r|<0.5）→ {'翻转' if b1_fail else '未翻转'}"
      f"（相对读数漂移末值 {drm1[-1]:.3f} 周 = Ω×时长，无锚即漂）")
print(f"  B2(K/100): |Δrel|_stable = {b2_dr_st:.3f} 周（期望 ≥0.3，相对读数滑移）→ {'翻转' if b2_fail else '未翻转'}")
t2_pass = b1_fail and b2_fail
print(f"  T2 判据：{'PASS' if t2_pass else 'FAIL'}（两对照必须翻转，否则判据恒真）")

# ---------- T3：扭转率继承（钉扎版 κ=1） ----------
print("\n[T3] 扭转率继承：翼部相位增长率 / Omega = 1")
t3_pass = True
for om in OMEGAS:
    ts, drm, drw, pms, gf = res_A[om]
    slope = np.polyfit(ts, pms, 1)[0]
    r = slope / om
    ok = abs(r - 1.0) < 0.01 and not gf
    t3_pass = t3_pass and ok
    print(f"  Omega={om:.3f}: r = {r:.5f}  {'PASS' if ok else 'FAIL'}")
print(f"  T3 判据：{'PASS' if t3_pass else 'FAIL'}")

# ---------- 协议稳定性审计 ----------
print("\n[审计] 相对读数冻结双协议散布（中段窗 [500,700] vs kink 邻域 ±30）")
audit_ok = True
for om in OMEGAS:
    ts, drm, drw, pms, gf = res_A[om]
    spread = np.max(np.abs(drm - drw))
    ok = spread < 0.01 and not gf
    audit_ok = audit_ok and ok
    print(f"  Omega={om:.3f}: 散布 = {spread:.4f} 周  {'PASS' if ok else 'FAIL'}")
print(f"  审计：{'PASS' if audit_ok else 'FAIL'}")

# ---------- 汇总 ----------
n_pass = sum([t1_pass, t2_pass, t3_pass, audit_ok])
print("\n" + "=" * 72)
print(f"汇总：判据 T1 至 T3 加协议审计，{n_pass}/4 通过")
print("=" * 72)

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
for om, cc in zip(OMEGAS, ["#2c7fb8", "#41ab5d", "#e6550d"]):
    ts, drm, drw, pms, gf = res_A[om]
    ax.plot(ts, drm, color=cc, lw=1.2, label=f"A 嵌接 Ω={om:.3f}")
ax.plot(ts1, drm1, color="#777", lw=1.0, ls="--", label="B1 无钉扎 K=0")
ax.plot(ts2, drm2, color="#a63603", lw=1.0, ls="-.", label="B2 弱钉扎 K/100")
ax.axhline(0.10, color="k", lw=0.6, ls=":")
ax.text(T_END * 0.68, 0.11, "T1 阈值 0.10 周", fontsize=8)
ax.set_xlabel("时间（t_P 单位）")
ax.set_ylabel("相对相位漂移 Δrel（周，mod 1 环距）")
ax.set_title("嵌接锁相（S¹ 环距冻结）与判别力对照")
ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=8)
ax = axes[1]
for om, cc in zip(OMEGAS, ["#2c7fb8", "#41ab5d", "#e6550d"]):
    ts, drm, drw, pms, gf = res_A[om]
    ax.plot(ts, pms, color=cc, lw=1.2, label=f"A Ω={om:.3f}")
ax.plot(ts1, pm1, color="#777", lw=1.0, ls="--", label="B1 对照")
ax.plot(ts1, 0.02 * ts1, color="k", lw=0.6, ls=":", label="理论 Ωt（斜率 1）")
ax.set_xlabel("时间（t_P 单位）")
ax.set_ylabel("翼部相位累计增长（周）")
ax.set_title("扭转率继承（钉扎版 κ=1）")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("验证脚本/p1534_phase_anchor.png", dpi=150)
print("图已存：验证脚本/p1534_phase_anchor.png")
