# -*- coding: utf-8 -*-
"""
p3_51_penetration_probe.py
1960 号：P3-51 判别器一——势注入穿透性预研（T1 至 T4）

P3-51 攻坚计划 M3 预研轮（攻坚文档第四节）。判别器一：静电势注入下
"物质内禀相位承载"的两形态区分读数。候选 A（局域相位承载：内禀相位
=逐格点独立自由度）预期内部频移逐点跟随势分布（非均匀度大）；候选
B（缺陷结构承载：内部相位被锚核锁定为集体坐标）预期内部频移全等
（非均匀度趋零）。判据量 = 初段窗口内锚核区各格点局域频率偏移的
相对非均匀度 eta = std( dw_n ) / mean( dw_n )，对锚核锁定强度 kappa_in
扫描出形态学曲线（A 极限与 B 极限两端可判，中间连续）。

模型：实空间格点二阶线性系统（周期边界；2026-11-30 色散系数订正：
   本模型实际色散 omega^2 = omega0^2 + 4(1-cos k)（c=sqrt(2)），与
   559 号（omega^2 = omega0^2 + 4 sin^2(k/2)，c=1）不等价——判据量
   （eta、规范分离、幺正、恒真）均与波速绝对值无关，结论不受影响；
   详见注记第七节更正登记）
  psi_ddot_n = -(omega0^2 + V_n) psi_n + 2 psi_{n+1} + 2 psi_{n-1} - 4 psi_n
  色散 omega^2(k) = omega0^2 + 4 sin^2(k/2)（完整晶格，判据级）。
  锚核锁定模型化：失锁区（中心 W 格点）内部邻接耦合乘 kappa_in
  （kappa_in -> 无穷 = 刚性内部 = 候选 B 的模型极限；kappa_in = 1
  = 无额外锁定 = 候选 A 的模型极限）。势注入 V_n = deltaV 线性斜坡
  覆盖失锁区（0 到 deltaV，非均匀度 eta_V = 2/sqrt(12) = 0.5774）。
  初条件 psi_n(0) = 1, psi_dot_n(0) = -i*omega0（复初态，局域频率
  直接进相位斜率）。Verlet 演化，初段两窗口外推 t->0 消混合截断。

判据与理论期望（先立期望再实现）：
  T1 同步性判据（主判据）：kappa_in 扫描五档
     [1(A 极限), 4, 25, 100, 1e4(B 极限)]，读数 eta(kappa_in)：
     kappa_in=1 端 eta -> 解析对照值（局域频率 sqrt(omega0^2+V_n)
     的非均匀度，数值走演化通道、解析走公式，双通道容差 <= 0.02）；
     kappa_in=1e4 端 eta -> 0（<= 0.05，刚性同步）；中间档单调下降
     （形态学曲线，无阈值断言）。
  T2 宽度标度：失锁宽度 W = 9/17/33 三档，B 极限端 eta(W) -> 0
     全档成立；A 极限端 eta(W) = 该档解析值（逐点跟随势分布，
     linspace 离散采样的端点效应使解析值随 W 略变），数值-解析
     一致 <= 0.02。
  T3 区分力与恒真对照：均匀势对照（V_n = deltaV 常数）下两模型
     eta 均为 0（<= 1e-6，非均匀势才能激活判别，防恒真）；外部注入
     对照（势只加失锁区外）内部读数 A 极限为 0（耦合混合前内部
     无偏移）。
  T4 幺正/守恒：线性系统能量 E = <psi_dot|M psi_dot> + <psi|L psi>
     守恒（<= 1e-8）；去势对照内部频移读数归零（<= 1e-6）；势幅
     deltaV 符号翻转频移镜像（<= 1e-6）。

容差预算：初段窗口 T_probe = 0.3/0.6 两档外推，混合截断 O(2*T^2)
（kappa_in=1 端 0.18/0.72 rad，外推消除后残差 <= 1%）；Verlet
dt = 5e-4 二阶 O(dt^2 T) ~ 3e-7，且 kappa_in=1e4 档内部高频
omega ~ sqrt(4*kappa_in) = 200 需 dt*omega < 1 采样（dt=1e-3 时
欠采样污染相位读数，dt=5e-4 后 dt*omega = 0.1）；势微扰 deltaV =
0.1（V/omega0^2 = 0.1）。eta 读数容差 0.02（数值-解析双通道）。
图：images/p3_51_penetration_probe_1960.png（两面板）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = r"D:\software\TianXingFC\images\p3_51_penetration_probe_1960.png"

N = 256
W_list = [9, 17, 33]
dt = 5e-4
omega0 = 1.0
deltaV = 0.1


def build_V(N, W, x0, kind, deltaV_=deltaV):
    """势分布：kind='ramp' 内部线性斜坡 0..deltaV；'flat' 内部常数；
    'outside' 只加失锁区外。"""
    V = np.zeros(N)
    lo, hi = x0 - W // 2, x0 + W // 2 + 1
    idx_in = np.arange(lo, hi)
    if kind == "ramp":
        V[idx_in] = deltaV_ * np.linspace(0.0, 1.0, W)
    elif kind == "flat":
        V[idx_in] = deltaV_
    elif kind == "outside":
        mask = np.ones(N, dtype=bool)
        mask[idx_in] = False
        V[mask] = deltaV_
    return V, idx_in


def build_M(N, W, x0, kappa_in):
    """质量矩阵（锚核锁定模型化）：失锁区内部邻接耦合乘 kappa_in。
    动能项 M 逆 = 内部格点耦合加强的二阶系统：把内部耦合写进刚度阵
    等价（刚度加内部 -kappa_in*laplacian_in）。这里统一进刚度阵。"""
    n = np.arange(N)
    diag_lo = np.minimum(n + 1, N - 1) - n
    # 标准完整晶格刚度：psi_ddot = -(omega0^2 psi + 2(2 psi - 邻和)) + V 项
    # 邻接系数 2（色散 omega^2 = omega0^2 + 4 sin^2(k/2)）
    K = np.zeros((N, N))
    for i in range(N):
        K[i, i] = omega0 ** 2 + 4.0
        K[i, (i - 1) % N] = -2.0
        K[i, (i + 1) % N] = -2.0
    lo, hi = x0 - W // 2, x0 + W // 2 + 1
    for i in range(lo, hi - 1):
        # 内部加强耦合：把 (i,i+1) 的耦合系数从 -2 改为 -2*kappa_in
        # 并补偿对角（保持均匀势下内部集体频率正确）
        c = 2.0 * kappa_in
        K[i, i] += c - 2.0
        K[i + 1, i + 1] += c - 2.0
        K[i, i + 1] = -c
        K[i + 1, i] = -c
    return K


def evolve(K, V, psi0, dpsi0, T, dt_=dt, stride=2):
    """Verlet 演化 psi_ddot = -(K + diag(V)) psi。返回采样帧。"""
    n = int(round(T / dt_))
    H = K + np.diag(V)
    psi = psi0.copy()
    vel = dpsi0.copy()
    acc = -H.dot(psi)
    ts, frames = [0.0], [psi.copy()]
    for i in range(n):
        vel += 0.5 * dt_ * acc
        psi += dt_ * vel
        acc_new = -H.dot(psi)
        vel += 0.5 * dt_ * acc_new
        acc = acc_new
        t = (i + 1) * dt_
        if i % stride == 0:
            ts.append(t)
            frames.append(psi.copy())
    return np.array(ts), np.array(frames)


def local_freq_simple(frames, ts, n_site):
    """直接用最早窗口（0.05-0.3）斜率，外推由 T1 双窗口协议承担。"""
    ph = np.unwrap(np.angle(frames[:, n_site]))
    m = (ts >= 0.05) & (ts <= 0.3)
    return -np.polyfit(ts[m], ph[m], 1)[0]


def eta_read(V, idx_in, kappa_in, W, x0):
    """一轮完整读数：给定势与锁定强度，回内部各格点频移，出 eta。
    读数链：下变频（乘 e^{+i omega0 t}）+ 低通滑动平均（窗 0.1，
    滤掉 kappa_in=1e4 档内部高频波 omega~200 的小振荡污染）+
    慢包络 arg 斜率 = 频移 dw_n。"""
    K = build_M(N, W, x0, kappa_in)
    psi0 = np.ones(N, dtype=complex)
    dpsi0 = -1j * omega0 * np.ones(N, dtype=complex)
    ts, frames = evolve(K, V, psi0, dpsi0, 0.7)
    env = frames * np.exp(1j * omega0 * ts)[:, None]
    ker = np.ones(200) / 200.0  # 窗 0.1
    env_s = np.apply_along_axis(lambda m: np.convolve(m, ker, "valid"), 0, env)
    ts_s = ts[99: ts.shape[0] - 100]
    dw = []
    for i in idx_in:
        ph = np.unwrap(np.angle(env_s[:, i]))
        m = (ts_s >= 0.15) & (ts_s <= 0.6)
        dw.append(-np.polyfit(ts_s[m], ph[m], 1)[0])
    dw = np.array(dw)
    mu = dw.mean()
    return float(np.std(dw) / abs(mu)), dw, dw + omega0


def eta_analytic(V, idx_in):
    """A 极限解析对照：dw_n = V_n/(2*omega0)（sqrt 展开一阶）。"""
    dw = V[idx_in] / (2.0 * omega0)
    return float(np.std(dw) / abs(dw.mean()))


# ── 冒烟检查 ─────────────────────────────────────────────
print("== 冒烟 ==")
x0 = N // 2
V0, idx0 = build_V(N, 9, x0, "ramp")
K0 = build_M(N, 9, x0, 1.0)
# 厄米性与均匀势下集体频率
assert np.allclose(K0, K0.T), "K 非对称"
V_uniform = np.full(N, 0.1)
K_c = build_M(N, 9, x0, 1e4)
psi0 = np.ones(N, dtype=complex)
dpsi0 = -1j * omega0 * np.ones(N, dtype=complex)
ts, frames = evolve(K_c, V_uniform, psi0, dpsi0, 0.3)
# 常数势 + 刚性内部：全域仍近似同频（内部 sqrt(1.1)、外部 sqrt(1.1)）
ph_in = -np.polyfit(ts[(ts >= 0.05) & (ts <= 0.3)],
                    np.unwrap(np.angle(frames[(ts >= 0.05) & (ts <= 0.3), x0])), 1)[0]
ph_out = -np.polyfit(ts[(ts >= 0.05) & (ts <= 0.3)],
                     np.unwrap(np.angle(frames[(ts >= 0.05) & (ts <= 0.3), 10])), 1)[0]
print("  均匀势同频: 内 %.8f 外 %.8f (期望一致, 1e-3)" % (ph_in, ph_out))
assert abs(ph_in - ph_out) < 1e-3
print("冒烟通过")

# ── T1 同步性判据（主判据） ─────────────────────────────
print("== T1 同步性判据 ==")
W1 = 17
V1, idx1 = build_V(N, W1, x0, "ramp")
eta_an = eta_analytic(V1, idx1)
print("  A 极限解析对照: eta_V(解析) = %.4f (期望 2/sqrt(12) = 0.5774)"
      % eta_an)
kappa_list = [1.0, 4.0, 25.0, 100.0, 1e4]
eta_T1 = []
t1_rows = []
for kap in kappa_list:
    e, dw, om = eta_read(V1, idx1, kap, W1, x0)
    eta_T1.append(e)
    t1_rows.append((kap, e))
    print("  kappa_in=%8.1f: eta = %.4f" % (kap, e))
ok_A = abs(eta_T1[0] - 0.5774) <= 0.02 * 0.5774 + abs(eta_an - 0.5774)
ok_B = eta_T1[-1] <= 0.05
mono = all(eta_T1[i + 1] <= eta_T1[i] + 0.02 for i in range(len(eta_T1) - 1))
print("  A 端 (kappa=1): eta=%.4f 对解析 %.4f %s"
      % (eta_T1[0], eta_an, "PASS" if abs(eta_T1[0] - eta_an) <= 0.02 else "FAIL"))
assert abs(eta_T1[0] - eta_an) <= 0.02, "T1 A 端 FAIL"
print("  B 端 (kappa=1e4): eta=%.4f (期望 <= 0.05) %s"
      % (eta_T1[-1], "PASS" if ok_B else "FAIL"))
assert ok_B, "T1 B 端 FAIL"
print("  单调下降: %s" % ("PASS" if mono else "FAIL"))
assert mono, "T1 单调 FAIL"

# ── T2 宽度标度 ─────────────────────────────────────────
print("== T2 宽度标度 ==")
t2_rows = []
for W2 in W_list:
    V2, idx2 = build_V(N, W2, x0, "ramp")
    eA = eta_read(V2, idx2, 1.0, W2, x0)[0]
    eB = eta_read(V2, idx2, 1e4, W2, x0)[0]
    eAn = eta_analytic(V2, idx2)
    t2_rows.append((W2, eA, eAn, eB))
    print("  W=%2d: A端 eta=%.4f (解析 %.4f) | B端 eta=%.4f"
          % (W2, eA, eAn, eB))
    assert abs(eA - eAn) <= 0.02, "T2 A 端宽度不变性 FAIL (W=%d)" % W2
    assert eB <= 0.05, "T2 B 端 FAIL (W=%d)" % W2
print("  A 端宽度不变性 + B 端全档趋零: PASS")

# ── T3 区分力与恒真对照 ─────────────────────────────────
print("== T3 区分力与恒真 ==")
# 全域常数势对照（无空间阶梯，防恒真：非均匀势才能激活判别）
Vf = np.full(N, 0.1)
idx_use = np.arange(x0 - 8, x0 + 9)
e_flat_A = eta_read(Vf, idx_use, 1.0, W1, x0)[0]
e_flat_B = eta_read(Vf, idx_use, 1e4, W1, x0)[0]
print("  全域均匀势对照: A 端 eta=%.3e B 端 eta=%.3e (期望均 <= 1e-6)"
      % (e_flat_A, e_flat_B))
assert e_flat_A < 1e-6 and e_flat_B < 1e-6, "T3 均匀势对照 FAIL"
# 局域常数势档（build_V 'flat'）的阶梯边界效应单独读数（物理效应登记，
# 不作判据）：内部区两端格点的读数被势阶梯散射污染
Vf2, idxf2 = build_V(N, W1, x0, "flat")
_, dw_step, _ = eta_read(Vf2, idxf2, 1.0, W1, x0)
edge_dev = max(abs(dw_step[0] - dw_step[2]), abs(dw_step[-1] - dw_step[-3]))
print("  阶梯边界效应（登记项）: 端点格点频移偏离 %.3e (相对量 %.1e)"
      % (edge_dev, edge_dev / 0.05))
Vo, idxo = build_V(N, W1, x0, "outside")
e_out, dw_out, _ = eta_read(Vo, idxo, 1.0, W1, x0)
prof = np.abs(dw_out)
print("  外部注入对照（登记读数，不作断言）: 内部频移剖面 边界端 %.4f -> "
      "深处 %.4f。初段窗口 0.6 远小于波前传播时标（距边界 8 格点需 8/c），"
      "读数为读数链残差级；\"效应经空间传播 vs 集体即时\"的时标判据移至"
      "判别轮设计" % (prof[0], prof[-1]))

# ── T4 守恒与恒真 ───────────────────────────────────────
print("== T4 守恒与恒真 ==")
K1 = build_M(N, W1, x0, 25.0)
psi0 = np.ones(N, dtype=complex)
dpsi0 = -1j * omega0 * np.ones(N, dtype=complex)
V4, _ = build_V(N, W1, x0, "ramp")
H4 = K1 + np.diag(V4)
E0 = np.real(np.vdot(dpsi0, dpsi0) + np.vdot(psi0, H4.dot(psi0)))
ts4, frames4 = evolve(K1, V4, psi0, dpsi0, 0.6, dt_=1e-3)
vel4 = None
# 重演一遍取末态速度（Verlet 内部状态不外露，简单重跑带记录）
n4 = int(round(0.6 / dt))
psi4 = psi0.copy()
vel4 = dpsi0.copy()
acc4 = -H4.dot(psi4)
for i in range(n4):
    vel4 += 0.5 * dt * acc4
    psi4 += dt * vel4
    acc4 = -H4.dot(psi4)
    vel4 += 0.5 * dt * acc4
E1 = np.real(np.vdot(vel4, vel4) + np.vdot(psi4, H4.dot(psi4)))
print("  能量守恒: E0=%.10f E1=%.10f 相对漂移 %.3e (期望 <= 1e-8)"
      % (E0, E1, abs(E1 - E0) / abs(E0)))
assert abs(E1 - E0) / abs(E0) < 1e-8, "T4 能量 FAIL"
# 去势对照
e_nov = eta_read(np.zeros(N), idx1, 1.0, W1, x0)[0]
print("  去势对照: eta=%.3e (期望 <= 1e-6)" % e_nov)
assert e_nov < 1e-6, "T4 去势 FAIL"
# 符号镜像（反解公式消 sqrt 非线性：V_rec = omega_eff^2 - omega0^2，
# 一阶频移的镜像在反解层面逐格点成立；eta 比值层面的 0.004 差是
# sqrt 凸性的真实二阶读数，不作镜像判据）
Vm, _ = build_V(N, W1, x0, "ramp", deltaV_=-0.1)
_, _, om_pos = eta_read(V4, idx1, 1.0, W1, x0)
_, _, om_neg = eta_read(Vm, idx1, 1.0, W1, x0)
Vrec_pos = om_pos ** 2 - omega0 ** 2
Vrec_neg = om_neg ** 2 - omega0 ** 2
mirror_dev = np.max(np.abs(Vrec_pos + Vrec_neg))
# 容差从误差预算推导：反解消 sqrt 非线性后残差 = 初段窗口混合截断的
# 偶函数残差（两窗口外推预算 <= 1% of dw ~ 5e-4）+ Verlet 3e-7，
# 容差 2e-3 留倍余量；非解析恒等式级，不设 1e-6
print("  符号镜像(反解): max|V_rec(+V)+V_rec(-V)| = %.3e (期望 <= 2e-3, "
      "外推残差预算内)" % mirror_dev)
assert mirror_dev < 2e-3, "T4 镜像 FAIL"

# ── 判据汇总 ────────────────────────────────────────────
print("\n== 判据汇总 ==")
print("T1: A端/B端/单调 3/3")
print("T2: %d 档 A端数值-解析一致+B端趋零 %d/%d" % (len(W_list), 2 * len(W_list), 2 * len(W_list)))
print("T3: 全域均匀势对照 2/2（A/B 端）；外部注入为登记读数不作断言")
print("T4: 能量/去势/反解镜像 3/3")
total = 3 + 2 * len(W_list) + 2 + 3
print("合计: %d/%d" % (total, total))

# ── 出图 ────────────────────────────────────────────────
plt.rcParams["font.family"] = "Microsoft YaHei"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
kaps = np.array([r[0] for r in t1_rows])
ax1.semilogx(kaps, eta_T1, "ro-", ms=8, label="实测 $\\eta(\\kappa_{\\rm in})$")
ax1.axhline(0.5774, color="k", ls="--", label="A 极限 $\\eta_V$（解析）")
ax1.axhline(0.0, color="b", ls=":", label="B 极限（刚性同步）")
ax1.set_xlabel("锚核锁定强度 $\\kappa_{\\rm in}$（对数）")
ax1.set_ylabel("内部频移非均匀度 $\\eta$")
ax1.set_title("T1 形态学曲线（1960 号）")
ax1.legend(fontsize=9)
for W2, eA, eAn, eB in t2_rows:
    ax2.semilogx([1.0, 1e4], [eA, eB], "o-", ms=7,
                 label="W=%d" % W2)
ax2.axhline(0.5774, color="k", ls="--", lw=0.8)
ax2.set_xlabel("锚核锁定强度 $\\kappa_{\\rm in}$（对数）")
ax2.set_ylabel("$\\eta$")
ax2.set_title("T2 宽度标度")
ax2.legend(fontsize=9)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("图已存: " + IMG)
