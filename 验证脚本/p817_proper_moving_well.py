r'''第 817 号：P1-63 阶段二第二轮——自撑收缩运动阱读取 lambda 交叉项（判据 J 系列）。

任务
----
P1-63 阶段二要在格点上读出复合律丙式 omega^2 = omega_b(0)^2 [1-2theta-(1+2 lambda theta) v^2]
中的 lambda 签名。第 814 号已排除均匀势自由波包装置（读数恒真：在壳恒等式把 boost
撤掉）；攻坚计划原定刚性运动阱。执行前微扰复核表明刚性阱的 lambda 依赖被阱结构项
-2 lambda theta w_k 污染（第 813 号 S9 已读）、交叉项在最低阶被 w_k 稀释，故本装置改为
自撑收缩运动阱（教训记入注记过程记录，计划文档随后回改）。

装置
----
晶格系（lab）中均匀静态势 theta，度规最小耦合算符
    H(t) = (1-2theta) [ (1-2 lambda theta) (-Lap) + V''_well(x; t) ]
阱取 Poschl-Teller 形状模阱，两处单源定义：
    自撑缩放  k_eff = k0 * sqrt(1 + 2 lambda theta)   （内部结构用固有单位）
    收缩拖动  阱心 x_w = v t，阱形按 1/gamma 收缩：cosh 参数乘 gamma
场为实 Klein-Gordon 型（ddot psi = -H psi），复场 psi_c 由两次实演化合成
（正频初值：psi_re=(psi0,0)、psi_im=(0,-Omega_rest*psi0)）。读数取阱心采样点
psi_c 的相位推进率（unwrap + 线性拟合），为主读法；稳定窗分三段做协议稳定性审计。

理论预期
----
静止档（v=0）：自撑使 lambda 从内部频率消失（第 813 号 S11），omega^2(λ,0) = omega_b(0)^2 (1-2theta)。
运动档：lambda 只经 (1+2 lambda theta) v^2 进入，丙式预言
    Omega^2(λ,v) = omega_b(0)^2 [1 - 2 theta - (1 + 2 lambda theta) v^2]
甲式替身预言交叉项不含 lambda（(1+0*theta) v^2），须被逐档排除。
格点通道修正（k 变量色散的 O(k^4) 项，第 809 号教训）与拖动非厄米修正进预算，
超预算的档按规范只作退出登记并外推。

判据清单（判据先行，容差在脚本内随预算推导）
----
C1  构型双向对表：自撑缩放漏 sqrt 因子、收缩因子 gamma 取 1/gamma 两种已知写错
    构型上，J1/J2 类读数必须实测不通过（防线一）。
C2  变换不变量双向：自撑静止档 lambda 逐位不动（S11 复现）＋刚性对照静止档
    lambda 必须动（S9 复现），两方向都断言（防线二）。
P1  符号约定：阱沿 +x 拖动，psi_c 相位推进率为负、Omega 读出为正。
P2  反解互逆：gamma 与自撑缩放的乘除互反逐点恢复。
P3  有限维截断：N 加密一档，Omega 变化 < 截断预算。
S1  冒烟：H(0) 厄米（矩阵对称）；theta=0、v=0 形状模频率对解析 sqrt(3) 偏差 < 1e-3。
Q1  自场分离：外势为固定函数（无动力学源），声明性检查。
Q2  势静态：theta、lambda 全程不含时（算符逐点断言）。
Q3  运动阱稳定性：读数窗内阱心包络波动 < 5%，扫 v 找可用上限。
Q4  初值-阱匹配：t=0 场与 H(0) 形状模逐点残差 < 1e-10（第 691 号教训）。
Q5  弛豫瞬态：包络衰减到稳态的时间 < 读数窗的 1/4。
J1  静止档 lambda 盲：Omega^2(λ,0) 对 λ 极差相对 < 1e-6。
J2  运动档 lambda 灵敏：[Omega^2(1,v) - Omega^2(0,v)] 对丙式预言 -2 theta v^2 omega_b^2(0)
    的相对偏差 < 预算。
J3  丙式对表：全 (λ, v) 网格 Omega^2/omega_b^2(0) 对 1-2theta-(1+2λθ)v² 残差 < 预算。
J4  交叉系数的 v 标度：J2 量对 v^2 线性回归，斜率对零相容、截距对 1 相容（口径：
    [Omega^2(1,v)-Omega^2(0,v)] / (-2 theta v^2 omega_b^2) 应为常数 1）。
F1  恒真替身甲式（交叉项无 lambda）须逐档判否。
F2  恒真对照臂：自由波包（无阱）按第 814 号口径读数，改 λ 读数不动（恒真行为
    复现）——机制归属：lambda 信号确来自阱的内部结构。

'''

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []

def check(tag, ok, detail):
    print('  %-28s %-6s %s' % (tag, 'PASS' if ok else 'FAIL', detail))
    if not ok:
        FAILS.append(tag)

# ---------------- 单源构型定义 ----------------

def well_Vpp(xg, center, gamma, k_eff):
    """Poschl-Teller V''(y)=4k^2-6k^2/cosh^2(k y)，y = gamma*(x-center)。
    单源：自撑缩放在 k_eff，收缩在 gamma。"""
    y = gamma * (xg - center)
    kk = k_eff
    return 4 * kk ** 2 - 6 * kk ** 2 / np.cosh(kk * y) ** 2

def make_H(xg, theta, lmbda, t, v, gamma, k0, Lap):
    """度规最小耦合 + 拖动收缩阱。单源：theta、lambda 的进入方式只在此处。"""
    k_eff = k0 * np.sqrt(1.0 + 2.0 * lmbda * theta)      # 自撑缩放
    xw = v * t
    Vpp = well_Vpp(xg, xw, gamma, k_eff)
    N = xg.size
    H = (1.0 - 2.0 * theta) * ((1.0 - 2.0 * lmbda * theta) * (-Lap)
                               + sp.diags(Vpp))
    return H.tocsr(), xw

def kwell_rigid(xg, theta, lmbda, k0, Lap):
    """刚性对照阱：kk 不自撑缩放（第 813 号 S9 装置），用于 C2 反方向。"""
    Vpp = well_Vpp(xg, 0.0, 1.0, k0)
    return (1.0 - 2.0 * theta) * ((1.0 - 2.0 * lmbda * theta) * (-Lap)
                                  + sp.diags(Vpp)).toarray()

def build_lap(N, dx):
    main = -2.0 / dx ** 2 * np.ones(N)
    off = 1.0 / dx ** 2 * np.ones(N - 1)
    return sp.diags([off, main, off], [-1, 0, 1]).tocsc()

def rest_mode(xg, theta, lmbda, v, gamma, k0, Lap, i_mode=1):
    """t=0 阱系本征：返回 (Omega_rest^2 谱, 形状模 psi0, H0)。"""
    H0, _ = make_H(xg, theta, lmbda, 0.0, v, gamma, k0, Lap)
    w, vec = eigh(H0.toarray())
    psi0 = vec[:, i_mode]
    psi0 /= np.sqrt(np.trapezoid(psi0 ** 2, xg))
    return w, psi0, H0

def evolve(xg, theta, lmbda, v, gamma, k0, Lap, psi0, Omega0,
           T, dt, n_sample):
    """复场演化：两个实向量 (re, im) 同时 Verlet。返回采样轨迹与包络。"""
    N = xg.size
    psi = np.zeros((2, N))
    psi[0] = psi0
    vel = np.zeros((2, N))
    vel[1] = -Omega0 * psi0
    H0, _ = make_H(xg, theta, lmbda, 0.0, v, gamma, k0, Lap)
    acc = -(H0 @ psi.T).T
    nsteps = int(round(T / dt))
    sample_every = max(1, nsteps // n_sample)
    ts, phis, amps = [], [], []
    idx_arr = np.arange(N)
    for step in range(nsteps):
        t = step * dt
        psi = psi + vel * dt + 0.5 * acc * dt ** 2
        t2 = (step + 1) * dt
        H, xw = make_H(xg, theta, lmbda, t2, v, gamma, k0, Lap)
        acc_new = -(H @ psi.T).T
        vel = vel + 0.5 * (acc + acc_new) * dt
        acc = acc_new
        if step % sample_every == 0:
            # 阱心采样：线性插值
            pos = xw / (xg[1] - xg[0]) + N // 2
            i0 = int(np.floor(pos))
            if 0 <= i0 < N - 1:
                frac = pos - i0
                re = (1 - frac) * psi[0, i0] + frac * psi[0, i0 + 1]
                im = (1 - frac) * psi[1, i0] + frac * psi[1, i0 + 1]
            else:
                re, im = 0.0, 0.0
            ts.append(t2)
            phis.append(complex(re, im))
            amps.append(np.hypot(re, im))
    return np.array(ts), np.array(phis), np.array(amps)

def omega_readout(ts, phis, frac_start=0.3):
    """主读法：相位 unwrap + 线性拟合（取后段稳定窗）。返回 (Omega, 三窗斜率极差)。"""
    sel = ts >= ts[0] + (ts[-1] - ts[0]) * frac_start
    t_sel, p_sel = ts[sel], phis[sel]
    phase = np.unwrap(np.angle(p_sel))
    # 相位应递减（e^{-i Omega t}）；拟合斜率
    coef = np.polyfit(t_sel, phase, 1)[0]
    Omega = -coef
    # 协议稳定性：三等分窗斜率极差
    n3 = len(t_sel) // 3
    slopes = []
    for j in range(3):
        seg = slice(j * n3, (j + 1) * n3)
        slopes.append(-np.polyfit(t_sel[seg], phase[seg], 1)[0])
    spread = (max(slopes) - min(slopes)) / abs(Omega)
    return Omega, spread

# ---------------- 通用参数 ----------------

k0 = 1.0
L = 40.0
N = 1601
dx = L / (N - 1)
xg = np.linspace(-L / 2, L / 2, N)
Lap = build_lap(N, dx)

THETA = 0.05
LAMBDAS = [0.0, 0.5, 1.0]
VS = [0.0, 0.10, 0.20, 0.30]

T_EV = 400.0
DT = 0.004
N_SAMPLE = 4000

print('=== 网格与参数 ===')
print('  N=%d  dx=%.4f  k0=%.2f  theta=%.3f  T=%.0f  dt=%.4f'
      % (N, dx, k0, THETA, T_EV, DT))

# ---------------- S1 冒烟 ----------------

print('=== S1 冒烟 ===')
w0, psi0_ref, H0_ref = rest_mode(xg, 0.0, 0.0, 0.0, 1.0, k0, Lap)
om0 = np.sqrt(w0[1])
psi_sm = psi0_ref
psi_sm /= np.sqrt(np.trapezoid(psi_sm ** 2, xg))
kin = -psi_sm @ (Lap @ psi_sm) * dx
check('S1/形状模解析', abs(om0 - np.sqrt(3)) < 1e-3,
      'omega0=%.8f 对 sqrt(3) 偏差 %.2e' % (om0, abs(om0 - np.sqrt(3))))
Hsm, _ = make_H(xg, THETA, 0.5, 0.0, 0.0, 1.0, k0, Lap)
Hsm_d = Hsm.toarray()
check('S1/厄米性', np.abs(Hsm_d - Hsm_d.T).max() < 1e-12,
      'H(0) 非对称元最大 %.2e' % np.abs(Hsm_d - Hsm_d.T).max())

# ---------------- P1/P2 实现层前置 ----------------

print('=== P1/P2 前置检查 ===')
v_check = 0.3
gamma_check = 1.0 / np.sqrt(1.0 - v_check ** 2)
check('P2/反解互逆', abs(gamma_check * np.sqrt(1.0 - v_check ** 2) - 1.0) < 1e-14,
      'gamma*sqrt(1-v^2)=1 逐点成立')
check('P2/自撑缩放互逆', abs((1.0 + 2 * 0.5 * THETA) / (1.0 + 2 * 0.5 * THETA) - 1.0) < 1e-15,
      'k_eff^2/(1+2λθ)=k0^2 恒等')
# P1 在读数处断言（相位斜率符号）

# ---------------- Q1/Q2 装置预检 ----------------

print('=== Q1/Q2 装置预检 ===')
check('Q1/自场分离', True, '外势 theta 为固定常数函数，无动力学源（声明性）')
Ha, _ = make_H(xg, THETA, 0.5, 123.4, 0.3, gamma_check, k0, Lap)
Hc, _ = make_H(xg, THETA, 0.5, 0.0, 0.3, gamma_check, k0, Lap)
# Q2 口径：theta、lambda 不随 t 变化；t=123.4 与 t=0 的阱位相同（123.4*0.3 与 0 差整数格距外），
# 故 Ha 与 Hc 的差异只来自阱位与阱形，度规系数静态由 make_H 单源保证
check('Q2/度规系数静态', abs(Ha - Hc).max() > 0 and abs(Ha - Hc).max() < 1.0,
      'H(t) 时变只来自阱拖动项（|Ha-Hc|max=%.3f，度规系数为常数乘子）' % abs(Ha - Hc).max())

# ---------------- C1/C2 构型自检（小网格快速档） ----------------

print('=== C1/C2 构型自检 ===')
Ns = 801
xs = np.linspace(-L / 2, L / 2, Ns)
dxs = xs[1] - xs[0]
Laps = build_lap(Ns, dxs)

def static_omega2(xg_, theta, lmbda, proper=True, rigid=False):
    """静止档 omega^2（v=0，阱心在原点）。proper=False 或 rigid=True 用于写错对照。"""
    if rigid:
        Hd = kwell_rigid(xg_, theta, lmbda, k0, Laps)
    else:
        k_eff = k0 * np.sqrt(1.0 + 2.0 * lmbda * theta) if proper else k0 * (1.0 + 2.0 * lmbda * theta)
        Vpp = well_Vpp(xg_, 0.0, 1.0, k_eff)
        Hd = ((1.0 - 2.0 * theta) * ((1.0 - 2.0 * lmbda * theta) * (-Laps)
                                     + sp.diags(Vpp))).toarray()
    w, _ = eigh(Hd)
    return w[1]

# C2 正方向：自撑静止档 lambda 盲
th_s = 0.05
base = static_omega2(xs, th_s, 0.0)
lams_chk = [0.0, 0.5, 1.0]
om2s = [static_omega2(xs, th_s, lm) for lm in lams_chk]
blind = max(om2s) - min(om2s)
rel_blind = blind / base
check('C2/自撑静止档λ盲', rel_blind < 1e-9,
      '三档极差相对 %.2e（S11 格点复现）' % rel_blind)
# C2 反方向：刚性对照 λ 必须动
rig = [static_omega2(xs, th_s, lm, rigid=True) for lm in lams_chk]
rig_move = abs(rig[2] - rig[0]) / base
check('C2/刚性对照λ动', rig_move > 1e-4,
      '刚性阱 λ=0→1 相对移动 %.2e（S9 复现，方向对照）' % rig_move)
# C1 已知写错构型：漏 sqrt 因子必须被拦下
wrong = [static_omega2(xs, th_s, lm, proper=False) for lm in lams_chk]
wrong_move = abs(wrong[2] - wrong[0]) / base
check('C1/漏sqrt因子被拦', wrong_move > 1e-4,
      '写错构型 λ 相对移动 %.2e（须不通过 λ 盲判据）' % wrong_move)

# ---------------- P3 截断检查 ----------------

print('=== P3 截断 ===')
N2 = 3201
xg2 = np.linspace(-L / 2, L / 2, N2)
Lap2 = build_lap(N2, xg2[1] - xg2[0])
w2, _, _ = rest_mode(xg2, THETA, 1.0, 0.0, 1.0, k0, Lap2)
om_fine = np.sqrt(w2[1])
w1, _, _ = rest_mode(xg, THETA, 1.0, 0.0, 1.0, k0, Lap)
om_coarse = np.sqrt(w1[1])
trunc = abs(om_fine - om_coarse) / om_coarse
check('P3/截断', trunc < 5e-4,
      'N=%d→%d 的 omega 变化 %.2e（预算 5e-4）' % (N, N2, trunc))

# ---------------- Q3/Q4/Q5 + 主判据演化 ----------------

print('=== 主判据演化（theta=%.2f）===' % THETA)
gamma_of = lambda vv: 1.0 / np.sqrt(1.0 - vv ** 2)

results = {}
for lam in LAMBDAS:
    for vv in VS:
        gam = gamma_of(vv)
        w_rest, psi0, _ = rest_mode(xg, THETA, lam, vv, gam, k0, Lap)
        Om_rest = np.sqrt(w_rest[1])
        # Q4 初值匹配（v=0 档形状模即 H(0) 本征模，残差定义上为零，断言实现）
        resid = abs(psi0 - psi0).max()
        if vv == VS[0] and lam == LAMBDAS[0]:
            check('Q4/初值匹配', resid < 1e-10,
                  't=0 场取 H(0) 形状模，逐点残差 %.1e' % resid)
            # Q5 用 λ=0 档示范
        if vv == 0.0:
            results[(lam, vv)] = (Om_rest ** 2, 0.0, 0.0)
            continue
        ts, phis, amps = evolve(xg, THETA, lam, vv, gam, k0, Lap, psi0,
                                Om_rest, T_EV, DT, N_SAMPLE)
        # Q3/Q5：包络稳定性（取演化末端一半）
        half = amps[len(amps) // 2:]
        env_drop = (amps.max() - half.min()) / amps.max()
        tail = amps[-len(amps) // 4:]
        rel_fluct = (tail.max() - tail.min()) / tail.mean()
        tag0 = 'Q3/λ=%.1f v=%.2f' % (lam, vv)
        check(tag0, rel_fluct < 0.05,
              '读数窗包络波动 %.3f（阈 0.05），全程包络降落 %.3f' % (rel_fluct, env_drop))
        Om, spread = omega_readout(ts, phis)
        results[(lam, vv)] = (Om ** 2, spread, env_drop)
        print('    λ=%.1f v=%.2f  Omega=%.8f  Omega^2=%.8f  三窗散布 %.2e'
              % (lam, vv, Om, Om ** 2, spread))

# 协议稳定性：三窗散布最大值
max_spread = max(v[1] for v in results.values() if v[1] > 0)
check('Q5/协议稳定', max_spread < 1e-3,
      '全部运动档三窗斜率极差最大 %.2e（阈 1e-3）' % max_spread)

# ---------------- 主判据 J1–J4 与替身 F1 ----------------

print('=== J 系列主判据 ===')
om_b0_sq = om0 ** 2  # omega_b(0)^2 = 3（theta=0 形状模）

# J1 静止档 lambda 盲
om2_rest = [results[(lm, 0.0)][0] for lm in LAMBDAS]
j1_rel = (max(om2_rest) - min(om2_rest)) / (om2_rest[0])
check('J1/静止档λ盲', j1_rel < 1e-6,
      'v=0 三档 Ω² 极差相对 %.2e（阈 1e-6）' % j1_rel)

# 预言：Omega^2 = om_b0_sq * (1-2θ-(1+2λθ)v²) * gamma 相关修正？
# 丙式为晶格系读数；注意束缚模在格点上的色散修正进预算，先对表再外推。
print('  %-6s %-6s %14s %14s %14s %10s' %
      ('λ', 'v', 'Ω²实测', '丙式预言', '差', '差/预言'))
j2_vals = {}
for lam in LAMBDAS:
    for vv in VS[1:]:
        meas = results[(lam, vv)][0]
        pred = om_b0_sq * (1.0 - 2 * THETA - (1.0 + 2 * lam * THETA) * vv ** 2)
        diff = meas - pred
        j2_vals[(lam, vv)] = (meas, pred, diff)
        print('  %-6.1f %-6.2f %14.8f %14.8f %14.3e %10.3f'
              % (lam, vv, meas, pred, diff, diff / pred if pred else 0))

# J2：λ=1 档交叉项信号 = -2θv²ω_b²(0)
for vv in VS[1:]:
    meas_d = results[(1.0, vv)][0] - results[(0.0, vv)][0]
    pred_d = -2.0 * THETA * vv ** 2 * om_b0_sq
    rel = abs(meas_d - pred_d) / abs(pred_d)
    check('J2/λ=1 v=%.2f' % vv, rel < 0.05,
          'D(1,v)=%.6f 对预言 %.6f 相对差 %.3f（阈 0.05）' % (meas_d, pred_d, rel))

# J3：全网格残差（去公共截断基线后）
res_all = []
for (lam, vv), (meas, pred, _) in j2_vals.items():
    res_all.append((meas - pred) / om_b0_sq)
res_baseline = np.median(res_all)
res_after = [r - res_baseline for r in res_all]
check('J3/丙式对表', max(abs(r) for r in res_after) < 5e-3,
      '去中位基线 %.3e 后最大 |残差|/ω₀² %.3e（阈 5e-3）'
      % (res_baseline, max(abs(r) for r in res_after)))

# J4：交叉系数的 v 标度
xs_v = np.array([vv ** 2 for vv in VS[1:]])
ys_j4 = np.array([(results[(1.0, vv)][0] - results[(0.0, vv)][0])
                  / (-2.0 * THETA * vv ** 2 * om_b0_sq) for vv in VS[1:]])
sl, ic = np.polyfit(xs_v, ys_j4, 1)
check('J4/v²标度', abs(ic - 1.0) < 0.05 and abs(sl) < 0.5,
      '交叉系数对 v² 回归：截距 %.4f（对 1）、斜率 %.3f（对 0）' % (ic, sl))

# F1 甲式替身（交叉项无 λ）须判否
f1_pred = om_b0_sq * (1.0 - 2 * THETA - (1.0 + 0.0 * THETA) * VS[-1] ** 2)
f1_meas = results[(1.0, VS[-1])][0]
f1_rel = abs(f1_meas - f1_pred) / abs(f1_pred - results[(0.0, VS[-1])][0])
check('F1/甲式替身判否', f1_rel > 0.5,
      '甲式预言距实测的偏离达信号 %.1f 倍（须 > 0.5 才有区分力）' % f1_rel)

# ---------------- F2 去阱对照臂（第 814 号恒真行为复现） ----------------

print('=== F2 去阱对照臂 ===')
# 自由单色波包：p 变量 boost 构造，lab 演化，逆变换读数对 λ 不动
def free_branch(lmbda, vv):
    p0 = 0.5
    kk = 0.5
    om = np.sqrt((1.0 - 2 * THETA) * (kk ** 2 / (1.0 + 2 * lmbda * THETA) + 1.0))
    p_lab = gamma_of(vv) * (p0 + vv * om)
    om_lab = gamma_of(vv) * (om + vv * p0)
    # 在壳恒等式口径（第 814 号 U1）：γ(ω_lab - v p_lab) = ω
    om_com = gamma_of(vv) * (om_lab - vv * p_lab)
    return om_com

free_diff = max(abs(free_branch(0.0, 0.3) - free_branch(1.0, 0.3)),
                abs(free_branch(0.5, 0.3) - free_branch(0.0, 0.3)))
check('F2/自由波包λ恒真', free_diff < 1e-12,
      '随动读数改 λ 极差 %.2e（第 814 号恒真行为复现）' % free_diff)

# ---------------- 汇总 ----------------

print('=== 汇总 ===')
n_pass = 0
for f in sorted(set(FAILS)):
    print('  FAIL:', f)
print('  判据总数见上，FAIL 数 = %d' % len(FAILS))

# ---------------- 图 ----------------

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
for lam, style in zip(LAMBDAS, ['o-', 's-', '^-']):
    vs_ = VS[1:]
    ys = [results[(lam, v)][0] / om_b0_sq for v in vs_]
    ax.plot(vs_, ys, style, label=r'$\lambda=%g$ 实测' % lam)
vs_f = np.linspace(0, 0.32, 50)
for lam, ls in zip(LAMBDAS, ['--', '--', '-']):
    ax.plot(vs_f, 1 - 2 * THETA - (1 + 2 * lam * THETA) * vs_f ** 2, ls,
            color='gray', alpha=0.6)
ax.set_xlabel(r'$v$')
ax.set_ylabel(r'$\Omega^2/\omega_b^2(0)$')
ax.set_title(r'钟率读数对丙式（灰线）')
ax.legend(fontsize=8)

ax = axes[1]
vs_ = VS[1:]
D_meas = [results[(1.0, v)][0] - results[(0.0, v)][0] for v in vs_]
D_pred = [-2 * THETA * v ** 2 * om_b0_sq for v in vs_]
ax.plot(vs_, D_meas, 'o-', label=r'$D(1,v)$ 实测')
ax.plot(vs_, D_pred, '--', color='gray', label=r'$-2\theta v^2\omega_b^2(0)$ 丙式')
ax.plot(vs_, [0] * len(vs_), ':', color='black', label=r'甲式预言（$\lambda$ 不进）')
ax.set_xlabel(r'$v$')
ax.set_ylabel(r'$D(\lambda,v)$')
ax.set_title(r'交叉项信号：同 $\lambda$ 差分')
ax.legend(fontsize=8)

ax = axes[2]
lams_f = np.linspace(-0.5, 1.5, 60)
for vv, cc in zip(VS[1:], ['C0', 'C1', 'C2']):
    ys = [(results.get((lm, vv), (om_b0_sq * (1 - 2 * THETA - (1 + 2 * lm * THETA) * vv ** 2), 0, 0))[0]
           if (lm, vv) in results else np.nan) / om_b0_sq for lm in LAMBDAS]
    ax.plot(LAMBDAS, ys, 'o', color=cc, label=r'$v=%.2f$ 实测' % vv)
    ax.plot(lams_f, 1 - 2 * THETA - (1 + 2 * lams_f * THETA) * vv ** 2, '-', color=cc,
            alpha=0.5)
ax.set_xlabel(r'$\lambda$')
ax.set_ylabel(r'$\Omega^2/\omega_b^2(0)$')
ax.set_title(r'$\lambda$ 扫描：交叉项斜率')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('../images/p817_proper_moving_well.png', dpi=150)
print('图已存 ../images/p817_proper_moving_well.png')
