"""P3-56 耗散响应判据（第 1345 号）。

问题：第 1328 号线判完无耗散响应（F = M_tan a），留下接口 P3-56：有阻尼时响应怎么算，
阻尼系数与带曲率是什么关系。接口里藏着一个二选一：阻尼作用在坐标上，终端速度 f/gamma
与惯性无关；阻尼作用在场（集体坐标）上，摩擦力按质量缩放，终端速度 f/(gamma M)。

模型：半经典响应层，状态为波矢 k，带 omega(k) = 2J(1-cos k)，J = 1/(2m)，
速度 v = sin(k)/m，曲率 omega'' = cos(k)/m，切线质量 M_tan = m/cos(k)。
单位 l_P = t_P = hbar = 1。

S1 坐标阻尼的终端律   dk/dt = F - gamma v，终端 v = F/gamma，三档质量相同。
                      恒真对照：场阻尼下终端按 1/M_tan 分档。
S2 场阻尼的终端律     dk/dt = F - gamma M_tan(k) v，终端由 F = gamma tan k 定，
                      v = sin(k)/m = (F/gamma)/(m sqrt(1+(F/gamma)^2))。
                      恒真对照：摩擦与质量无关时，终端应为 F/gamma。
S3 弛豫时间           tau = M_tan(k_term)/gamma，随质量线性。
                      恒真对照：若 tau 与质量无关，判否。
S4 瞬时与净响应       t=0、v=0 处 a/F = omega''(k0)，与 gamma 无关；整段平均响应被阻尼改写。
                      恒真对照：若阻尼改写瞬时惯性，t=0 读数随 gamma 变。
S5 涨落耗散一致       dk = [-gamma v]dt + sqrt(2 gamma T)dW 的平衡分布斜率 d ln rho/d omega = -1/T。
                      恒真对照：扩散取 2 gamma T'（T'=2T），斜率应为 -1/T'。
"""

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASS, FAIL = "PASS", "FAIL"
results = []


def record(tag, ok, text):
    results.append((tag, ok, text))
    print(f"[{tag}] {PASS if ok else FAIL}  {text}")


def omega(k, m):
    return (1.0 / m) * (1.0 - np.cos(k))


def vel(k, m):
    return np.sin(k) / m


def d2(k, m):
    return np.cos(k) / m


def mtan(k, m):
    return m / np.cos(k)


def rhs_A(k, m, F, gam):
    return F - gam * vel(k, m)


def rhs_B(k, m, F, gam):
    return F - gam * mtan(k, m) * vel(k, m)


def evolve(k0, m, F, gam, dt, nsteps, model, sample=10):
    k = k0
    ts, vs = [], []
    rhs = rhs_A if model == 'A' else rhs_B
    for s in range(nsteps + 1):
        if s % sample == 0:
            ts.append(s * dt)
            vs.append(vel(k, m))
        if s == nsteps:
            break
        k1 = rhs(k, m, F, gam)
        k2 = rhs(k + 0.5 * dt * k1, m, F, gam)
        k3 = rhs(k + 0.5 * dt * k2, m, F, gam)
        k4 = rhs(k + dt * k3, m, F, gam)
        k += dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(vs)


def tau_fit(ts, vs, v_inf, t_lo=20.0):
    """对 |v-v_inf| 做指数拟合，返回 tau。"""
    mask = (ts > t_lo) & (np.abs(vs - v_inf) > 1e-12)
    if mask.sum() < 10:
        return np.nan
    y = np.abs(vs[mask] - v_inf)
    tt = ts[mask]
    slope = np.polyfit(tt, np.log(y), 1)[0]
    return -1.0 / slope


print("=" * 78)
print("第 1345 号：P3-56 耗散响应判据")
print("=" * 78)

dt = 0.02
F0 = 1e-3
gam0 = 0.05
masses = (0.5, 1.0, 2.0)

# ---------------------------------------------------------------- S1
rows1 = []
for m in masses:
    T = 3000.0
    ts, vs = evolve(0.0, m, F0, gam0, dt, int(T / dt), 'A', sample=200)
    v_inf = vs[int(0.8 * len(vs)):].mean()
    rows1.append((m, v_inf, F0 / gam0))
worst1 = max(abs(r[1] - F0 / gam0) / (F0 / gam0) for r in rows1)
# 对照：场阻尼下同一参数
rows1c = []
for m in masses:
    T = 3000.0
    ts, vs = evolve(0.0, m, F0, gam0, dt, int(T / dt), 'B', sample=200)
    rows1c.append(vs[int(0.8 * len(vs)):].mean())
spread_c = (max(rows1c) - min(rows1c)) / min(rows1c)
ok1 = worst1 < 1e-3 and spread_c > 2.0
record("S1", ok1,
       "坐标阻尼三档 v_term=%.5f/%.5f/%.5f 对 F/gamma=%.5f（最大差 %.1e）；"
       "场阻尼对照三档 %.5f/%.5f/%.5f（跨档比 %.1f）"
       % (rows1[0][1], rows1[1][1], rows1[2][1], F0 / gam0, worst1,
          rows1c[0], rows1c[1], rows1c[2], spread_c))

# ---------------------------------------------------------------- S2
rows2 = []
for m in masses:
    T = 3000.0
    ts, vs = evolve(0.0, m, F0, gam0, dt, int(T / dt), 'B', sample=200)
    v_meas = vs[int(0.8 * len(vs)):].mean()
    # 解析终端：tan k = F/gamma
    k_inf = np.arctan(F0 / gam0)
    v_pred = np.sin(k_inf) / m
    rows2.append((m, v_meas, v_pred, F0 / gam0))
worst2 = max(abs(r[1] - r[2]) / abs(r[2]) for r in rows2)
ratio2 = rows2[0][1] / rows2[2][1]
ok2 = worst2 < 1e-3 and ratio2 > 3.0
record("S2", ok2,
       "场阻尼三档 v_term=%.5f/%.5f/%.5f 对解析 %.5f/%.5f/%.5f（最大差 %.1e）；"
       "m=0.5 与 m=2 的比 %.2f（应约 4）"
       % (rows2[0][1], rows2[1][1], rows2[2][1], rows2[0][2], rows2[1][2], rows2[2][2],
          worst2, ratio2))

# ---------------------------------------------------------------- S3
rows3 = []
for m in masses:
    T = 600.0
    ts, vs = evolve(0.0, m, F0, gam0, dt, int(T / dt), 'A', sample=2)
    k_inf = np.arcsin(m * F0 / gam0)
    v_inf = F0 / gam0
    tau = tau_fit(ts, vs, v_inf, t_lo=30.0)
    tau_pred = mtan(k_inf, m) / gam0
    rows3.append((m, tau, tau_pred))
worst3 = max(abs(r[1] - r[2]) / r[2] for r in rows3)
ok3 = worst3 < 5e-2
record("S3", ok3,
       "弛豫时间 tau=%.2f/%.2f/%.2f 对 M_tan/gamma=%.2f/%.2f/%.2f（最大差 %.1e）"
       % (rows3[0][1], rows3[1][1], rows3[2][1], rows3[0][2], rows3[1][2], rows3[2][2],
          worst3))

# ---------------------------------------------------------------- S4
m4, k04 = 1.0, 0.0
F4 = 1e-3
slopes = []
for gam in (0.0, 0.05, 0.2):
    vals = []
    for dt4 in (1e-3, 5e-4):
        ts, vs = evolve(k04, m4, F4, gam, dt4, int(0.01 / dt4), 'A', sample=1)
        vals.append((vs[1] - vs[0]) / (ts[1] - ts[0]) / F4)
    slopes.append(2.0 * vals[1] - vals[0])
avg = []
for gam in (0.0, 0.05, 0.2):
    T = 40.0
    ts, vs = evolve(k04, m4, F4, gam, dt, int(T / dt), 'A', sample=1)
    avg.append((vs[-1] - vs[0]) / ts[-1] / F4)
pred4 = d2(k04, m4)
worst4 = max(abs(s - pred4) / pred4 for s in slopes)
spread4 = (max(avg) - min(avg)) / pred4
ok4 = worst4 < 1e-5 and spread4 > 0.1
record("S4", ok4,
       "t=0 瞬时 a/F=%.6f/%.6f/%.6f 对 omega''=%.6f（最大差 %.1e）；"
       "整段平均 %.6f/%.6f/%.6f（跨档相对差 %.2f）"
       % (slopes[0], slopes[1], slopes[2], pred4, worst4,
          avg[0], avg[1], avg[2], spread4))

# ---------------------------------------------------------------- S5
# 多走子集合：M 条独立朗之万轨迹并行，消除单链相关时间带来的统计偏差。
m5, gam5, T5 = 2.0, 0.1, 0.5
M5 = 2000
nstep, dt5 = 400000, 0.005


def ensemble(T, seed, M=M5, nstep=nstep, dt=dt5, gam=gam5, m=m5):
    rng = np.random.default_rng(seed)
    k = np.zeros(M)
    amp = np.sqrt(2.0 * gam * T * dt)
    out = []
    for s in range(nstep):
        k = k + (-gam * np.sin(k) / m) * dt + amp * rng.standard_normal(M)
        k = (k + np.pi) % (2.0 * np.pi) - np.pi
        if s % 200 == 0 and s > nstep // 10:
            out.append(k.copy())
    return np.concatenate(out)


ks = ensemble(T5, 1345)
ks2 = ensemble(2.0 * T5, 1346)


def ratio_obs(sample, windows):
    counts = [np.sum(np.abs(sample - c) < w) for c, w in windows]
    return [counts[0] / counts[1], counts[0] / counts[2]]


def ratio_pred(T, windows):
    kk = np.linspace(-np.pi, np.pi, 40001)
    rho = np.exp(-(1.0 - np.cos(kk)) / (m5 * T))
    vals = []
    for c, w in windows:
        mask = np.abs(kk - c) < w
        vals.append(np.trapezoid(rho[mask], kk[mask]))
    return [vals[0] / vals[1], vals[0] / vals[2]]


wins = [(0.0, 0.5), (np.pi / 2, 0.5), (np.pi, 0.5)]
obs = ratio_obs(ks, wins)
pred = ratio_pred(T5, wins)
obs_c = ratio_obs(ks2, wins)
pred_c = ratio_pred(2.0 * T5, wins)
rel5 = max(abs(obs[i] - pred[i]) / pred[i] for i in range(2))
rel5c = max(abs(obs_c[i] - pred_c[i]) / pred_c[i] for i in range(2))
sep5 = min(abs(obs_c[i] - pred[i]) / pred[i] for i in range(2))
ok5 = rel5 < 5e-2 and rel5c < 5e-2 and sep5 > 0.3
record("S5", ok5,
       "平衡分布窗口比 %.3f/%.3f 对 -1/T 预言 %.3f/%.3f（最大差 %.1e）；"
       "对照 T'=2T 读数 %.3f/%.3f 对预言 %.3f/%.3f（最大差 %.1e）"
       % (obs[0], obs[1], pred[0], pred[1], rel5,
          obs_c[0], obs_c[1], pred_c[0], pred_c[1], rel5c))

# ---------------------------------------------------------------- 汇总
npass = sum(1 for _, ok, _ in results if ok)
print("\n" + "-" * 78)
print("判据汇总：%d/%d" % (npass, len(results)))
print("-" * 78)

# ---------------------------------------------------------------- 图
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    ax = axes[0]
    ms = np.array(masses)
    ax.plot(ms, [r[1] for r in rows1], 'bo-', ms=6, label='坐标阻尼：$F/\\gamma$')
    ax.plot(ms, [r[1] for r in rows2], 'rs-', ms=6, label='场阻尼：$F/(\\gamma M_{\\rm tan})$')
    ax.set_xlabel('质量 $m$（以 $m_P$ 计）')
    ax.set_ylabel('终端速度')
    ax.set_title('S1/S2：终端律由阻尼作用点定')
    ax.legend(fontsize=9)
    ax = axes[1]
    for m in masses:
        T = 600.0
        ts, vs = evolve(0.0, m, F0, gam0, dt, int(T / dt), 'A', sample=2)
        y = np.abs(vs - F0 / gam0)
        mask = (ts > 30) & (y > 1e-12)
        ax.semilogy(ts[mask], y[mask], lw=1.4, label='$m=%g$' % m)
    ax.set_xlabel('时间 $t$')
    ax.set_ylabel('$|v-v_{\\rm term}|$')
    ax.set_title('S3：弛豫时间 $\\tau=M_{\\rm tan}/\\gamma$')
    ax.legend(fontsize=9)
    ax = axes[2]
    cnt5, edges5 = np.histogram(ks, bins=40, range=(-np.pi, np.pi))
    cen5 = 0.5 * (edges5[1:] + edges5[:-1])
    gg = cnt5 > 0
    ax.semilogy(omega(cen5[gg], m5), cnt5[gg] / cnt5[gg].max(), 'ko', ms=3,
                label='朗之万平衡分布')
    ww = np.linspace(0, 1.0, 100)
    ax.semilogy(ww, np.exp(-(ww - 0) / T5) / np.exp(0), 'r-', lw=1.4,
                label='$e^{-\\omega/T}$')
    ax.set_xlabel('$\\omega(k)$')
    ax.set_ylabel('相对计数（峰值归一）')
    ax.set_title('S5：涨落耗散一致')
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(ROOT, 'images', 'p1345_dissipation.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('figure:', out)
except Exception as exc:
    print('绘图跳过：', exc)
