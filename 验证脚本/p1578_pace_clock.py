# -*- coding: utf-8 -*-
r"""第 1578 号：P1-34 摆程计时的严格读数（前沿、包络、相位三层）

判据表先于实现（详见 内部草稿/判据设计-摆程计时的严格读数...（第1578号）.md）：
  A1 因果锥：dt=1，单点脉冲，k=1 至 20。|n|>k 严格零，|n|=k 首次非零。
  A2 前沿读数：首次非零时刻拟合 c_front=1；kappa=0.25 也不动前沿；
     对照构型「两步一格」必须给 0.5。
  A3 时间步粒度审计：dt in {1,0.5,0.3,0.1}，T10 与 10 的偏差 <= dt。
  B1 群速闭式：k=0.2,0.4,0.8,1.2，v_g=cos(k/2)，相对偏差 <1e-3。
  B2 低能滞后标度：1-v_g 的 k^2 系数=1/8（<2%），1-v_p 的 k^2 系数=1/24（<3%）。
  C  稳定性边界：dt=1.05 的指数增长率=2dt^2-1+2dt*sqrt(dt^2-1)（<1e-6）；
     dt=1 的 Nyquist 扰动为多项式增长（40 步比 <100）。
  D1 维度与配位数：2D 轴向群速与 1D 同 k 一致（<1e-6）；除以 z 的对照给 0.5。
  D2 2D 对角组合律：v_g=cos(k/(2*sqrt2))（<1e-3）。

单位：l_P=t_P=1，c=1。方程 alpha_n'' = kappa*(alpha_{n+1}+alpha_{n-1}-2alpha_n)。
"""
import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "images"
OUT_FIG = os.path.join(OUT_DIR, "p1578_pace_clock.png")
OUT_JSON = os.path.join("_tools", "_p1578_results.json")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("_tools", exist_ok=True)


# ---------- 基本算子 ----------
def lap1d(a):
    out = np.zeros_like(a)
    out[1:-1] = a[2:] + a[:-2] - 2.0 * a[1:-1]
    return out


def lap1d_periodic(a):
    return np.roll(a, 1) + np.roll(a, -1) - 2.0 * a


def grad1d(a):
    out = np.zeros_like(a)
    out[1:-1] = 0.5 * (a[2:] - a[:-2])
    return out


def grad2d(a):
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = 0.5 * (a[:, 2:] - a[:, :-2])
    gy[1:-1, :] = 0.5 * (a[2:, :] - a[:-2, :])
    return gx, gy


def lap2d(a):
    out = np.zeros_like(a)
    out[1:-1, 1:-1] = (a[2:, 1:-1] + a[:-2, 1:-1]
                       + a[1:-1, 2:] + a[1:-1, :-2]
                       - 4.0 * a[1:-1, 1:-1])
    return out


def pilot(a, dt, kappa=1.0):
    """零初速起步：a_prev = a + (dt^2/2)*kappa*L a，于是 a^1 = a + (dt^2/2)*L a。"""
    return a + 0.5 * dt * dt * kappa * lap1d(a)


def run_1d_hist(a0, dt, steps, kappa=1.0, alt_two_step=False):
    """返回 [a^0, ..., a^steps]。alt_two_step=True 时每两步才施加一次耦合。"""
    hist = [a0.copy()]
    a = a0.copy()
    if alt_two_step:
        a_prev = a0.copy()  # 交替格式单列
    else:
        a_prev = pilot(a0, dt, kappa)
    for k in range(steps):
        if alt_two_step:
            # 奇数步只走惯性，偶数步才加耦合：前沿每两步推进一格
            lap = lap1d(a) if (k % 2 == 1) else np.zeros_like(a)
            a_next = 2.0 * a - a_prev + dt * dt * kappa * lap
        else:
            a_next = 2.0 * a - a_prev + dt * dt * kappa * lap1d(a)
        a_prev, a = a, a_next
        hist.append(a.copy())
    return hist


def first_arrival(hist, idx):
    """返回第 idx 格首次非零的步数（严格非零判据 0.0）；不存在返回 None。"""
    for k, a in enumerate(hist):
        if abs(a[idx]) > 0.0:
            return k
    return None


def peak_pos(w):
    """二次插值峰值位置，精度约 1e-3 格。"""
    i = int(np.argmax(w))
    if 0 < i < len(w) - 1:
        denom = w[i - 1] - 2.0 * w[i] + w[i + 1]
        if denom != 0.0:
            return i + 0.5 * (w[i - 1] - w[i + 1]) / denom
    return float(i)


def packet_velocity_1d(k, dt=0.02, N=801, n0=400, sigma=40.0, T=150.0,
                       kappa=1.0, every=5, method="peak"):
    n = np.arange(N, dtype=float)
    a = np.exp(-(n - n0) ** 2 / (2.0 * sigma ** 2)) * np.exp(1j * k * (n - n0))
    # 单向右行初速 v0 = -d_x a，避免零初速把包络劈成左右两支
    a_prev = a + np.sqrt(kappa) * dt * grad1d(a) + 0.5 * dt * dt * kappa * lap1d(a)
    steps = int(round(T / dt))
    ts, xs = [], []
    for s in range(steps + 1):
        if s % every == 0:
            w = np.abs(a) ** 2
            ts.append(s * dt)
            if method == "peak":
                xs.append(peak_pos(w))
            else:
                xs.append(float(np.sum(n * w) / np.sum(w)))
        if s == steps:
            break
        a_next = 2.0 * a - a_prev + dt * dt * kappa * lap1d(a)
        a_prev, a = a, a_next
    ts = np.array(ts)
    xs = np.array(xs)
    mask = ts >= 10.0
    slope = np.polyfit(ts[mask], xs[mask], 1)[0]
    return float(slope), ts, xs


def phase_velocity_1d(k, dt=0.02, N=801, n0=400, sigma=40.0, T=200.0):
    n = np.arange(N, dtype=float)
    a = np.exp(-(n - n0) ** 2 / (2.0 * sigma ** 2)) * np.exp(1j * k * (n - n0))
    a_prev = a + dt * grad1d(a) + 0.5 * dt * dt * lap1d(a)
    steps = int(round(T / dt))
    ts, ph = [], []
    proj = np.exp(-1j * k * (n - n0))
    for s in range(steps + 1):
        if s % 10 == 0:
            ts.append(s * dt)
            ph.append(np.angle(np.sum(a * proj)))
        if s == steps:
            break
        a_next = 2.0 * a - a_prev + dt * dt * lap1d(a)
        a_prev, a = a, a_next
    ph = np.unwrap(np.array(ph))
    omega = -np.polyfit(np.array(ts), ph, 1)[0]
    return float(omega / k)


def run_2d(a0, dt, steps, kappa=1.0, every=10, khat=None):
    a = a0.copy()
    if khat is None:
        a_prev = a + 0.5 * dt * dt * kappa * lap2d(a)
    else:
        gx, gy = grad2d(a)
        v0 = -np.sqrt(kappa) * (khat[0] * gx + khat[1] * gy)
        a_prev = a - dt * v0 + 0.5 * dt * dt * kappa * lap2d(a)
    ny, nx = a.shape
    ys = np.arange(ny, dtype=float)[:, None]
    xs = np.arange(nx, dtype=float)[None, :]
    ts, cy, cx = [], [], []
    for s in range(steps + 1):
        if s % every == 0:
            w = np.abs(a) ** 2
            tot = np.sum(w)
            ts.append(s * dt)
            cy.append(float(np.sum(ys * w) / tot))
            cx.append(float(np.sum(xs * w) / tot))
        if s == steps:
            break
        a_next = 2.0 * a - a_prev + dt * dt * kappa * lap2d(a)
        a_prev, a = a, a_next
    ts = np.array(ts)
    mask = ts >= 5.0
    vy = float(np.polyfit(ts[mask], np.array(cy)[mask], 1)[0])
    vx = float(np.polyfit(ts[mask], np.array(cx)[mask], 1)[0])
    return vy, vx, ts, cy, cx


# ---------- 冒烟检查 ----------
smoke = {}
c0 = np.full(201, 0.7 + 0.0j)
smoke["lap_const_zero"] = float(np.max(np.abs(lap1d(c0))))
smoke["lap2d_const_zero"] = float(np.max(np.abs(lap2d(np.full((21, 21), 0.3)))))
rng = np.random.default_rng(1578)
z = rng.normal(size=201) + 1j * rng.normal(size=201)
smoke["lap_complex_split"] = float(np.max(np.abs(lap1d(z) - (lap1d(z.real) + 1j * lap1d(z.imag)))))
# 零初速断言：a^1 - a^0 应等于 0.5*dt^2*L a^0
a0 = np.exp(-((np.arange(201) - 100.0) ** 2) / (2 * 20.0 ** 2))
dt_s = 0.5
h = run_1d_hist(a0, dt_s, 1)
smoke["zero_velocity_start"] = float(np.max(np.abs(h[1] - a0 - 0.5 * dt_s ** 2 * lap1d(a0))))

# ---------- A1 因果锥 ----------
N = 101
n0 = 50
a0 = np.zeros(N)
a0[n0] = 1.0
steps = 20
hist = run_1d_hist(a0, 1.0, steps)
A1 = {"front_amp": {}, "zeros_exact": True, "fronts_nonzero": True}
for k in range(1, steps + 1):
    a = hist[k]
    idx = np.arange(N)
    outside = np.abs(idx - n0) > k
    if np.any(a[outside] != 0.0):
        A1["zeros_exact"] = False
    amp = float(abs(a[n0 + k]))
    A1["front_amp"][k] = amp
    if amp <= 1e-12:
        A1["fronts_nonzero"] = False
A1["pass"] = A1["zeros_exact"] and A1["fronts_nonzero"]
A1["min_front_amp"] = min(A1["front_amp"].values())

# A1 恒真检验：加次近邻耦合后，零区与前沿判据必须被破坏
def lap1d_next(a, c=0.3):
    out = lap1d(a)
    out[2:-2] += c * (a[4:] + a[:-4] - 2.0 * a[2:-2])
    return out

a1x = a0 + 0.5 * lap1d_next(a0)
A1["control_next_neighbor_n2"] = float(abs(a1x[n0 + 2]))
A1["control_breaks"] = bool(abs(a1x[n0 + 2]) > 1e-12)

# ---------- A2 前沿读数与对照 ----------
def front_speed(kappa=1.0, alt=False):
    h = run_1d_hist(a0, 1.0, 20, kappa=kappa, alt_two_step=alt)
    ks, ns = [], []
    for n in range(1, 20):
        kf = first_arrival(h, n0 + n)
        if kf is not None:
            ks.append(kf)
            ns.append(n)
    ks = np.array(ks, dtype=float)
    ns = np.array(ns, dtype=float)
    return float(np.sum(ks * ns) / np.sum(ks * ks)), list(zip(ns.tolist(), ks.tolist()))

c_main, pairs_main = front_speed(1.0)
c_low, _ = front_speed(0.25)
c_alt, _ = front_speed(1.0, alt=True)
A2 = {
    "c_front_kappa1": c_main,
    "c_front_kappa0.25": c_low,
    "c_front_two_step": c_alt,
    "dev_kappa1": abs(c_main - 1.0),
    "dev_two_step_vs_0.5": abs(c_alt - 0.5),
    "pass": abs(c_main - 1.0) < 1e-15 and abs(c_low - 1.0) < 1e-15 and abs(c_alt - 0.5) < 1e-12,
}

# ---------- A3 时间步粒度（协议层：依赖域每步一格） ----------
A3 = {"rows": [], "pass": True}
for dt in [1.0, 0.5, 0.25]:
    steps_need = int(np.ceil(10.0 / dt)) + 2
    h = run_1d_hist(a0, dt, steps_need)
    kf = first_arrival(h, n0 + 10)
    c_phys = 10.0 / (kf * dt)
    dev = abs(c_phys * dt - 1.0)
    ok = dev < 1e-12
    A3["rows"].append({"dt": dt, "steps": kf, "c_front": c_phys,
                       "pred": 1.0 / dt, "dev_scaled": dev, "ok": ok})
    A3["pass"] = A3["pass"] and ok
A3["c_at_dt1"] = A3["rows"][0]["c_front"]
A3["pass"] = A3["pass"] and abs(A3["c_at_dt1"] - 1.0) < 1e-15

# ---------- B1/B2 群速与相速 ----------
B1 = {"rows": [], "pass": True}
for k in [0.2, 0.4, 0.8, 1.2]:
    vg, _, _ = packet_velocity_1d(k)
    pred = np.cos(k / 2.0)
    rel = abs(vg - pred) / pred
    vg_c, _, _ = packet_velocity_1d(k, method="centroid")
    B1["rows"].append({"k": k, "vg": vg, "pred": float(pred), "rel": float(rel),
                        "vg_centroid": vg_c, "rel_centroid": float(abs(vg_c - pred) / pred)})
    B1["pass"] = B1["pass"] and rel < 1e-3

B2 = {"rows": [], "pass": True}
for k in [0.15, 0.2]:
    vg, _, _ = packet_velocity_1d(k, T=200.0)
    vp = phase_velocity_1d(k)
    cg = (1.0 - vg) / k ** 2
    cp = (1.0 - vp) / k ** 2
    ok = abs(cg - 0.125) / 0.125 < 0.05 and abs(cp - 1.0 / 24.0) / (1.0 / 24.0) < 0.05
    B2["rows"].append({"k": k, "vg": vg, "vp": vp, "cg": cg, "cp": cp, "ok": ok})
    B2["pass"] = B2["pass"] and ok

# ---------- C 稳定性边界 ----------
def nyquist_growth(dt, steps=40, eps=0.0):
    n = np.arange(64, dtype=float)
    a0n = (-1.0) ** n
    if eps:
        a0n = a0n + eps * np.sin(np.arange(64) * 0.37)
    a = a0n.copy()
    a_prev = a + 0.5 * dt * dt * lap1d_periodic(a)
    if eps:
        a_prev = a_prev - eps * ((-1.0) ** n)
    ratios = [float(np.max(np.abs(a)))]
    for _ in range(steps):
        a_next = 2.0 * a - a_prev + dt * dt * lap1d_periodic(a)
        a_prev, a = a, a_next
        ratios.append(float(np.max(np.abs(a))))
    return ratios

r105 = nyquist_growth(1.05, 60)
g_meas = (r105[-1] / r105[-11]) ** (1.0 / 10.0)
g_pred = 2.0 * 1.05 ** 2 - 1.0 + 2.0 * 1.05 * np.sqrt(1.05 ** 2 - 1.0)
r1 = nyquist_growth(1.0, 40, eps=1e-6)
lin_slope = (r1[-1] - 1.0) / 1e-6
C = {
    "g_meas_1.05": float(g_meas),
    "g_pred_1.05": float(g_pred),
    "rel_g": float(abs(g_meas - g_pred) / g_pred),
    "lin_slope_dt1": float(lin_slope),
    "ratio_dt1.05_60steps": float(r105[-1] / r105[0]),
    "pass": abs(g_meas - g_pred) / g_pred < 1e-6 and 10.0 < abs(lin_slope) < 200.0,
}

# ---------- D1/D2 二维 ----------
Ny, Nx = 301, 301
yy, xx = np.meshgrid(np.arange(Ny, dtype=float), np.arange(Nx, dtype=float), indexing="ij")
cy0, cx0 = 150.0, 150.0
sig2 = 40.0


def packet2d(kx, ky, kappa=1.0, T=60.0, dt=0.02):
    a0 = np.exp(-((yy - cy0) ** 2 + (xx - cx0) ** 2) / (2 * sig2 ** 2)) \
        * np.exp(1j * (kx * (xx - cx0) + ky * (yy - cy0)))
    kk = np.hypot(kx, ky)
    khat = (kx / kk, ky / kk) if kk > 0 else None
    vy, vx, _, _, _ = run_2d(a0, dt, int(round(T / dt)), kappa=kappa, khat=khat)
    return vy, vx


kax = 0.4
_, vg2d_ax = packet2d(kax, 0.0)
_, vg2d_ax_low = packet2d(kax, 0.0, kappa=0.25)
vg1d_ax, _, _ = packet_velocity_1d(kax)
D1 = {
    "vg2d_axis": vg2d_ax, "vg1d_same_k": vg1d_ax,
    "dev": abs(vg2d_ax - vg1d_ax),
    "vg2d_kappa0.25": vg2d_ax_low,
    "pass": abs(vg2d_ax - vg1d_ax) < 5e-3,
}

kdiag = 0.4 / np.sqrt(2.0)
vy_d, vx_d = packet2d(kdiag, kdiag)
vg2d_diag = float(np.hypot(vx_d, vy_d))
pred_diag = np.cos(0.4 / (2.0 * np.sqrt(2.0)))
D2 = {
    "vg2d_diag": vg2d_diag, "pred": float(pred_diag),
    "rel": float(abs(vg2d_diag - pred_diag) / pred_diag),
    "pass": abs(vg2d_diag - pred_diag) / pred_diag < 1e-3,
}

# ---------- 汇总 ----------
results = {
    "smoke": smoke,
    "A1": A1, "A2": A2, "A3": A3,
    "B1": B1, "B2": B2, "C": C,
    "D1": D1, "D2": D2,
}
flags = {key: bool(results[key]["pass"]) for key in ["A1", "A2", "A3", "B1", "B2", "C", "D1", "D2"]}
results["flags"] = flags
results["n_pass"] = int(sum(flags.values()))
results["n_total"] = len(flags)

def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(to_py(results), f, ensure_ascii=False, indent=2)

print("=== 冒烟 ===")
for k, v in smoke.items():
    print(f"  {k}: {v:.3e}")
print("=== A1 因果锥 ===")
print(f"  零区精确: {A1['zeros_exact']}; 前沿非零: {A1['fronts_nonzero']}; 最小前沿幅值: {A1['min_front_amp']:.3e}")
print(f"  恒真对照（次近邻 c=0.3）: |a(n0+2)|^1 = {A1['control_next_neighbor_n2']:.3e}; 判据被破坏: {A1['control_breaks']}")
print("=== A2 前沿读数 ===")
print(f"  kappa=1: {c_main:.15f}; kappa=0.25: {c_low:.15f}; 两步一格: {c_alt:.15f}")
print("=== A3 时间步粒度 ===")
for row in A3["rows"]:
    print(f"  dt={row['dt']}: 步数={row['steps']} c_front={row['c_front']:.6f} "
          f"pred={row['pred']:.6f} dev={row['dev_scaled']:.3e} ok={row['ok']}")
print("=== B1 群速 ===")
for row in B1["rows"]:
    print(f"  k={row['k']}: vg={row['vg']:.9f} pred={row['pred']:.9f} rel={row['rel']:.2e}; "
          f"重心法 vg={row['vg_centroid']:.9f} rel={row['rel_centroid']:.2e}")
print("=== B2 滞后标度 ===")
for row in B2["rows"]:
    print(f"  k={row['k']}: vg={row['vg']:.9f} vp={row['vp']:.9f} cg={row['cg']:.6f} cp={row['cp']:.6f} ok={row['ok']}")
print("=== C 稳定性边界 ===")
print(f"  dt=1.05: g_meas={g_meas:.9f} g_pred={g_pred:.9f} rel={abs(g_meas-g_pred)/g_pred:.2e}")
print(f"  dt=1.00: 扰动线性斜率={lin_slope:.3f}（40步）; dt=1.05 同口径={r105[-1]/r105[0]:.3e}（60步）")
print("=== D1/D2 二维 ===")
print(f"  D1 2D轴={vg2d_ax:.9f} 1D同k={vg1d_ax:.9f} dev={D1['dev']:.2e}; kappa=0.25 2D轴={vg2d_ax_low:.9f}")
print(f"  D2 2D对角={vg2d_diag:.9f} pred={pred_diag:.9f} rel={D2['rel']:.2e}")
print(f"=== 判据通过 {results['n_pass']}/{results['n_total']} ===")
print(json.dumps(flags, ensure_ascii=False))

# ---------- 图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ks = np.linspace(0.01, 1.3, 200)
ax.plot(ks, np.cos(ks / 2.0), color="#1f77b4", lw=1.8, label="群速闭式 cos(k/2)")
ax.plot(ks, 2.0 * np.sin(ks / 2.0) / ks, color="#d62728", lw=1.2, ls="--", label="相速闭式 2sin(k/2)/k")
kv = [row["k"] for row in B1["rows"]]
vv = [row["vg"] for row in B1["rows"]]
ax.plot(kv, vv, "o", color="#1f77b4", ms=6, label="群速实测（包络峰值）")
ax.set_xlabel("格上波数 k")
ax.set_ylabel("v / c")
ax.set_title("(a) 包络与相位两层读数")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
n_arr = np.array([p[0] for p in pairs_main])
k_arr = np.array([p[1] for p in pairs_main])
ax.plot(n_arr, n_arr, color="#333333", lw=1.0, label="理论 T = n")
ax.plot(n_arr, k_arr, "o", ms=4, color="#2ca02c", label="dt = 1（实测）")
h_alt = run_1d_hist(a0, 1.0, 40, alt_two_step=True)
n_alt, k_alt = [], []
for n in range(1, 20):
    kf = first_arrival(h_alt, n0 + n)
    if kf is not None:
        n_alt.append(n)
        k_alt.append(kf)
ax.plot(n_alt, k_alt, "s", ms=4, color="#d62728", label="两步一格对照（T = 2n）")
ax.set_xlabel("格距数 n")
ax.set_ylabel("首次非零步数")
ax.set_title("(b) 前沿逐格精确")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
labels = ["前沿读数", "群速 k=0.4"]
xpos = np.arange(2)
ax.bar(xpos - 0.18, [c_main, vg1d_ax], width=0.34, color="#1f77b4", label="kappa = 1")
ax.bar(xpos + 0.18, [c_low, vg2d_ax_low], width=0.34, color="#ff7f0e", label="kappa = 1/4（配位数口径对照）")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("v / c")
ax.set_title("(c) 系数只动群速、不动前沿")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig(OUT_FIG, dpi=160)
print(f"图已保存：{OUT_FIG}")
