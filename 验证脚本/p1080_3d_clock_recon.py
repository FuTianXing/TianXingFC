# -*- coding: utf-8 -*-
"""三维 boost 构型与运动钟率的协议侦察（判据第 1080 号）。

三维推广阶段 3 第一轮。判据设计见
[[内部草稿/判据设计-三维boost构型与运动钟率的协议侦察（第1080号）]]。

  J1   boost 各向异性：宽x比 in [0.80,1/gamma]、宽yz比 in [0.98,1.02]（v=0.2/0.4）。
  J2   跟阱：前 2 时间单位 max|com-阱心| <=0.05 格（v=0.2）。
  J3   激发定量：<E>/E0-1 in [0.2,0.5]（v=0.2）。
  J4   干净窗：窗1/窗2 的 rate 相对差 <=2%（v=0.2，窗界 t=40/120）。
  SV   复跑干净窗 rate 相对差 <=1%。
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for _name in ("SimHei", "Microsoft YaHei", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

KAPPA = 1.2


def build(N):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    K2 = KX * KX + KY * KY + KZ * KZ
    K2s = K2.copy()
    K2s[0, 0, 0] = 1.0
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                             + np.sin(KY / 2.0) ** 2
                             + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1, X=X, Y=Y, Z=Z)


def poisson_zero(g, src, kappa):
    that = 4.0 * np.pi * kappa * np.fft.fftn(src) / g["K2s"]
    that[0, 0, 0] = 0.0
    return np.real(np.fft.ifftn(that))


def root_well(theta):
    return np.sqrt(np.maximum(1.0 - 2.0 * theta, 1e-14)) - 1.0


def t00(psi, V, g):
    w = np.abs(psi) ** 2
    P = np.fft.fftn(psi)
    k1 = g["k1"].reshape(-1, 1, 1)
    gx = np.fft.ifftn(1j * k1 * P)
    k2 = g["k1"].reshape(1, -1, 1)
    gy = np.fft.ifftn(1j * k2 * P)
    k3 = g["k1"].reshape(1, 1, -1)
    gz = np.fft.ifftn(1j * k3 * P)
    return 0.5 * (np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2) \
        + w + V * w


def gamma_of(v):
    return 1.0 / np.sqrt(1.0 - v * v)


def static_solution(g, kappa=KAPPA, w_src=4.0, n_out=60):
    psi = np.exp(-0.5 * (g["R"] / w_src) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V = np.zeros_like(g["R"])
    for _ in range(n_out):
        rho = t00(psi, V, g)
        theta = poisson_zero(g, rho, kappa)
        V = root_well(theta)
        decay = np.exp(-g["OM"] * 0.1)
        half = np.exp(-V * 0.05)
        for _ in range(800):
            psi = half * psi
            psi = np.fft.ifftn(decay * np.fft.fftn(psi))
            psi = half * psi
            psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2))
        psi = 0.5 * psi + 0.5 * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    rho = t00(psi, V, g)
    theta = poisson_zero(g, rho, kappa)
    E0 = float(np.real(np.sum(np.conj(psi) * np.fft.ifftn(
        g["OM"] * np.fft.fftn(psi)))) + np.sum(V * np.abs(psi) ** 2))
    return psi, V, theta, E0


def boost_state3d(psi_star, g, v):
    """809 式 boost 三维版：f(gamma x) 的谱是 F(k/gamma)/gamma 的逆用——
    对 lab 网格模式 k 取静止系模式 k_inv=2arcsin(gamma(p-v om)/2) 的谱幅，
    沿 kx 逐列（om 依赖全动量、逐列不同），ky/kz 直通，超布里渊区 clip。"""
    N = g["N"]
    k1 = g["k1"]
    PHX = np.exp(1j * k1.reshape(-1, 1, 1) * N / 2.0)
    F = np.fft.fftn(psi_star) * PHX
    order = np.argsort(k1)
    ka = k1[order]
    Fa = F[order]
    gm = gamma_of(v)
    p_col = 2.0 * np.sin(ka / 2.0)
    Fa_new = np.empty_like(Fa)
    for iy in range(N):
        for iz in range(N):
            om_col = g["OM"][order, iy, iz]
            k_inv = 2.0 * np.arcsin(np.clip(
                gm * (p_col - v * om_col) / 2.0, -1.0, 1.0))
            Fa_new[:, iy, iz] = (
                np.interp(k_inv, ka, Fa[:, iy, iz].real)
                + 1j * np.interp(k_inv, ka, Fa[:, iy, iz].imag))
    Finv = np.empty_like(Fa_new)
    Finv[order] = Fa_new
    out = np.fft.ifftn(Finv * np.conj(PHX))
    return out / np.sqrt(np.sum(np.abs(out) ** 2))


def widths_aniso(psi, g):
    w = np.abs(psi) ** 2
    tot = w.sum()
    return (float(np.sqrt(np.sum(g["X"] ** 2 * w) / tot)),
            float(np.sqrt(np.sum(g["Y"] ** 2 * w) / tot)),
            float(np.sqrt(np.sum(g["Z"] ** 2 * w) / tot)))


def rel_metrics(psi, g, xc):
    N = g["N"]
    w = np.abs(psi) ** 2
    tot = w.sum()
    dx = (g["X"] - xc + N / 2.0) % N - N / 2.0
    cx = float(np.sum(dx * w) / tot)
    r2 = dx ** 2 + g["Y"] ** 2 + g["Z"] ** 2
    return cx, float(np.sqrt(np.sum(r2 * w) / tot))


def shift_x(f, s):
    N = f.shape[0]
    x = np.arange(N) - N // 2
    idx = x - s + N / 2.0
    i0 = np.floor(idx).astype(int) % N
    fr = idx - np.floor(idx)
    i1 = (i0 + 1) % N
    out = np.empty_like(f)
    for iy in range(N):
        for iz in range(N):
            col = f[:, iy, iz]
            out[:, iy, iz] = col[i0] * (1 - fr) + col[i1] * fr
    return out


def spectral_E(psi, g):
    return float(np.sum(np.abs(np.fft.fftn(psi)) ** 2 * g["OM"])
                 / np.sum(np.abs(np.fft.fftn(psi)) ** 2))


print("== 静止解（N=32, kappa=1.2, 60 轮）==")
g = build(32)
psi0, V889, th0, E0 = static_solution(g)
wx0, wy0, wz0 = widths_aniso(psi0, g)
print("  E0=%.6f 宽=(%.3f,%.3f,%.3f)" % (E0, wx0, wy0, wz0))

# ---------- J1 各向异性 ----------
print("\n== J1 boost 各向异性 ==")
rows_j1 = []
for v in (0.2, 0.4):
    gm = gamma_of(v)
    psi_v = boost_state3d(psi0, g, v)
    wx, wy, wz = widths_aniso(psi_v, g)
    rows_j1.append((v, wx / wx0, wy / wy0, 1.0 / gm))
    print("  v=%.1f 宽x比=%.4f（1/g=%.4f）宽y比=%.4f"
          % (v, wx / wx0, 1.0 / gm, wy / wy0))
j1 = all(0.80 <= r[1] <= r[3] and 0.98 <= r[2] <= 1.02 for r in rows_j1)
print("  J1 -> %s" % ("PASS" if j1 else "FAIL"))

# ---------- J2/J3/J4/SV：v=0.2 全演化 ----------
v = 0.2
gm = gamma_of(v)
dt = 0.01
n_t = 20000
psi = boost_state3d(psi0, g, v)
E_spec = spectral_E(psi, g)
print("\n== J3 激发：v=0.2 boost 态 <E>=%.4f  E0=%.4f  超=%.1f%%"
      % (E_spec, E0, 100 * (E_spec / E0 - 1)))
j3 = 0.2 <= E_spec / E0 - 1.0 <= 0.5
print("  J3 -> %s" % ("PASS" if j3 else "FAIL"))

dec = np.exp(-1j * g["OM"] * dt)
ts, zs, errs = [], [], []
for n in range(1, n_t + 1):
    t = n * dt
    xc = v * t
    Vt = shift_x(V889, xc)
    psi = np.exp(-1j * Vt * dt * 0.5) * psi
    psi = np.fft.ifftn(dec * np.fft.fftn(psi))
    psi = np.exp(-1j * Vt * dt * 0.5) * psi
    if n % 10 == 0:
        cx, _ = rel_metrics(psi, g, xc)
        errs.append(abs(cx))
        col = psi[:, 16, 16]
        i0 = int(np.floor(cx)) % 32
        fr = cx - np.floor(cx)
        a, b, c = col[i0], col[(i0 + 1) % 32], col[(i0 + 2) % 32]
        z = a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr) \
            + c * (0.5 * fr * (fr + 1))
        ts.append(t)
        zs.append(z)
ts = np.asarray(ts)
zs = np.asarray(zs)
errs = np.asarray(errs)

m_early = ts <= 2.0
j2 = float(errs[m_early].max()) <= 0.05
print("\n== J2 跟阱：前 2 时间单位 max|com-阱心|=%.4f（<=0.05）-> %s"
      % (errs[m_early].max(), "PASS" if j2 else "FAIL"))

ph = np.unwrap(np.angle(zs))
win_rates = []
bounds = [0, 40, 80, 120, 160, 200]
for k in range(5):
    m = (ts >= bounds[k]) & (ts < bounds[k + 1])
    A = np.vstack([np.ones(m.sum()), ts[m]]).T
    win_rates.append(-float(np.linalg.lstsq(A, ph[m], rcond=None)[0][1]))
    dph = np.diff(ph[m])
    print("  窗%d t=[%d,%d] rate=%.4f 相位差跳: min=%.3f max=%.3f"
          % (k, bounds[k], bounds[k + 1], win_rates[k], dph.min(), dph.max()))
j4 = abs(win_rates[1] - win_rates[2]) / abs(win_rates[2]) <= 0.02
print("  J4 干净窗（窗1/窗2）相对差=%.2e（<=2%%）-> %s"
      % (abs(win_rates[1] - win_rates[2]) / abs(win_rates[2]),
         "PASS" if j4 else "FAIL"))

# ---------- SV 复跑干净窗 ----------
print("\n== SV 复跑干净窗 rate ==")
psi = boost_state3d(psi0, g, v)
zs2 = []
for n in range(1, n_t + 1):
    t = n * dt
    Vt = shift_x(V889, v * t)
    psi = np.exp(-1j * Vt * dt * 0.5) * psi
    psi = np.fft.ifftn(dec * np.fft.fftn(psi))
    psi = np.exp(-1j * Vt * dt * 0.5) * psi
    if n % 10 == 0:
        cx, _ = rel_metrics(psi, g, v * t)
        col = psi[:, 16, 16]
        i0 = int(np.floor(cx)) % 32
        fr = cx - np.floor(cx)
        a, b, c = col[i0], col[(i0 + 1) % 32], col[(i0 + 2) % 32]
        zs2.append(a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr)
                   + c * (0.5 * fr * (fr + 1)))
zs2 = np.asarray(zs2)
ph2 = np.unwrap(np.angle(zs2))
r2s = []
for k in (1, 2):
    m = (ts >= bounds[k]) & (ts < bounds[k + 1])
    A = np.vstack([np.ones(m.sum()), ts[m]]).T
    r2s.append(-float(np.linalg.lstsq(A, ph2[m], rcond=None)[0][1]))
sv = abs(r2s[0] - win_rates[1]) / abs(win_rates[1]) <= 0.01
print("  复跑窗1 rate=%.6f（原 %.6f）-> SV %s"
      % (r2s[0], win_rates[1], "PASS" if sv else "FAIL"))

results = dict(
    J1=dict(passed=bool(j1), rows=rows_j1),
    J2=dict(passed=bool(j2), max_err=float(errs[m_early].max())),
    J3=dict(passed=bool(j3), ratio=E_spec / E0 - 1.0),
    J4=dict(passed=bool(j4), win_rates=win_rates),
    SV=dict(passed=bool(sv), rate=r2s[0]),
    E0=E0, E_spec=E_spec)
keys = ("J1", "J2", "J3", "J4", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1080_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
vs_ = [r[0] for r in rows_j1]
ax.plot(vs_, [r[1] for r in rows_j1], "o-", label=r"宽$_x$比（实测）")
ax.plot(vs_, [r[3] for r in rows_j1], "s--", label=r"$1/\gamma$（连续预期）")
ax.plot(vs_, [r[2] for r in rows_j1], "^-", label=r"宽$_y$比")
ax.set_xlabel("$v$")
ax.set_ylabel("宽度比")
ax.set_title("J1 boost 各向异性（x 收缩、yz 不变）")
ax.legend(fontsize=8)

ax = axes[0, 1]
m = ts <= 2.0
ax.plot(ts[m], errs[m] * 0 + (ts[m] * v), "-", label="阱心")
ax.plot(ts[m], ts[m] * v - errs[m], ".", ms=3, label=r"$x_{\rm com}$")
ax.set_xlabel("$t$")
ax.set_ylabel("位置（格）")
ax.set_title("J2 跟阱（前 2 时间单位）")
ax.legend(fontsize=8)

ax = axes[1, 0]
centers = [(bounds[k] + bounds[k + 1]) / 2 for k in range(5)]
ax.plot(centers, win_rates, "o-")
ax.axhline(E0 / gm, color="tab:green", ls="--",
           label=r"$E_0/\gamma=%.3f$" % (E0 / gm))
ax.axvspan(bounds[1], bounds[2], color="tab:blue", alpha=0.08,
           label="干净窗")
ax.set_xlabel("$t$")
ax.set_ylabel("分窗相位率")
ax.set_title("J4 分窗钟率（窗0 弛豫、窗3/4 跨界伪影）")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.bar([0], [E0], label=r"$E_0$（静止基态）")
ax.bar([1], [E_spec], label=r"$\langle E\rangle$（boost 态谱权）")
ax.axhline(E0 * gm, color="gray", ls=":", label=r"$\gamma E_0$")
ax.set_xticks([0, 1])
ax.set_ylabel("能量")
ax.set_title("J3 boost 态激发（+%.0f%%）" % (100 * (E_spec / E0 - 1)))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1080_3d_clock_recon.png", dpi=150)
print("\n图已存 images/p1080_3d_clock_recon.png")
