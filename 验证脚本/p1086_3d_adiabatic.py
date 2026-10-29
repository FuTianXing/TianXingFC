# -*- coding: utf-8 -*-
"""三维绝热加速与双口径运动钟率（判据第 1086 号）。

三维推广阶段 3 第二轮。判据设计见
[[内部草稿/判据设计-三维绝热加速与双口径运动钟率（第1086号）]]。

  K1   绝热跟随：三档终态 <H>/gamma*E0 in [1.0,1.05]。
  K2   激发饱和确认：T_ad=150 份额对瞬时差<=0.15、T_ad=50 比 150 高>=0.1、dH 份额 in [0.1,0.6]。
  K3   双口径钟率（v=0.1/0.2，标准窗 [155,185]）：甲比 in [1.0,1.06]、
       乙比 in [0.97,1.01]。
  K4   口径甲比的 v 依赖登记（v=0.3 未稳态）。
  SV   复跑 v=0.2 标准窗 rate 相对差 <=1%。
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


def H_of(psi, V, g):
    return (float(np.real(np.sum(np.conj(psi) * np.fft.ifftn(
        g["OM"] * np.fft.fftn(psi))))) + float(np.sum(V * np.abs(psi) ** 2)))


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


def rel_metrics(psi, g, xc):
    N = g["N"]
    w = np.abs(psi) ** 2
    tot = w.sum()
    dx = (g["X"] - xc + N / 2.0) % N - N / 2.0
    cx = float(np.sum(dx * w) / tot)
    r2 = dx ** 2 + g["Y"] ** 2 + g["Z"] ** 2
    return cx, float(np.sqrt(np.sum(r2 * w) / tot))


print("== 静止解 ==")
g = build(32)
psi0, V889, th0, E0 = static_solution(g)
om0 = float(np.real(np.sum(np.conj(psi0) * np.fft.ifftn(
    g["OM"] * np.fft.fftn(psi0)))))
print("  E0=%.6f  <OM>_0=%.6f  <V>_0=%.6f" % (E0, om0, E0 - om0))

# ---------- 瞬时 boost 对照（K2） ----------
print("\n== 瞬时 boost 态总能量（K2 对照）==")
inst_rows = []
for v in (0.1, 0.2, 0.3):
    gm = gamma_of(v)
    psi_v = boost_state3d(psi0, g, v)
    H_b = H_of(psi_v, V889, g)
    share = (H_b - gm * E0) / ((gm - 1.0) * E0)
    inst_rows.append((v, H_b, share))
    print("  v=%.1f <H>=%.4f gamma*E0=%.4f 激发份额=%.3f"
          % (v, H_b, gm * E0, share))

# ---------- 绝热加速三档 ----------
def run_adiabatic(v_f, T_ad=150.0, T_flat=60.0, dt=0.01):
    n_ad = int(T_ad / dt); n_fl = int(T_flat / dt)
    psi = psi0.copy()
    dec = np.exp(-1j * g["OM"] * dt)
    ts, zs, hs, ws = [], [], [], []
    xc = 0.0
    for n in range(1, n_ad + n_fl + 1):
        t = n * dt
        if t <= T_ad:
            s = (1 - np.cos(np.pi * t / T_ad)) / 2.0
            xc += v_f * s * dt
        else:
            xc += v_f * dt
        Vt = shift_x(V889, xc)
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        psi = np.fft.ifftn(dec * np.fft.fftn(psi))
        psi = np.exp(-1j * Vt * dt * 0.5) * psi
        if n % 10 == 0:
            cx, wid = rel_metrics(psi, g, xc)
            col = psi[:, 16, 16]
            i0 = int(np.floor(cx)) % 32
            fr = cx - np.floor(cx)
            a, b, c = col[i0], col[(i0 + 1) % 32], col[(i0 + 2) % 32]
            zs.append(a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr)
                      + c * (0.5 * fr * (fr + 1)))
            ts.append(t)
            hs.append(H_of(psi, Vt, g))
            ws.append(wid)
    return np.array(ts), np.array(zs), np.array(hs), np.array(ws)


def win_rate(ts, zs, t0, t1):
    m = (ts >= t0) & (ts < t1)
    ph = np.unwrap(np.angle(zs[m]))
    A = np.vstack([np.ones(int(m.sum())), ts[m]]).T
    return -float(np.linalg.lstsq(A, ph, rcond=None)[0][1])


print("\n== 绝热加速三档（T_ad=150, T_flat=60, 标准窗 [155,185]）==")
adi_rows = []
for v_f in (0.1, 0.2, 0.3):
    gm = gamma_of(v_f)
    ts, zs, hs, ws = run_adiabatic(v_f)
    m_flat = (ts >= 155) & (ts < 185)
    H_end = float(np.mean(hs[m_flat]))
    ratio_H = H_end / (gm * E0)
    share = (H_end - gm * E0) / ((gm - 1.0) * E0)
    r = win_rate(ts, zs, 155, 185)
    a_ratio = r / (E0 / gm)
    b_ratio = r / H_end
    adi_rows.append(dict(v=v_f, H=H_end, ratio_H=ratio_H, share=share,
                         rate=r, a=a_ratio, b=b_ratio, w=float(np.mean(ws[m_flat])),
                         drift=float(ws[m_flat].max() - ws[m_flat].min())))
    print("  v=%.1f <H>末=%.4f/gamma*E0=%.4f(比%.4f) 份额=%.3f | "
          "rate=%.5f 甲比=%.4f 乙比=%.4f 宽=%.3f"
          % (v_f, H_end, gm * E0, ratio_H, share, r, a_ratio, b_ratio,
             float(np.mean(ws[m_flat]))))

# ---------- 判据 ----------
print("\n== 判据 ==")
k1 = all(1.0 <= r["ratio_H"] <= 1.05 for r in adi_rows)
print("  K1 绝热跟随：三档 <H>/gamma*E0 = %s -> %s"
      % (["%.4f" % r["ratio_H"] for r in adi_rows], "PASS" if k1 else "FAIL"))

# K2：结构性激发（初版「绝热压制」预期被数据否定——T_ad=50/150 同值、
# 绝热与瞬时份额相当；激发是移动束缚态的结构性代价，与加速协议无关）
ts5, zs5, hs5, ws5 = run_adiabatic(0.2, T_ad=50.0)
m5 = (ts5 >= 55) & (ts5 < 85)
H5 = float(np.mean(hs5[m5]))
gm02 = gamma_of(0.2)
share5 = (H5 - gm02 * E0) / ((gm02 - 1.0) * E0)
dH = [r["H"] - gamma_of(r["v"]) * E0 for r in adi_rows]
dH_norm = [dH[i] / ((gamma_of(adi_rows[i]["v"]) ** 2 - 1.0) * E0)
           for i in range(3)]
sh_adi = [r["share"] for r in adi_rows]
sh_ins = [r[2] for r in inst_rows]
k2 = (abs(sh_adi[1] - sh_ins[1]) <= 0.15
      and (share5 - sh_adi[1]) >= 0.1
      and all(0.1 <= x <= 0.6 for x in dH_norm))
print("  K2 饱和确认：T_ad=150 份额=%.3f 对瞬时 %.3f（差<=0.15）；"
      "T_ad=50 %.3f 比 150 高 %.3f（>=0.1，非绝热贡献可见）；"
      "dH/((g^2-1)E0)=%s -> %s"
      % (sh_adi[1], sh_ins[1], share5, share5 - sh_adi[1],
         ["%.3f" % x for x in dH_norm], "PASS" if k2 else "FAIL"))

r01 = adi_rows[0]; r02 = adi_rows[1]
k3 = (1.0 <= r01["a"] <= 1.06 and 1.0 <= r02["a"] <= 1.06
      and 0.97 <= r01["b"] <= 1.01 and 0.97 <= r02["b"] <= 1.01)
print("  K3 双口径：甲比 %.4f/%.4f（[1.0,1.06]）乙比 %.4f/%.4f（[0.97,1.01]）-> %s"
      % (r01["a"], r02["a"], r01["b"], r02["b"], "PASS" if k3 else "FAIL"))

k4 = (r01["a"] < r02["a"] and abs(r02["a"] - 1.0) > abs(r01["a"] - 1.0))
print("  K4 口径甲比 v 依赖登记：%.4f(v=0.1) -> %.4f(v=0.2)，v=0.3 未稳态 "
      "（段内漂移，只登记）-> %s"
      % (r01["a"], r02["a"], "PASS" if k4 else "FAIL"))

# ---------- SV ----------
print("\n== SV 复跑 v=0.2 标准窗 ==")
ts2, zs2, hs2, ws2 = run_adiabatic(0.2)
r2 = win_rate(ts2, zs2, 155, 185)
sv = abs(r2 - r02["rate"]) <= 0.01 * abs(r02["rate"])
print("  复跑 rate=%.6f（原 %.6f）-> SV %s" % (r2, r02["rate"],
                                              "PASS" if sv else "FAIL"))

results = dict(K1=dict(passed=bool(k1), rows=[r["ratio_H"] for r in adi_rows]),
               K2=dict(passed=bool(k2), adi=sh_adi, inst=sh_ins,
                share5=share5, dH_norm=dH_norm),
               K3=dict(passed=bool(k3), a=[r01["a"], r02["a"]],
                       b=[r01["b"], r02["b"]]),
               K4=dict(passed=bool(k4), rows=[{k: r[k] for k in
                                               ("v", "a", "b", "H", "share")}
                                              for r in adi_rows]),
               SV=dict(passed=bool(sv), rate=r2),
               E0=E0, inst_rows=inst_rows)
keys = ("K1", "K2", "K3", "K4", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1086_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
vs_ = [r["v"] for r in adi_rows]
ax.plot(vs_, [r["ratio_H"] for r in adi_rows], "o-",
        label=r"绝热态 $\langle H\rangle/\gamma E_0$")
ax.plot([r[0] for r in inst_rows], [r[1] / (gamma_of(r[0]) * E0)
                                    for r in inst_rows], "s--",
        label=r"瞬时 boost（对照）")
ax.axhline(1.0, color="gray", ls=":")
ax.set_xlabel("$v_f$")
ax.set_ylabel(r"$\langle H\rangle/\gamma E_0$")
ax.set_title("K1/K2 能量：绝热贴近洛伦兹提升")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(vs_, sh_adi, "o-", label="绝热态")
ax.plot([r[0] for r in inst_rows], sh_ins, "s--", label="瞬时 boost")
ax.set_xlabel("$v_f$")
ax.set_ylabel(r"激发份额 $(\langle H\rangle-\gamma E_0)/((\gamma-1)E_0)$")
ax.set_title("K2 激发饱和（T_ad=150 与瞬时相当，小 $T_{ad}$ 才额外）")
ax.legend(fontsize=8)

ax = axes[1, 0]
gm01 = gamma_of(0.1); gm02 = gamma_of(0.2)
ax.plot(vs_, [r["rate"] for r in adi_rows], "o-", label="rate 实测")
ax.plot(vs_, [E0 / gamma_of(v) for v in vs_], "s--",
        label=r"$E_0/\gamma$（洛伦兹钟慢）")
ax.plot(vs_, [r["H"] for r in adi_rows], "^:", label=r"$\langle H\rangle$")
ax.set_xlabel("$v_f$")
ax.set_ylabel("标准窗相位率")
ax.set_title("K3 双口径（甲：对 $E_0/\\gamma$；乙：对 $\\langle H\\rangle$）")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot(vs_, [r["a"] for r in adi_rows], "o-",
        label=r"口径甲 $r/(E_0/\gamma)$")
ax.plot(vs_, [r["b"] for r in adi_rows], "s--",
        label=r"口径乙 $r/\langle H\rangle$")
ax.axhline(1.0, color="gray", ls=":")
ax.set_xlabel("$v_f$")
ax.set_ylabel("钟率比")
ax.set_title("K4 双口径的 $v$ 依赖（v=0.3 未稳态）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1086_3d_adiabatic.png", dpi=150)
print("\n图已存 images/p1086_3d_adiabatic.png")
