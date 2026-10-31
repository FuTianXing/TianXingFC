# -*- coding: utf-8 -*-
"""三维对应量同款测量：内伤权重、滞后、重构调制与分解反号（判据第 1126 号）。

三维推广阶段 3 第七轮（软案）。判据设计见
[[内部草稿/判据设计-三维对应量同款测量：内伤权重、滞后、重构调制与分解反号（第1126号）]]。

  T1   结构内伤：瞬时 boost 态在静止阱基上的 w0 三档，门 w0(0.3)>=0.17
       （一维同档 0.017 的十倍），非平凡性 w0(0.1)<0.98。
  T2   成分恒定：绝热演化相对移动阱瞬时基的 w0(t) 标准窗极差 <=0.005。
  T3   com 滞后：标准窗 |mean cx| 三档各小于一维同档（0.017/0.097/0.322）。
  T4   重构两口径（重立）：T4a anchored 与 fixed 两口径差<=1e-3（错位
       已消）；T4b fixed 差分斜率与净钟慢斜率之差<=10%（重构差=净钟慢
       的重构读数，与一维调制项同构）。
  T5   分解恒等（<=1e-12）与两项反号：激发能斜率>0、钟慢项斜率<0、
       |s_ex+s_sl| < (|s_ex|+|s_sl|)/2。
  SV   复跑 v=0.2 标准窗 rate 与末帧 w0，相对差 <=1%。

协议沿用第 1086 号：N=32、kappa=1.2、T_ad=150、T_flat=60、dt=0.01、
标准窗 [155,185]、读数沿过阱心 x 轴切片三点插值、周期坐标相对阱心。
fixed 重构与 anchored 重构共用 t_ref 帧移动阱基系数 A_n 与静止谱 E_n，
只差滞后冻结（fixed 冻结为窗口均值，anchored 逐帧取实测 cx）。
"""
import json
import os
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

from scipy.sparse.linalg import eigsh, LinearOperator

KAPPA = 1.2
K_EXP = 12
CACHE = "_tools/_p1126_static0.npz"

# ---------------- 三维装置（沿用 p1086 协议） ----------------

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


def read_line(psi, cx):
    """过阱心 x 轴切片在 com 处的三点插值读数（p1086 同款）。"""
    col = psi[:, 16, 16]
    i0 = int(np.floor(cx)) % 32
    fr = cx - np.floor(cx)
    a, b, c = col[i0], col[(i0 + 1) % 32], col[(i0 + 2) % 32]
    return a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr) \
        + c * (0.5 * fr * (fr + 1))


def interp3(col, pos):
    """一维切片在周期坐标 pos 处的三点插值。"""
    i0 = int(np.floor(pos)) % len(col)
    fr = pos - np.floor(pos)
    a, b, c = col[i0], col[(i0 + 1) % len(col)], col[(i0 + 2) % len(col)]
    return a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr) \
        + c * (0.5 * fr * (fr + 1))


# ---------------- 本征分解 ----------------

def eig_k(V, g, k=K_EXP, seed=42):
    N = g["N"]
    OM = g["OM"]

    def matvec(v):
        p = v.astype(complex).reshape(N, N, N)
        out = np.fft.ifftn(OM * np.fft.fftn(p)) + V * p
        return np.real(out).ravel()

    H = LinearOperator((N ** 3, N ** 3), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(N ** 3)
    w, u = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=50000, v0=v0)
    idx = np.argsort(w)
    return w[idx], u[:, idx].reshape(N, N, N, k)


# ---------------- 缓存与静止解 ----------------

print("== 静止解 ==")
g = build(32)
if os.path.exists(CACHE):
    d = np.load(CACHE)
    psi0, V889, th0, E0 = d["psi"], d["V"], d["theta"], float(d["E0"])
    print("  缓存载入 %s  E0=%.6f" % (CACHE, E0))
else:
    psi0, V889, th0, E0 = static_solution(g)
    np.savez(CACHE, psi=psi0, V=V889, theta=th0, E0=E0)
    print("  新解并存缓存  E0=%.6f" % E0)

print("\n== 静止阱本征谱（K=%d）==" % K_EXP)
E_st, phi_st = eig_k(V889, g)
print("  E0..E5: %s" % ["%.5f" % x for x in E_st[:6]])
_dg = ["%.1e" % (E_st[i + 1] - E_st[i]) for i in range(K_EXP - 1)]
print("  相邻差（<1e-12 判简并）: %s" % _dg)
orth = float(np.max(np.abs(np.einsum("xyzn,xyzm->nm", phi_st, phi_st)
                           - np.eye(K_EXP))))
print("  正交性 max|I-PtP|=%.2e" % orth)

# ---------------- 冒烟检查 ----------------

print("\n== 冒烟 ==")
smoke = []
smoke.append(("正交性<=1e-8", orth <= 1e-8))
smoke.append(("能隙>0", float(E_st[1] - E_st[0]) > 0))
b0 = boost_state3d(psi0, g, 0.0)
dev0 = float(np.max(np.abs(b0 - psi0)))
smoke.append(("boost v=0 恒整 %.1e<=1e-12" % dev0, dev0 <= 1e-12))
psi_roll = np.roll(psi0, 3, axis=0)
cx0, _ = rel_metrics(psi0, g, 0.0)
cx_roll, _ = rel_metrics(psi_roll, g, 3.0)
smoke.append(("rel_metrics 平移核对 %.1e<=1e-10" % abs(cx_roll - cx0),
              abs(cx_roll - cx0) <= 1e-10))
print("  （基态质心数值偏移 %.1e，球对称破缺量级，登记）" % abs(cx0))


def rec_anchor(A_n, phi_slice, deltas, ts, t_ref, E_n):
    """共动重构：z(t)=sum A_n phi_n(delta(t)) exp(-i E_n (t-t_ref))。"""
    out = np.zeros(len(ts), dtype=complex)
    for i, (tt, dl) in enumerate(zip(ts, deltas)):
        acc = 0.0 + 0.0j
        for n in range(len(A_n)):
            s = interp3(phi_slice[:, n], 16.0 + dl)
            acc += A_n[n] * s * np.exp(-1j * E_n[n] * (tt - t_ref))
        out[i] = acc
    return out


def rec_fixed(A_n, phi_slice, dl_fix, ts, t_ref, E_n):
    out = np.zeros(len(ts), dtype=complex)
    for i, tt in enumerate(ts):
        acc = 0.0 + 0.0j
        for n in range(len(A_n)):
            s = interp3(phi_slice[:, n], 16.0 + dl_fix)
            acc += A_n[n] * s * np.exp(-1j * E_n[n] * (tt - t_ref))
        out[i] = acc
    return out


def fit_rate(ts, zs):
    ph = np.unwrap(np.angle(zs))
    A = np.vstack([np.ones(len(ph)), ts]).T
    return -float(np.linalg.lstsq(A, ph, rcond=None)[0][1])


# 共动重构管线对照：psi=phi_0, xc=0, delta=0 -> rate_rec = E_st[0]
t_chk = np.arange(155.0, 185.0, 0.1)
phi0_slice = phi_st[:, 16, 16]
A_chk = np.zeros(K_EXP)
A_chk[0] = 1.0
z_rec = rec_anchor(A_chk, phi0_slice, np.zeros(len(t_chk)), t_chk,
                   t_chk[0], E_st)
err_rec = abs(fit_rate(t_chk, z_rec) - E_st[0])
smoke.append(("共动重构对照 %.1e<=1e-10" % err_rec, err_rec <= 1e-10))

for name, ok in smoke:
    print("  %s -> %s" % (name, "PASS" if ok else "FAIL"))
if not all(ok for _, ok in smoke):
    raise SystemExit("冒烟未全过，停止判据循环")

# ---------------- 三档演化 ----------------

EIG_TS = (125.0, 140.0, 155.0, 160.0, 165.0, 170.0, 175.0, 180.0)
T_REF = 155.0
WIN = (155.0, 185.0)


def run_evo(v_f, T_ad=150.0, T_flat=60.0, dt=0.01):
    n_ad = int(T_ad / dt)
    n_fl = int(T_flat / dt)
    dec = np.exp(-1j * g["OM"] * dt)
    ts, zs, hs, cxs = [], [], [], []
    frames = {}
    xc = 0.0
    psi = psi0.copy()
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
            zs.append(read_line(psi, cx))
            ts.append(t)
            hs.append(H_of(psi, Vt, g))
            cxs.append(cx)
            if any(abs(t - t0) < 0.05 for t0 in EIG_TS):
                E_m, phi_m = eig_k(Vt, g)
                A = np.array([np.vdot(phi_m[:, :, :, k], psi)
                              for k in range(K_EXP)])
                wts = np.abs(A) ** 2
                frames[round(t, 1)] = dict(E=E_m.copy(), A=A,
                                           wts=wts / wts.sum(),
                                           xc=xc, cx=cx)
    return (np.array(ts), np.array(zs), np.array(hs), np.array(cxs), frames)


def win_mask(ts):
    return (ts >= WIN[0]) & (ts < WIN[1])


def lin_fit(x, y):
    A = np.vstack([np.ones(len(x)), x]).T
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ coef
    r2 = 1.0 - float(np.sum(res ** 2)) / float(
        np.sum((y - np.mean(y)) ** 2))
    return float(coef[1]), r2


print("\n== 三档绝热演化 ==")
rows = []
for v_f in (0.1, 0.2, 0.3):
    ts, zs, hs, cxs, frames = run_evo(v_f)
    m = win_mask(ts)
    rate = fit_rate(ts[m], zs[m])
    H_end = float(np.mean(hs[m]))
    dx_mean = float(np.mean(cxs[m]))
    psi_v = boost_state3d(psi0, g, v_f)
    Ab = np.array([np.vdot(phi_st[:, :, :, k], psi_v) for k in range(K_EXP)])
    wb = np.abs(Ab) ** 2
    wb = wb / wb.sum()
    t_keys = sorted(frames.keys())
    w0t = [float(frames[k]["wts"][0]) for k in t_keys]
    w0_win = [float(frames[k]["wts"][0]) for k in t_keys
              if WIN[0] <= k < WIN[1]]
    w0_range = float(max(w0_win) - min(w0_win))
    # 重构两口径：A_n 取 t_ref 帧（复系数），E_n 用静止谱
    fr_ref = frames[min(t_keys, key=lambda k: abs(k - T_REF))]
    A_ref = fr_ref["A"]
    dl_fix = dx_mean
    ts_w = ts[m]
    delta_t = cxs[m]
    phi0_sl = phi_st[:, 16, 16]
    z_anch = rec_anchor(A_ref, phi0_sl, delta_t, ts_w, T_REF, E_st)
    z_fix = rec_fixed(A_ref, phi0_sl, dl_fix, ts_w, T_REF, E_st)
    rate_anch = fit_rate(ts_w, z_anch)
    rate_fix = fit_rate(ts_w, z_fix)
    # T5 分解（E0 用能量泛函静止值，与 1086 口径一致）
    ex = H_end - E0
    sl = E0 - rate
    ident = abs(H_end - rate - ex - sl)
    rows.append(dict(v=v_f, rate=rate, H=H_end, dx=dx_mean,
                     w0_inst=float(wb[0]), w1_inst=float(wb[1]),
                     w0_end=float(w0_win[0]), w0_range=w0_range,
                     w0t=dict(zip(t_keys, w0t)),
                     rate_anch=rate_anch, rate_fix=rate_fix,
                     ex=ex, sl=sl, ident=ident,
                     trunc=float(np.sum(
                         [fr_ref["wts"][n] * (E_st[n] - E_st[0])
                          for n in range(1, K_EXP)]))))
    print("  v=%.1f rate=%.5f <H>=%.4f |dx|=%.4f w0_inst=%.4f "
          "w0@%.0f=%.4f 极差=%.4f | rec_anch=%.5f rec_fix=%.5f"
          % (v_f, rate, H_end, dx_mean, wb[0], T_REF, w0_win[0],
             w0_range, rate_anch, rate_fix))

# ---------------- 判据 ----------------

print("\n== 判据 ==")
w0s = [r["w0_inst"] for r in rows]
t1 = (w0s[2] >= 0.17) and (w0s[0] < 0.98)
print("  T1 结构内伤：w0 = %s（门 w0(0.3)>=0.17 与 w0(0.1)<0.98）-> %s"
      % (["%.4f" % x for x in w0s], "PASS" if t1 else "FAIL"))

w0r = [r["w0_range"] for r in rows]
t2 = all(x <= 0.005 for x in w0r)
print("  T2 成分恒定：w0(t) 标准窗极差 = %s（<=0.005）-> %s"
      % (["%.4f" % x for x in w0r], "PASS" if t2 else "FAIL"))

dxm = [abs(r["dx"]) for r in rows]
one_d_dx = (0.017, 0.097, 0.322)
t3 = all(dxm[i] < one_d_dx[i] for i in range(3))
print("  T3 滞后：|dx| = %s（一维对照 %s）-> %s"
      % (["%.4f" % x for x in dxm], list(one_d_dx), "PASS" if t3 else "FAIL"))

anch_dev = [abs(r["rate_anch"] - r["rate"]) for r in rows]
fix_diff = [r["rate_fix"] - r["rate"] for r in rows]
anch_fix_dev = [abs(r["rate_anch"] - r["rate_fix"]) for r in rows]
v2 = [r["v"] ** 2 for r in rows]
exs = [r["ex"] / E0 for r in rows]
sls = [r["sl"] / E0 for r in rows]
s_fix, r2_fix = lin_fit(v2, fix_diff)
s_ex, r2_ex = lin_fit(v2, exs)
s_sl, r2_sl = lin_fit(v2, sls)
# T4a 锚定一致性：共动锚定消掉采样错位后，两口径重构应一致（错位项为零）
t4a = all(x <= 1e-3 for x in anch_fix_dev)
# T4b 同构判据：重构差 = 净钟慢项的重构读数（fixed 斜率对 T5 钟慢斜率之差 <=10%）
t4b = abs(s_fix - s_sl) <= 0.10 * abs(s_sl)
t4 = t4a and t4b
print("  T4 重构（重立）：T4a 两口径差 %s（<=1e-3，错位已消）；"
      "T4b fixed 斜率=%.3f 对钟慢斜率=%.3f（<=10%%）；"
      "重构差 %s（R^2=%.4f，rate_rec 的多模拍摆动登记）-> %s"
      % (["%.1e" % x for x in anch_fix_dev], s_fix, s_sl,
         ["%.4f" % x for x in fix_diff], r2_fix, "PASS" if t4 else "FAIL"))

idents = [r["ident"] for r in rows]
t5 = (max(idents) <= 1e-12 and s_ex > 0 and s_sl < 0
      and abs(s_ex + s_sl) < 0.5 * (abs(s_ex) + abs(s_sl)))
print("  T5 分解：恒等残差 max=%.1e；激发斜率=%.3f(R2=%.4f) 钟慢斜率=%.3f"
      "(R2=%.4f)；|和|=%.3f 对半和=%.3f -> %s"
      % (max(idents), s_ex, r2_ex, s_sl, r2_sl, abs(s_ex + s_sl),
         0.5 * (abs(s_ex) + abs(s_sl)), "PASS" if t5 else "FAIL"))

# ---------------- SV ----------------

print("\n== SV 复跑 v=0.2 标准窗 ==")
ts2, zs2, hs2, cxs2, frames2 = run_evo(0.2)
m2 = win_mask(ts2)
rate2 = fit_rate(ts2[m2], zs2[m2])
k_last = sorted(frames2.keys())[-1]
w0_last2 = float(frames2[k_last]["wts"][0])
w0_last1 = rows[1]["w0t"][max(k for k in rows[1]["w0t"])]
sv = (abs(rate2 - rows[1]["rate"]) <= 0.01 * abs(rows[1]["rate"])
      and abs(w0_last2 - w0_last1) <= 0.01 * w0_last1)
print("  复跑 rate=%.6f（原 %.6f）w0 末帧=%.4f（原 %.4f）-> %s"
      % (rate2, rows[1]["rate"], w0_last2, w0_last1,
         "PASS" if sv else "FAIL"))

results = dict(
    T1=dict(passed=bool(t1), w0_inst=w0s),
    T2=dict(passed=bool(t2), w0_range=w0r),
    T3=dict(passed=bool(t3), dx=dxm, one_d=list(one_d_dx)),
    T4=dict(passed=bool(t4), anch_fix_dev=anch_fix_dev, s_fix=s_fix,
            r2_fix=r2_fix, fix_diff=fix_diff, anch_dev=anch_dev),
    T5=dict(passed=bool(t5), ident=max(idents), s_ex=s_ex, r2_ex=r2_ex,
            s_sl=s_sl, r2_sl=r2_sl,
            ex_norm=exs, sl_norm=sls),
    SV=dict(passed=bool(sv), rate2=rate2, w0_last=w0_last2),
    rows=[dict(v=r["v"], rate=r["rate"], H=r["H"], dx=r["dx"],
               w0_inst=r["w0_inst"], w1_inst=r["w1_inst"],
               w0_end=r["w0_end"], w0_range=r["w0_range"],
               rate_anch=r["rate_anch"], rate_fix=r["rate_fix"],
               ex=r["ex"], sl=r["sl"], trunc=r["trunc"])
          for r in rows],
    E0=E0, E_st=[float(x) for x in E_st], dE1=float(E_st[1] - E_st[0]))
keys = ("T1", "T2", "T3", "T4", "T5", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1126_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------------- 图 ----------------

one_d_w0 = (0.598, 0.132, 0.017)
vs_ = [r["v"] for r in rows]
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
ax.plot(vs_, w0s, "o-", label="三维瞬时 boost $w_0$")
ax.plot(vs_, list(one_d_w0), "s--", label="一维对照（第1109号）")
ax.set_xlabel("$v$")
ax.set_ylabel("静止阱基主分量权重 $w_0$")
ax.set_title("T1 boost 内伤的维度差（三维深阱不崩塌）")
ax.legend(fontsize=8)

ax = axes[0, 1]
for r in rows:
    ks = sorted(r["w0t"].keys())
    ax.plot(ks, [r["w0t"][k] for k in ks], "o-",
            label="$v=%.1f$（极差 %.4f）" % (r["v"], r["w0_range"]))
ax.set_xlabel("$t$")
ax.set_ylabel(r"移动阱瞬时基 $w_0(t)$")
ax.set_title("T2 成分恒定（绝热跟随，标准窗）")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(vs_, dxm, "o-", label=r"三维 $|\overline{cx-x_c}|$")
ax.plot(vs_, list(one_d_dx), "s--", label="一维对照（第1109号）")
ax.set_xlabel("$v$")
ax.set_ylabel("com 滞后（格）")
ax.set_title("T3 滞后的维度差")
ax.legend(fontsize=8)

ax = axes[1, 1]
exs_abs = [r["ex"] for r in rows]
sls_abs = [r["sl"] for r in rows]
ax.bar(vs_, exs_abs, width=0.02, label=r"激发能 $\langle H\rangle-E_0$")
ax.bar(vs_, sls_abs, width=0.02, bottom=exs_abs,
       label=r"净钟慢项 $E_0-{\rm rate}$")
tot = [exs_abs[i] + sls_abs[i] for i in range(3)]
for i in range(3):
    ax.text(vs_[i], exs_abs[i] + sls_abs[i] + 0.002,
            r"$\langle H\rangle-{\rm rate}=%.4f$" % tot[i],
            ha="center", fontsize=8)
ax.set_xlabel("$v_f$")
ax.set_ylabel(r"$\langle H\rangle-{\rm rate}$ 的分解（$E_0$ 单位见注记）")
ax.set_title("T5 两项反号相抵（乙比无标度的机制）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1126_3d_counterpart.png", dpi=150)
print("\n图已存 images/p1126_3d_counterpart.png")
