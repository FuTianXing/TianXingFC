# -*- coding: utf-8 -*-
"""共动系准模的非微扰构造：色散谷下移、投影准模性与外推判据（判据第 1134 号）。

三维推广硬案第一轮（D5 已裁：准模能量 = 共动系伽利略型哈密顿本征值）。
判据设计见 [[内部草稿/判据设计-共动系准模的非微扰构造：色散谷下移、投影准模性与外推判据（第1134号）]]。

  SV1  H_v 在 v=0 还原静止谱（|dE|<=1e-10，一维三维各查）。
  Q1a  三维 E_v(v) 对 v^2 线性 R^2>=0.98，系数为负、|系数| in [0.2,1.2]（E0 归一）。
  Q1b  一维同口径，色散谷预判 -0.5±0.15。
  Q2a  三维拖动终态对 phi_v 投影 w0_v>=0.5；boost 态登记。
  Q2b  一维 boost 态的 w0_v 对静止基 w_0 判别：w0_v>w_0 裁「基不对」，
       否则裁「态不纯」。
  Q3   T_ad 外推：一维 50/150/1500、三维 150/1500（v=0.2），<H> 对 E_v
       间隙收窄 >=30%（不动则结构性代价定案）。
  Q4   一维 |E_v 系数| >= 0.6 x |净钟慢斜率 0.52|（第 1116 号 20 倍缺口关闭）。
  SV2  复跑三维 H_v（v=0.2）eigsh，E_v 相对差 <=1e-8。

顺手审计（不占判据号）：三维 v=0.3 的 w0(t) 帧加密（6->12 帧）重查极差，
登记第 1126 号 T2 贴门悬案。

装置：三维 p1126 协议（N=32、kappa=1.2、缓存 _p1126_static0.npz）；
一维 p1109 协议（N=2048、kappa=2e-4、宽 8 阱，import p1004_budget_split）。
H_v = OM + V(xi) - v*px：动量表象乘子 -v*K_x，实算符、自伴。
T_ad=1500 档阱总位移 162 格（三维绕盒 5 圈）：镜像阱与波包共动等速、
间距恒定，不引入新伪影（周期镜像自洽，判据设计文档协议声明）。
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

from scipy.sparse.linalg import eigsh, LinearOperator
import sys
sys.path.insert(0, "验证脚本")
import p1004_budget_split as m1d

K_EXP = 12

# ================= 一维装置（p1109 协议） =================

print("== 一维静止解（p1109 协议，kappa=2e-4、宽 8）==")
N1 = m1d.N
X1 = m1d.X
K1 = m1d.K
OM1 = m1d.OM
KAPPA1 = 2.0e-4
src0 = np.exp(-0.5 * (X1 / 8.0) ** 2) / (np.sqrt(2.0 * np.pi) * 8.0)
psi_1 = np.exp(-0.5 * (X1 / 8.0) ** 2).astype(complex)
psi_1 /= np.sqrt(np.sum(np.abs(psi_1) ** 2))
V_prev = np.zeros(N1)
for _ in range(300):
    V_new = m1d.root_well(m1d.poisson_field(m1d.t00_density(psi_1, V_prev),
                                            KAPPA1))
    psi1, _ = m1d.ground_state_eig(V_new)
    psi_1 = 0.7 * psi_1 + 0.3 * psi1
    psi_1 /= np.sqrt(np.sum(np.abs(psi_1) ** 2))
    V_prev = V_new
    if float(np.sqrt(np.sum(np.abs(psi1 - psi_1) ** 2))) < 1e-9:
        break
V1d = m1d.root_well(m1d.poisson_field(m1d.t00_density(psi_1, V_prev), KAPPA1))
psi0_1d, E0_1d = m1d.ground_state_eig(V1d)
print("  E0_1d=%.6f（迭代 %d 轮）" % (E0_1d, _ + 1))


def H1d_of(p, V):
    return (float(np.real(np.vdot(np.fft.fft(p), OM1 * np.fft.fft(p))) / N1)
            + float(np.sum(V * np.abs(p) ** 2)))


def _pavg_x(phi, K):
    """一维本征函数的动量期望 <p_x>（动量表象加权）。"""
    P = np.fft.fft(phi)
    return float(np.real(np.sum(K * np.abs(P) ** 2)
                         / np.sum(np.abs(P) ** 2)))


def _pavg_x3(phi, g):
    """三维本征函数的动量期望 <p_x>（动量表象加权）。"""
    P = np.fft.fftn(phi)
    return float(np.real(np.sum(g["KX"] * np.abs(P) ** 2)
                         / np.sum(np.abs(P) ** 2)))


def eig_hv_1d(V, v, k=K_EXP, seed=42):
    def matvec(x):
        p = x.astype(complex)
        out = np.fft.ifft((OM1 - v * K1) * np.fft.fft(p)) + V * p
        return out

    H = LinearOperator((N1, N1), matvec=matvec, dtype=np.complex128)
    v0 = (np.random.default_rng(seed).standard_normal(N1)
          + 1j * np.random.default_rng(seed + 1).standard_normal(N1))
    w, u = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=50000, v0=v0)
    idx = np.argsort(w)
    return w[idx], u[:, idx]


def run1d(v, T_ad, T_flat=60.0, dt=0.01):
    n_ad = int(T_ad / dt)
    n_fl = int(T_flat / dt)
    dec = np.exp(-1j * OM1 * dt)
    p = psi0_1d.copy()
    xc = 0.0
    ts, hs = [], []
    for n in range(1, n_ad + n_fl + 1):
        t = n * dt
        if t <= T_ad:
            s = (1 - np.cos(np.pi * t / T_ad)) / 2.0
            xc += v * s * dt
        else:
            xc += v * dt
        Vt = m1d.shift_periodic(V1d, xc)
        p = np.exp(-1j * Vt * dt * 0.5) * p
        p = np.fft.ifft(dec * np.fft.fft(p))
        p = np.exp(-1j * Vt * dt * 0.5) * p
        if n % 100 == 0:
            ts.append(t)
            hs.append(H1d_of(p, Vt))
    return p, xc, np.array(ts), np.array(hs)


# ================= 三维装置（p1126 协议 + KX） =================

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
    return dict(N=N, K2s=K2s, OM=OM, R=R, k1=k1, KX=KX, X=X, Y=Y, Z=Z)


def boost_state3d(psi_star, g, v):
    N = g["N"]
    k1 = g["k1"]
    PHX = np.exp(1j * k1.reshape(-1, 1, 1) * N / 2.0)
    F = np.fft.fftn(psi_star) * PHX
    order = np.argsort(k1)
    ka = k1[order]
    Fa = F[order]
    gm = 1.0 / np.sqrt(1.0 - v * v)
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
    return f[i0] * (1 - fr)[:, None, None] + f[i1] * fr[:, None, None]


def rel_metrics(psi, g, xc):
    w = np.abs(psi) ** 2
    dx = (g["X"] - xc + g["N"] / 2.0) % g["N"] - g["N"] / 2.0
    return float(np.sum(dx * w) / w.sum())


def eig_hv_3d(V, g, v, k=K_EXP, seed=42):
    """三维 H_v 谱：LOBPCG（复厄米块法；ARPACK 复版在本规模 Ritz 基失正交，
    见判据设计文档首跑事故留痕）。返回按本征值升序。"""
    from scipy.sparse.linalg import lobpcg
    N = g["N"]

    def matvec(x):
        xd = x.reshape(N ** 3, -1)
        out = np.empty(xd.shape, dtype=complex)
        for j in range(xd.shape[1]):
            p = xd[:, j].astype(complex).reshape(N, N, N)
            out[:, j] = (np.fft.ifftn(
                (g["OM"] - v * g["KX"]) * np.fft.fftn(p)) + V * p).ravel()
        return out if x.ndim > 1 else out.ravel()

    A = LinearOperator((N ** 3, N ** 3), matvec=matvec,
                       dtype=np.complex128)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N ** 3, k)) \
        + 1j * rng.standard_normal((N ** 3, k))
    w, u = lobpcg(A, X, largest=False, tol=1e-12, maxiter=3000)
    idx = np.argsort(w)
    return w[idx], u[:, idx].reshape(N, N, N, k)


print("\n== 三维静止解（缓存）==")
g = build(32)
d3 = np.load("_tools/_p1126_static0.npz")
psi0, V889, th0, E0 = d3["psi"], d3["V"], d3["theta"], float(d3["E0"])
print("  E0=%.6f" % E0)


def run3d(v_f, T_ad, T_flat=60.0, dt=0.01, eig_ts=()):
    n_ad = int(T_ad / dt)
    n_fl = int(T_flat / dt)
    dec = np.exp(-1j * g["OM"] * dt)
    psi = psi0.copy()
    xc = 0.0
    ts, hs = [], []
    frames = {}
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
            ts.append(t)
            hs.append(H_of(psi, Vt, g))
            for t0 in eig_ts:
                if abs(t - t0) < 0.05 and t0 not in frames:
                    E_m, phi_m = eig_hv_3d(Vt, g, v_f)
                    A = np.array([np.vdot(phi_m[:, :, :, k2], psi)
                                  for k2 in range(K_EXP)])
                    wts = np.abs(A) ** 2
                    frames[t0] = float(wts[0] / wts.sum())
    return (psi, xc, np.array(ts), np.array(hs), frames)


# ================= 冒烟 =================

print("\n== 冒烟 ==")
smoke = []
E_st_1d, phi_st_1d = eig_hv_1d(V1d, 0.0)
E_st_3d, phi_st_3d = eig_hv_3d(V889, g, 0.0)
# SV1 构造恒等性：H_v(v=0) 满足本征方程（残差）+ 跨轮谱逐位对照
res1 = np.fft.ifft((OM1) * np.fft.fft(phi_st_1d[:, 0])) + V1d * phi_st_1d[:, 0]
r1 = float(np.linalg.norm(res1 - E_st_1d[0] * phi_st_1d[:, 0])) \
    / max(float(np.linalg.norm(phi_st_1d[:, 0])), 1e-300)
res3 = np.fft.ifftn(g["OM"] * np.fft.fftn(phi_st_3d[:, :, :, 0])) \
    + V889 * phi_st_3d[:, :, :, 0]
r3 = float(np.linalg.norm(res3 - E_st_3d[0] * phi_st_3d[:, :, :, 0])) \
    / max(float(np.linalg.norm(phi_st_3d[:, :, :, 0])), 1e-300)
d2 = np.load("_tools/_p1126_static0.npz")
import json as _json
with open("_tools/p1126_results.json", encoding="utf-8") as _f:
    E_st_ref = _json.load(_f)["E_st"][0]
sv1a = abs(E_st_1d[0] - E0_1d)
sv1b = abs(E_st_3d[0] - E_st_ref)
sv1c = max(r1, r3)
smoke.append(("SV1 本征方程残差 %.1e<=1e-10" % sv1c, sv1c <= 1e-10))
smoke.append(("SV1 跨轮谱对照 一维 %.1e 三维 %.1e<=1e-10" % (sv1a, sv1b),
              sv1a <= 1e-10 and sv1b <= 1e-10))
mult_ok = bool(np.isrealobj(OM1 - 0.2 * K1)) and bool(
    np.isrealobj(g["OM"] - 0.2 * g["KX"]))
smoke.append(("H_v 动量乘子实性", mult_ok))
# 自由阱解析对照（V=0、新项非零档）：最低本征值 = min_k[Omega - v kx] 逐位
v_chk = 0.2
free1_ref = float(np.min(OM1 - v_chk * K1))
free1_num = float(eig_hv_1d(np.zeros(N1), v_chk, k=2)[0][0])
free3_ref = float(np.min(g["OM"] - v_chk * g["KX"]))
free3_num = float(eig_hv_3d(np.zeros_like(g["X"]), g, v_chk, k=2)[0][0])
df1 = abs(free1_num - free1_ref)
df3 = abs(free3_num - free3_ref)
smoke.append(("自由阱解析对照 %.1e/%.1e<=1e-9" % (df1, df3),
              df1 <= 1e-9 and df3 <= 1e-9))
# 复 Hermitian：随机复向量上 <u|Hv> 与 <Hu|v> 共轭一致
rng_h = np.random.default_rng(11)
rr_c = rng_h.standard_normal(N1) + 1j * rng_h.standard_normal(N1)
hv1 = (np.fft.ifft((OM1 - v_chk * K1) * np.fft.fft(rr_c))
       + V1d * rr_c)
herm1 = abs(np.vdot(rr_c, hv1) - np.vdot(hv1, rr_c)) \
    / float(np.vdot(rr_c, rr_c).real)
smoke.append(("复 Hermitian %.1e<=1e-12" % herm1, herm1 <= 1e-12))
orth1 = float(np.max(np.abs(phi_st_1d.conj().T @ phi_st_1d
                            - np.eye(K_EXP))))
orth3 = float(np.max(np.abs(np.einsum("xyzn,xyzm->nm", phi_st_3d.conj(),
                                      phi_st_3d) - np.eye(K_EXP))))
smoke.append(("正交性 %.1e/%.1e<=1e-8" % (orth1, orth3),
              orth1 <= 1e-8 and orth3 <= 1e-8))
b0_1 = m1d.boost_state(psi0_1d, 0.0)
dev1 = float(np.max(np.abs(b0_1 - psi0_1d)))
smoke.append(("一维 boost v=0 恒整 %.1e<=1e-12" % dev1, dev1 <= 1e-12))
for name, ok in smoke:
    print("  %s -> %s" % (name, "PASS" if ok else "FAIL"))
if not all(ok for _, ok in smoke):
    raise SystemExit("冒烟未全过，停止判据循环")

# ================= Q1：三档 H_v 谱 =================

print("\n== Q1 共动系准模谱 ==")
VS = (0.1, 0.2, 0.3)
rows = []
for v in VS:
    Ev_1, phiv_1 = eig_hv_1d(V1d, v)
    Ev_3, phiv_3 = eig_hv_3d(V889, g, v)
    rows.append(dict(v=v, Ev1=float(Ev_1[0]), Ev3=float(Ev_3[0]),
                     dEv1=float(Ev_1[1] - Ev_1[0]),
                     dEv3=float(Ev_3[1] - Ev_3[0]),
                     pavg1=float(_pavg_x(phiv_1[:, 0], K1)),
                     pavg3=float(_pavg_x3(phiv_3[:, :, :, 0], g)),
                     phiv1=phiv_1, phiv3=phiv_3))
    print("  v=%.1f  一维 E_v=%.6f <p>=%.4f  三维 E_v=%.6f <p>=%.4f"
          % (v, Ev_1[0], rows[-1]["pavg1"], Ev_3[0], rows[-1]["pavg3"]))


def lin_fit(x, y):
    A = np.vstack([np.ones(len(x)), x]).T
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ coef
    r2 = 1.0 - float(np.sum(res ** 2)) / float(
        np.sum((y - np.mean(y)) ** 2))
    return float(coef[1]), r2


v2s = [r["v"] ** 2 for r in rows]
s1, r2_1 = lin_fit(v2s, [(r["Ev1"] - E0_1d) / E0_1d for r in rows])
s3, r2_3 = lin_fit(v2s, [(r["Ev3"] - E0) / E0 for r in rows])
print("  一维 E_v 系数=%.4f (R2=%.4f)  三维=%.4f (R2=%.4f)（E0 归一）"
      % (s1, r2_1, s3, r2_3))

# ================= Q3：T_ad 外推（v=0.2） =================

print("\n== Q3 T_ad 外推（v=0.2，一维 50/150/1500；三维 150/1500）==")
E_v1_02 = rows[1]["Ev1"]
E_v3_02 = rows[1]["Ev3"]
q3_1d, drag1d = {}, {}
for T_ad in (50.0, 150.0, 1500.0):
    win0 = T_ad + 5.0
    p_end, xc_end, ts, hs = run1d(0.2, T_ad)
    msk = (ts >= win0) & (ts < win0 + 30.0)
    H_end = float(np.mean(hs[msk]))
    drift = float(hs[msk].max() - hs[msk].min())
    q3_1d[T_ad] = H_end
    drag1d[T_ad] = (p_end, xc_end)
    print("  一维 T_ad=%.0f <H>=%.6f（对 E_v 差 %+.5f，窗内漂移 %.1e）"
          % (T_ad, H_end, H_end - E_v1_02, drift))
q3_3d, drag3d = {}, {}
for T_ad in (150.0, 1500.0):
    win0 = T_ad + 5.0
    psi_end, xc_end, ts, hs, _ = run3d(0.2, T_ad)
    msk = (ts >= win0) & (ts < win0 + 30.0)
    H_end = float(np.mean(hs[msk]))
    drift = float(hs[msk].max() - hs[msk].min())
    q3_3d[T_ad] = H_end
    drag3d[T_ad] = (psi_end, xc_end)
    print("  三维 T_ad=%.0f <H>=%.6f（对 E_v 差 %+.5f，窗内漂移 %.1e）"
          % (T_ad, H_end, H_end - E_v3_02, drift))
gap1_50 = abs(q3_1d[150.0] - E_v1_02)
gap1_1500 = abs(q3_1d[1500.0] - E_v1_02)
gap3_150 = abs(q3_3d[150.0] - E_v3_02)
gap3_1500 = abs(q3_3d[1500.0] - E_v3_02)
shrink1 = 1.0 - gap1_1500 / gap1_50 if gap1_50 > 0 else 0.0
shrink3 = 1.0 - gap3_1500 / gap3_150 if gap3_150 > 0 else 0.0
print("  间隙收窄：一维 %.1f%%  三维 %.1f%%" % (shrink1 * 100, shrink3 * 100))

# ================= Q2：投影准模性 =================

print("\n== Q2 投影准模性 ==")
q2 = {}
for i, v in enumerate(VS):
    phiv_1 = rows[i]["phiv1"]
    phiv_3 = rows[i]["phiv3"]
    psi_b1 = m1d.boost_state(psi0_1d, v)
    w0_b1 = float(abs(np.vdot(phiv_1[:, 0], psi_b1)) ** 2)
    psi_b3 = boost_state3d(psi0, g, v)
    w0_b3 = float(abs(np.vdot(phiv_3[:, :, :, 0], psi_b3)) ** 2)
    Ab_st = np.array([np.vdot(phi_st_1d[:, n], psi_b1)
                      for n in range(K_EXP)])
    w0_st_1 = float((np.abs(Ab_st) ** 2)[0] / (np.abs(Ab_st) ** 2).sum())
    q2[v] = dict(w0_b1=w0_b1, w0_b3=w0_b3, w0_st_1=w0_st_1)
    print("  v=%.1f  boost 投影：一维 w0_v=%.4f（静止基 %.4f）"
          " 三维 w0_v=%.4f" % (v, w0_b1, w0_st_1, w0_b3))

print("  （拖动终态投影，复用 Q3 终态）")
for T_ad in (150.0, 1500.0):
    p_end, xc_end = drag1d[T_ad]
    phi_sh = m1d.shift_periodic(rows[1]["phiv1"][:, 0], xc_end)
    w0_t1 = float(abs(np.vdot(phi_sh, p_end)) ** 2)
    q2[("drag1d", T_ad)] = w0_t1
    print("  一维 T_ad=%.0f 终态 w0_v=%.4f" % (T_ad, w0_t1))
psi_end3, xc_end3 = drag3d[150.0]
phi_sh3 = shift_x(rows[1]["phiv3"][:, :, :, 0], xc_end3)
w0_t3 = float(abs(np.vdot(phi_sh3, psi_end3)) ** 2)
q2["drag3d_150"] = w0_t3
print("  三维 T_ad=150 终态 w0_v=%.4f" % w0_t3)

# ================= T2 顺手审计：v=0.3 帧加密 =================

print("\n== T2 审计（v=0.3，帧加密 12 点）==")
eig_ts = (125.0, 140.0, 155.0, 158.0, 161.0, 164.0, 167.0, 170.0, 173.0,
          176.0, 179.0, 182.0)
psi_e, xc_e, ts_e, hs_e, frames_e = run3d(0.3, 150.0, eig_ts=eig_ts)
w0_win = [frames_e[k] for k in sorted(frames_e) if 155.0 <= k < 185.0]
t2_range12 = float(max(w0_win) - min(w0_win))
print("  12 帧极差=%.4f（第 1126 号 6 帧读数 0.0049）" % t2_range12)

# ================= SV2 =================

print("\n== SV2 复跑三维 H_v（v=0.2）==")
Ev_re, _ = eig_hv_3d(V889, g, 0.2, seed=99)
sv2 = abs(Ev_re[0] - rows[1]["Ev3"]) / abs(rows[1]["Ev3"])
print("  复跑 E_v=%.8f（原 %.8f）相对差 %.1e" % (Ev_re[0], rows[1]["Ev3"], sv2))

# ================= 判据 =================

print("\n== 判据 ==")
sv1 = (sv1a <= 1e-10 and sv1b <= 1e-10 and sv1c <= 1e-10)
print("  SV1 构造恒等：残差 %.1e、跨轮对照 一维 %.1e 三维 %.1e -> %s"
      % (sv1c, sv1a, sv1b, "PASS" if sv1 else "FAIL"))

q1a = (r2_3 >= 0.98 and s3 < 0 and 0.2 <= abs(s3) <= 1.2)
print("  Q1a 三维：系数=%.4f R2=%.4f -> %s" % (s3, r2_3,
                                              "PASS" if q1a else "FAIL"))
q1b = (r2_1 >= 0.98 and abs(s1 + 0.5) <= 0.15)
print("  Q1b 一维：系数=%.4f R2=%.4f（色散谷 -0.5±0.15）-> %s"
      % (s1, r2_1, "PASS" if q1b else "FAIL"))

q2a = w0_t3 >= 0.5
print("  Q2a 三维终态 w0_v=%.4f（>=0.5）-> %s" % (w0_t3,
                                                 "PASS" if q2a else "FAIL"))
w0_b1_03 = q2[0.3]["w0_b1"]
q2b = w0_b1_03 > q2[0.3]["w0_st_1"]
print("  Q2b 一维判别：w0_v(0.3)=%.4f 对静止基 %.4f -> %s"
      % (w0_b1_03, q2[0.3]["w0_st_1"],
         "基不对" if q2b else "态不纯"))

# Q3 重立（首跑把 <H> 对 E_v 的差当「激发间隙」问错了对象——该差对准模态
# 是代数恒等的动量换算项 v<p_x>，见 Q5）：外推判据改用投影——存在 T_ad 档
# 使 w0_v >= 0.9 且随 T_ad 上升（趋向严格准模）。
w0_1d_150 = q2[("drag1d", 150.0)]
w0_1d_1500 = q2[("drag1d", 1500.0)]
q3_1d_pass = (w0_1d_1500 >= 0.9) and (w0_1d_1500 > w0_1d_150)
q3_3d_pass = q2["drag3d_150"] >= 0.9
q3_pass = q3_1d_pass and q3_3d_pass
q3_verdict = "趋向准模（投影判据）" if q3_pass else "未趋向准模"
print("  Q3 外推（重立）：一维投影 %.4f->%.4f 三维 %.4f（>=0.9 且上升）-> %s"
      "（%s）" % (w0_1d_150, w0_1d_1500, q2["drag3d_150"],
                 "PASS" if q3_pass else "FAIL", q3_verdict))

# Q5 动量换算恒等式：<H>_phi - E_v = v<p_x>_phi（H_v 本征态代数恒等）
# 对近纯准模拖动终态检验（一维 1500 档投影 0.998、三维 150 档 0.9996）
id1 = abs(q3_1d[1500.0] - (E_v1_02 + 0.2 * rows[1]["pavg1"]))
id3 = abs(q3_3d[150.0] - (E_v3_02 + 0.2 * rows[1]["pavg3"]))
tol5 = 0.05 * 0.2 * max(abs(rows[1]["pavg1"]), abs(rows[1]["pavg3"]))
q5 = (id1 <= tol5) and (id3 <= tol5)
print("  Q5 动量换算恒等：|<H>-(E_v+v<p>)| 一维 %.5f 三维 %.5f"
      "（<p>=%.4f/%.4f，门 %.5f）-> %s"
      % (id1, id3, rows[1]["pavg1"], rows[1]["pavg3"], tol5,
         "PASS" if q5 else "FAIL"))

q4 = abs(s1) >= 0.6 * 0.52
print("  Q4 一维缺口：|系数|=%.4f 对 0.6x0.52=%.3f -> %s"
      % (abs(s1), 0.6 * 0.52, "PASS" if q4 else "FAIL"))

sv2_pass = sv2 <= 1e-8
print("  SV2 复跑：相对差 %.1e（<=1e-8）-> %s"
      % (sv2, "PASS" if sv2_pass else "FAIL"))

keys = ("SV1", "Q1a", "Q1b", "Q2a", "Q3", "Q5", "Q4", "SV2")
passed = dict(SV1=sv1, Q1a=q1a, Q1b=q1b, Q2a=bool(q2a), Q3=bool(q3_pass),
              Q5=bool(q5), Q4=bool(q4), SV2=bool(sv2_pass))
n_pass = sum(1 for k in keys if passed[k])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if passed[k] else "FAIL"))

results = dict(
    SV1=dict(passed=bool(sv1), d1=float(sv1a), d3=float(sv1b)),
    Q1a=dict(passed=bool(q1a), s3=s3, r2=r2_3),
    Q1b=dict(passed=bool(q1b), s1=s1, r2=r2_1),
    Q2a=dict(passed=bool(q2a), w0_drag3d=w0_t3),
    Q2b=dict(verdict="基不对" if q2b else "态不纯",
             w0_b1=[q2[v]["w0_b1"] for v in VS],
             w0_b3=[q2[v]["w0_b3"] for v in VS],
             w0_st_1=[q2[v]["w0_st_1"] for v in VS],
             w0_drag1d_150=q2[("drag1d", 150.0)],
             w0_drag1d_1500=q2[("drag1d", 1500.0)]),
    Q3=dict(passed=bool(q3_pass), verdict=q3_verdict,
            w0_1d_150=w0_1d_150, w0_1d_1500=w0_1d_1500,
            w0_3d_150=q2["drag3d_150"],
            h1d=[q3_1d[t] for t in (50.0, 150.0, 1500.0)],
            h3d=[q3_3d[t] for t in (150.0, 1500.0)],
            shrink1=float(shrink1), shrink3=float(shrink3),
            Ev1_02=E_v1_02, Ev3_02=E_v3_02),
    Q5=dict(passed=bool(q5), id1=float(id1), id3=float(id3),
            pavg1=rows[1]["pavg1"], pavg3=rows[1]["pavg3"],
            tol=float(tol5)),
    Q4=dict(passed=bool(q4), ratio=abs(s1) / 0.52),
    SV2=dict(passed=bool(sv2_pass), rel=sv2),
    T2_audit=dict(range12=t2_range12, w0_win=w0_win),
    rows=[dict(v=r["v"], Ev1=r["Ev1"], Ev3=r["Ev3"], dEv1=r["dEv1"],
               dEv3=r["dEv3"], pavg1=r["pavg1"], pavg3=r["pavg3"])
          for r in rows],
    E0_1d=float(E0_1d), E0=E0)
with open("_tools/p1134_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ================= 图 =================

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
ax.plot(v2s, [(r["Ev1"] - E0_1d) / E0_1d for r in rows], "o-",
        label=r"一维 $E_v-E_0$（系数 %.3f）" % s1)
ax.plot(v2s, [(r["Ev3"] - E0) / E0 for r in rows], "s--",
        label=r"三维 $E_v-E_0$（系数 %.3f）" % s3)
ax.plot(v2s, [-0.5 * x for x in v2s], ":", color="gray",
        label=r"色散谷参考 $-v^2/2$")
ax.set_xlabel("$v^2$")
ax.set_ylabel(r"$(E_v-E_0)/E_0$")
ax.set_title("Q1 准模能量的色散谷下移")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(VS, [q2[v]["w0_b1"] for v in VS], "o-",
        label=r"一维 boost 对 $\varphi_v$")
ax.plot(VS, [q2[v]["w0_st_1"] for v in VS], "s--",
        label=r"一维 boost 对静止基（第1109号崩塌）")
ax.plot(VS, [q2[v]["w0_b3"] for v in VS], "^:",
        label=r"三维 boost 对 $\varphi_v$")
ax.set_xlabel("$v$")
ax.set_ylabel(r"$w_{0,v}$")
ax.set_title("Q2 投影准模性：态不纯还是基不对")
ax.legend(fontsize=8)

ax = axes[1, 0]
t_ads1 = (50.0, 150.0, 1500.0)
t_ads3 = (150.0, 1500.0)
ax.plot(t_ads1, [q3_1d[t] for t in t_ads1], "o-",
        label=r"一维 $\langle H\rangle$")
ax.plot(t_ads3, [q3_3d[t] for t in t_ads3], "s--",
        label=r"三维 $\langle H\rangle$")
ax.axhline(E_v1_02, color="C0", ls=":", label=r"一维 $E_v$")
ax.axhline(E_v3_02, color="C1", ls=":", label=r"三维 $E_v$")
ax.set_xscale("log")
ax.set_xlabel(r"$T_{\rm ad}$（$v=0.2$）")
ax.set_ylabel(r"$\langle H\rangle$（标准窗均值）")
ax.set_title("Q3 外推：趋向准模还是结构性代价")
ax.legend(fontsize=8)

ax = axes[1, 1]
ks = sorted(frames_e)
ax.plot(ks, [frames_e[k] for k in ks], "o-")
ax.set_xlabel("$t$")
ax.set_ylabel(r"$w_0(t)$（移动阱瞬时基）")
ax.set_title(r"T2 审计：$v=0.3$ 帧加密极差 %.4f" % t2_range12)
fig.tight_layout()
fig.savefig("images/p1134_comoving_quasimode.png", dpi=150)
print("\n图已存 images/p1134_comoving_quasimode.png")
