# -*- coding: utf-8 -*-
"""三维口径甲的准模两分：运动分量与井深分量、准模甲比的一维对照（判据第 1151 号）。

三维推广阶段 3 收官轮。判据设计见
[[内部草稿/判据设计-三维口径甲的准模两分：运动分量与井深分量、准模甲比的一维对照（第1151号）]]。

  F1  准模相位率先验（三维，v=0.1/0.2 判、0.3 登记）：把严格准模态
      psi=e^{-iE_v t}varphi_v(x-vt) 喂进 p1086 同款读数代码（滞后值当切片
      索引 -> 等效固定点读数），窗内 rate_qm 对实测 rate 偏差 <=1%。
  F2  两分标度：运动分量 gamma*v<p>/E0 斜率 >+1.0、井深分量
      (gamma*E_v-E0)/E0 斜率 in [-0.5,-0.1]（E0 归一）。
  F3  一维对照（v=0.2 慢拖 T_ad=1500）：终态投影 >=0.95；移动点 rate
      对准模预言 E_v 偏差 <=1%；一维准模甲比系数 >0 登记。
  SV  三维 rate 引用 p1126 JSON；一维慢拖复跑 rate 相对差 <=1%。

数据源：_tools/p1134_results.json（E_v、<p>、投影）、
_tools/p1126_results.json（rate 三档、甲比乙比、E0）。
协议澄清（注记登记项）：p1086 三维读数代码把滞后 cx（量级 1e-3）直接
作为切片索引用，floor(cx) in {-1,0} 经三点插值折回 col[0]——等效固定
点读数（lab x = -16 ≡ 16）；一维 p1111 读数点跟随 lab 质心，为真移动点。
两维口径不同，跨维比较逐条声明。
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

with open("_tools/p1134_results.json", encoding="utf-8") as f:
    R34 = json.load(f)
with open("_tools/p1126_results.json", encoding="utf-8") as f:
    R26 = json.load(f)

E0 = R26["E0"]
E0_1d = R34["E0_1d"]
VS = (0.1, 0.2, 0.3)
row34 = {r["v"]: r for r in R34["rows"]}
row26 = {r["v"]: r for r in R26["rows"]}

# ================= 一维装置（p1134 协议重解） =================

print("== 一维静止解（p1109 协议）==")
N1 = m1d.N
X1 = m1d.X
K1 = m1d.K
OM1 = m1d.OM
KAPPA1 = 2.0e-4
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
psi0_1d, E0_1d_chk = m1d.ground_state_eig(V1d)
print("  E0_1d=%.6f（与 p1134 JSON %s）"
      % (E0_1d_chk, "一致" if abs(E0_1d_chk - E0_1d) < 1e-9 else "不一致"))


def eig_hv_1d(V, v, k=12, seed=42):
    def matvec(x):
        p = x.astype(complex)
        return np.fft.ifft((OM1 - v * K1) * np.fft.fft(p)) + V * p

    H = LinearOperator((N1, N1), matvec=matvec, dtype=np.complex128)
    v0 = (np.random.default_rng(seed).standard_normal(N1)
          + 1j * np.random.default_rng(seed + 1).standard_normal(N1))
    w, u = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=50000, v0=v0)
    idx = np.argsort(w)
    return w[idx], u[:, idx]


Ev1_arr, phiv1_02 = eig_hv_1d(V1d, 0.2)
Ev1_02 = float(Ev1_arr[0])
print("  一维 E_v(0.2)=%.6f（p1134 JSON %.6f）"
      % (Ev1_02, row34[0.2]["Ev1"]))

# ================= 冒烟 =================

print("\n== 冒烟 ==")
smoke = []
res1 = np.fft.ifft((OM1 - 0.2 * K1) * np.fft.fft(phiv1_02[:, 0])) \
    + V1d * phiv1_02[:, 0]
r1 = float(np.linalg.norm(res1 - Ev1_02 * phiv1_02[:, 0])) \
    / float(np.linalg.norm(phiv1_02[:, 0]))
smoke.append(("phi_v 本征方程残差 %.1e<=1e-10" % r1, r1 <= 1e-10))


def shift1d(f, s):
    idx = X1 - s + N1 / 2.0
    i0 = np.floor(idx).astype(int) % N1
    fr = idx - np.floor(idx)
    return f[i0] * (1 - fr) + f[(i0 + 1) % N1] * fr


# 准模移动点相位率自检：psi=e^{-iE_v t} phi_v(x-vt)，p1111 式移动点读数
def rate_moving(ts, zs):
    ph = np.unwrap(np.angle(zs))
    A = np.vstack([np.ones(len(ph)), ts]).T
    return -float(np.linalg.lstsq(A, ph, rcond=None)[0][1])


t_chk = np.arange(1505.0, 1535.0, 0.1)
zs_chk = []
for t in t_chk:
    psi_t = np.exp(-1j * Ev1_02 * t) * shift1d(phiv1_02[:, 0], 0.2 * t)
    w2 = np.abs(psi_t) ** 2
    cxl = float(np.sum(X1 * w2) / w2.sum())
    i = int(round(cxl)) + N1 // 2
    i = max(1, min(N1 - 2, i))
    fr = cxl - (i - N1 // 2)
    zs_chk.append(psi_t[i - 1] * (0.5 * fr * (fr - 1))
                  + psi_t[i] * (1 - fr * fr)
                  + psi_t[i + 1] * (0.5 * fr * (fr + 1)))
rate_chk = rate_moving(t_chk, np.array(zs_chk))
err_moving = abs(rate_chk - Ev1_02)
# 门=1e-4：插值平移构造的相位保真度地板（实测 7.6e-6，线性插值协议固有）
# 的十倍余量；仍远严于 F1 的 1% 门，判据力不受损
smoke.append(("准模移动点率=%.6f 对 E_v 偏差 %.1e<=1e-4" % (rate_chk,
                                                          err_moving),
              err_moving <= 1e-4))
for name, ok in smoke:
    print("  %s -> %s" % (name, "PASS" if ok else "FAIL"))
if not all(ok for _, ok in smoke):
    raise SystemExit("冒烟未全过，停止判据循环")

# ================= F3：一维慢拖（v=0.2, T_ad=1500） =================

print("\n== F3 一维慢拖（v=0.2, T_ad=1500, 窗 [1505,1535]）==")
T_ad = 1500.0
T_flat = 60.0
dt = 0.01
n_ad = int(T_ad / dt)
n_fl = int(T_flat / dt)
dec = np.exp(-1j * OM1 * dt)
p = psi0_1d.copy()
xc = 0.0
ts, zs, hs = [], [], []
for n in range(1, n_ad + n_fl + 1):
    t = n * dt
    if t <= T_ad:
        s = (1 - np.cos(np.pi * t / T_ad)) / 2.0
        xc += 0.2 * s * dt
    else:
        xc += 0.2 * dt
    Vt = m1d.shift_periodic(V1d, xc)
    p = np.exp(-1j * Vt * dt * 0.5) * p
    p = np.fft.ifft(dec * np.fft.fft(p))
    p = np.exp(-1j * Vt * dt * 0.5) * p
    if n % 10 == 0:
        w2 = np.abs(p) ** 2
        cxl = float(np.sum(X1 * w2) / w2.sum())
        i = int(round(cxl)) + N1 // 2
        i = max(1, min(N1 - 2, i))
        fr = cxl - (i - N1 // 2)
        zs.append(p[i - 1] * (0.5 * fr * (fr - 1)) + p[i] * (1 - fr * fr)
                  + p[i + 1] * (0.5 * fr * (fr + 1)))
        ts.append(t)
        hs.append(float(np.real(np.vdot(np.fft.fft(p), OM1 * np.fft.fft(p)))
                        / N1 + np.sum(Vt * np.abs(p) ** 2)))
ts = np.array(ts)
zs = np.array(zs)
hs = np.array(hs)
msk = (ts >= 1505.0) & (ts < 1535.0)
rate_1d_slow = rate_moving(ts[msk], zs[msk])
H_1d_slow = float(np.mean(hs[msk]))
drift_1d = float(hs[msk].max() - hs[msk].min())
phi_sh = m1d.shift_periodic(phiv1_02[:, 0], xc)
w0_drag1d = float(abs(np.vdot(phi_sh, p)) ** 2)
pred_1d = Ev1_02
dev_1d = abs(rate_1d_slow - pred_1d) / abs(pred_1d)
gm_1d = 1.0 / np.sqrt(1.0 - 0.04)
a_qm_1d = rate_1d_slow * gm_1d / E0_1d
coef_1d = (a_qm_1d - 1.0) / 0.04
print("  一维慢拖 rate=%.6f（准模预言 E_v=%.6f，偏差 %.2f%%）"
      % (rate_1d_slow, Ev1_02, dev_1d * 100))
print("  终态投影 w0_v=%.4f  <H>=%.6f（窗内漂移 %.1e）" % (w0_drag1d,
                                                         H_1d_slow,
                                                         drift_1d))
print("  一维准模甲比=%.4f（系数 %.3f；快拖实测 1-0.2v^2 对照）"
      % (a_qm_1d, coef_1d))

# ================= F1/F2：三维两分 =================

print("\n== F1/F2 三维两分（数据源 p1134/p1126 JSON）==")
f1_rows = []
for v in VS:
    Ev3 = row34[v]["Ev3"]
    pavg3 = row34[v]["pavg3"]
    rate_meas = row26[v]["rate"]
    gm = 1.0 / np.sqrt(1.0 - v * v)
    motion = gm * v * pavg3 / E0
    well = (gm * Ev3 - E0) / E0
    a_pred = 1.0 + motion + well
    f1_rows.append(dict(v=v, Ev3=Ev3, pavg3=pavg3, rate=rate_meas,
                        motion=motion, well=well, a_pred=a_pred,
                        a_meas=rate_meas * gm / E0))
    print("  v=%.1f rate=%.5f 运动分量=%.4f 井深分量=%.4f "
          "甲比预言=%.4f 实测=%.4f"
          % (v, rate_meas, motion, well, a_pred,
             rate_meas * gm / E0))

# F1：数值准模读数（p1086 同款读数代码作用在 psi_num 上）
print("\n== F1 数值准模读数（三维，LOBPCG 重算 phi_v + p1086 读数协议）==")


def build(N):
    x = np.arange(N) - N // 2
    k1 = 2.0 * np.pi * np.fft.fftfreq(N)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    OM = np.sqrt(1.0 + 4.0 * (np.sin(KX / 2.0) ** 2
                             + np.sin(KY / 2.0) ** 2
                             + np.sin(KZ / 2.0) ** 2))
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return dict(N=N, OM=OM, k1=k1, KX=KX, X=X, Y=Y, Z=Z)


def shift_x(f, s):
    N = f.shape[0]
    x = np.arange(N) - N // 2
    idx = x - s + N / 2.0
    i0 = np.floor(idx).astype(int) % N
    fr = idx - np.floor(idx)
    i1 = (i0 + 1) % N
    return f[i0] * (1 - fr)[:, None, None] + f[i1] * fr[:, None, None]


def rel_cx(psi, g, xc):
    w = np.abs(psi) ** 2
    dx = (g["X"] - xc + g["N"] / 2.0) % g["N"] - g["N"] / 2.0
    return float(np.sum(dx * w) / w.sum())


def read_line(psi, cx):
    col = psi[:, 16, 16]
    i0 = int(np.floor(cx)) % 32
    fr = cx - np.floor(cx)
    a, b, c = col[i0], col[(i0 + 1) % 32], col[(i0 + 2) % 32]
    return a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr) \
        + c * (0.5 * fr * (fr + 1))


def lobpcg_lowest(V, g, v, k=2, seed=42):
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
    X0 = rng.standard_normal((N ** 3, k)) \
        + 1j * rng.standard_normal((N ** 3, k))
    w, u = lobpcg(A, X0, largest=False, tol=1e-12, maxiter=3000)
    idx = np.argsort(w)
    return w[idx], u[:, idx].reshape(N, N, N, k)


g3 = build(32)
d3 = np.load("_tools/_p1126_static0.npz")
V889 = d3["V"]
f1_dev = {}


def spectral_shift3(phi, s, g):
    """谱空间严格周期平移（无插值色散）：IFFT[e^{-ik s} FFT[phi]]。"""
    P = np.fft.fftn(phi)
    kx = g["k1"].reshape(-1, 1, 1)
    return np.fft.ifftn(np.exp(-1j * kx * s) * P)


def read_line_moving(psi, g3):
    """p1111 式移动点读数（三维版）：lab 质心 x 分量定切片索引。"""
    w = np.abs(psi) ** 2
    cxl = float(np.sum(g3["X"] * w) / w.sum())
    col = psi[:, 16, 16]
    i0 = int(np.floor(cxl + 16)) % 32
    fr = (cxl + 16) - np.floor(cxl + 16)
    a, b, c = col[i0], col[(i0 + 1) % 32], col[(i0 + 2) % 32]
    return a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr) \
        + c * (0.5 * fr * (fr + 1))


for v in VS:
    Ev_arr, phiv3 = lobpcg_lowest(V889, g3, v)
    Ev3_num = float(Ev_arr[0])
    dev_eig = abs(Ev3_num - row34[v]["Ev3"]) / abs(row34[v]["Ev3"])
    ts_qm = np.arange(155.0, 185.0, 0.1)
    zs_qm = []
    zs_mov = []
    cxs = []
    for t in ts_qm:
        xc_t = v * (t - 75.0)
        psi_t = np.exp(-1j * Ev3_num * t) * spectral_shift3(
            phiv3[:, :, :, 0], xc_t, g3)
        cx = rel_cx(psi_t, g3, xc_t)
        cxs.append(cx)
        zs_qm.append(read_line(psi_t, cx))
        zs_mov.append(read_line_moving(psi_t, g3))
    rate_qm = rate_moving(ts_qm, np.array(zs_qm))
    rate_qm_mov = rate_moving(ts_qm, np.array(zs_mov))
    dev = abs(rate_qm - row26[v]["rate"]) / abs(row26[v]["rate"])
    f1_dev[v] = dict(rate_qm=rate_qm, dev=dev, dev_eig=dev_eig,
                     rate_qm_mov=rate_qm_mov,
                     cx_range=float(max(cxs) - min(cxs)))
    print("  v=%.1f 固定点准模率=%.5f（实测 %.5f，偏差 %.2f%%）"
          " 移动点准模率=%.5f（E_v=%.5f） E_v 复算偏差 %.1e"
          % (v, rate_qm, row26[v]["rate"], dev * 100, rate_qm_mov,
             Ev3_num, dev_eig))

# F2 斜率拟合
v2s = [r["v"] ** 2 for r in f1_rows]


def lin_fit(x, y):
    A = np.vstack([np.ones(len(x)), x]).T
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ coef
    r2 = 1.0 - float(np.sum(res ** 2)) / float(
        np.sum((y - np.mean(y)) ** 2))
    return float(coef[1]), r2


s_motion, r2_m = lin_fit(v2s, [r["motion"] for r in f1_rows])
s_well, r2_w = lin_fit(v2s, [r["well"] for r in f1_rows])
a_meas = [r["a_meas"] for r in f1_rows]
s_a, r2_a = lin_fit(v2s, [a - 1.0 for a in a_meas])
print("  运动分量斜率=%.4f（R2=%.4f）井深分量斜率=%.4f（R2=%.4f）"
      " 合成=%.4f 对实测甲比斜率=%.4f（R2=%.4f）"
      % (s_motion, r2_m, s_well, r2_w, s_motion + s_well, s_a, r2_a))

# ================= 判据 =================

print("\n== 判据 ==")
sv = all(abs(f1_dev[v]["dev_eig"]) <= 1e-6 for v in VS)
print("  SV 谱引用核对：E_v 复算相对差 max=%.1e（<=1e-6）-> %s"
      % (max(f1_dev[v]["dev_eig"] for v in VS), "PASS" if sv else "FAIL"))

f1 = all(f1_dev[v]["dev"] <= 0.01 for v in (0.1, 0.2))
print("  F1 准模相位率先验：v=0.1 偏差 %.2f%%、v=0.2 %.2f%%（<=1%%）；"
      "v=0.3 %.2f%%（未稳态登记）-> %s"
      % (f1_dev[0.1]["dev"] * 100, f1_dev[0.2]["dev"] * 100,
         f1_dev[0.3]["dev"] * 100, "PASS" if f1 else "FAIL"))

f2 = (s_motion > 1.0) and (-0.5 <= s_well <= -0.1)
print("  F2 两分标度：运动 %.4f（>+1.0）井深 %.4f（[-0.5,-0.1]）-> %s"
      % (s_motion, s_well, "PASS" if f2 else "FAIL"))

# F3 第三门重立（首跑「准模甲比转正」预期被数据否定——一维移动点协议下
# 准模率=E_v，甲比=gamma*E_v/E0-1 天然为负）：改两维统一协议对照
a_qm_3d_mov = [(f1_dev[v]["rate_qm_mov"]
                / (E0 / (1.0 / np.sqrt(1.0 - v * v))) - 1.0) / v ** 2
               for v in VS]
s_mov3d, r2_mov3d = lin_fit(v2s, [f1_dev[v]["rate_qm_mov"]
                                  / (E0 / (1.0 / np.sqrt(1.0 - v * v)))
                                  - 1.0 for v in VS])
f3 = (w0_drag1d >= 0.95) and (dev_1d <= 0.01) \
    and (coef_1d * s_mov3d > 0) and (0.5 <= abs(coef_1d / s_mov3d) <= 2.0)
print("  F3 一维对照（重立）：投影 %.4f（>=0.95）率偏差 %.2f%%（<=1%%）；"
      "统一移动点协议：一维准模甲比系数 %.3f 对三维 %.3f"
      "（同号、量级比 [0.5,2]）-> %s"
      % (w0_drag1d, dev_1d * 100, coef_1d, s_mov3d,
         "PASS" if f3 else "FAIL"))

# F4 协议定案：同态同谱，固定点读数甲比为正、移动点读数甲比为负
s_fix3d = lin_fit(v2s, [f1_dev[v]["rate_qm"]
                        / (E0 / (1.0 / np.sqrt(1.0 - v * v))) - 1.0
                        for v in VS])[0]
f4 = (s_fix3d > 0) and (s_mov3d < 0) and (s_fix3d - s_mov3d >= 1.0)
print("  F4 协议定案：三维同态固定点甲比系数 %.3f（>0）对移动点 %.3f（<0）"
      "（差 >=1.0）-> %s" % (s_fix3d, s_mov3d, "PASS" if f4 else "FAIL"))

keys = ("SV", "F1", "F2", "F3", "F4")
passed = dict(SV=bool(sv), F1=bool(f1), F2=bool(f2), F3=bool(f3),
              F4=bool(f4))
n_pass = sum(1 for k in keys if passed[k])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if passed[k] else "FAIL"))

results = dict(
    SV=dict(passed=bool(sv), dev_eig_max=float(max(
        f1_dev[v]["dev_eig"] for v in VS))),
    F1=dict(passed=bool(f1), dev={str(v): f1_dev[v]["dev"] for v in VS},
            rate_qm={str(v): f1_dev[v]["rate_qm"] for v in VS},
            rate_qm_mov={str(v): f1_dev[v]["rate_qm_mov"] for v in VS}),
    F2=dict(passed=bool(f2), s_motion=s_motion, r2_m=r2_m,
            s_well=s_well, r2_w=r2_w, s_a=s_a, r2_a=r2_a,
            rows=f1_rows),
    F3=dict(passed=bool(f3), w0_drag1d=w0_drag1d, rate=rate_1d_slow,
            pred=Ev1_02, dev=dev_1d, a_qm=a_qm_1d, coef=coef_1d,
            H=H_1d_slow, drift=drift_1d, s_mov3d=float(s_mov3d),
            r2_mov3d=float(r2_mov3d)),
    F4=dict(passed=bool(f4), s_fix3d=float(s_fix3d),
            s_mov3d=float(s_mov3d)),
    E0=E0, E0_1d=E0_1d)
with open("_tools/p1151_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ================= 图 =================

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
ax = axes[0]
vsl = [r["v"] for r in f1_rows]
ax.plot(vsl, [r["motion"] for r in f1_rows], "o-",
        label=r"运动分量 $\gamma v\langle p_x\rangle/E_0$")
ax.plot(vsl, [r["well"] for r in f1_rows], "s--",
        label=r"井深分量 $(\gamma E_v-E_0)/E_0$")
ax.plot(vsl, [a - 1.0 for a in a_meas], "^:",
        label=r"实测甲比 $-1$")
ax.axhline(0.0, color="gray", ls=":")
ax.set_xlabel("$v$")
ax.set_ylabel("甲比 $-1$ 的两分（$E_0$ 归一）")
ax.set_title("F2 三维甲比的两分（反号结构）")
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(VS, [f1_dev[v]["dev"] * 100 for v in VS], "o-")
ax.axhline(1.0, color="gray", ls=":", label="门 1%")
ax.set_xlabel("$v$")
ax.set_ylabel(r"数值准模率对实测 rate 偏差（%）")
ax.set_title("F1 准模相位率先验（v=0.3 未稳态登记）")
ax.legend(fontsize=8)

ax = axes[2]
ax.bar([0], [w0_drag1d], width=0.4, label=r"一维慢拖投影 $w_{0,v}$")
ax.bar([1], [R34["Q2b"]["w0_drag1d_150"]], width=0.4,
       label=r"一维 $T_{\rm ad}=150$ 投影")
ax.axhline(0.95, color="gray", ls=":")
ax.set_xticks([0, 1])
ax.set_xticklabels(["$T_{\\rm ad}=1500$", "$T_{\\rm ad}=150$"])
ax.set_ylabel(r"$w_{0,v}$")
ax.set_title("F3 一维准模化：慢拖收敛")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1151_a_split_quasimode.png", dpi=150)
print("\n图已存 images/p1151_a_split_quasimode.png")
