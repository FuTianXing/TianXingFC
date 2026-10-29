# -*- coding: utf-8 -*-
"""一维扣除的时序观测：权重恒定与调制项标度（判据第 1111 号）。

三维推广阶段 3 第五轮（一维侧机制归因）。判据设计见
[[内部草稿/判据设计-一维扣除的时序观测：权重恒定与调制项标度（第1111号）]]。

  M1   权重恒定：w0(t) 极差 <=0.005、线性迁移 <=0.005（v=0.2/0.3）。
  M2   调制项标度：rate_rec-rate 对 v^2 线性 R^2>=0.98、斜率 in [0.5,1.2]。
  M3   激发能标度：<H>-E0 对 v^2 线性 R^2>=0.98。
  M4   分解闭合：激发能份额 + 净钟慢份额 = 1-乙比（浮点级）。
  SV   复跑 v=0.2 的 w0(t) 中位值相对差 <=1%。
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

import sys
sys.path.insert(0, "验证脚本")
import p1004_budget_split as m
from scipy.sparse.linalg import eigsh, LinearOperator

N, X, OM = m.N, m.X, m.OM
KAPPA = 2.0e-4
K_EXP = 16


def eig_k(V, k=K_EXP, seed=42):
    def matvec(v):
        return np.real(np.fft.ifft(OM * np.fft.fft(v.astype(complex))) + V * v)
    H = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(N)
    w, v = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=60000, v0=v0)
    idx = np.argsort(w)
    return w[idx], v[:, idx]


print("== 一维静止自生阱 ==")
src0 = np.exp(-0.5 * (X / 8.0) ** 2) / (np.sqrt(2.0 * np.pi) * 8.0)
psi = np.exp(-0.5 * (X / 8.0) ** 2).astype(complex)
psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
V_prev = np.zeros(N)
for _ in range(300):
    V_new = m.root_well(m.poisson_field(m.t00_density(psi, V_prev), KAPPA))
    psi1, _ = m.ground_state_eig(V_new)
    psi = 0.7 * psi + 0.3 * psi1
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = V_new
    if float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2))) < 1e-9:
        break
V889 = m.root_well(m.poisson_field(m.t00_density(psi, V_prev), KAPPA))
psi0, E0 = m.ground_state_eig(V889)
E_st, phi_st = eig_k(V889, K_EXP)
print("  E0=%.6f  静止基 K=%d 就绪" % (E0, K_EXP))


def H_of(p, V):
    return (float(np.real(np.vdot(np.fft.fft(p), OM * np.fft.fft(p))) / N)
            + float(np.sum(V * np.abs(p) ** 2)))


def run(v, n_t=12000, dt=0.01, n_frame=24):
    psi_v = m.boost_state(psi0, v)
    H_b = H_of(psi_v, V889)
    A0 = np.array([np.vdot(phi_st[:, n], psi_v) for n in range(K_EXP)])
    w_init = np.abs(A0) ** 2
    w_init = w_init / w_init.sum()
    dec = np.exp(-1j * OM * dt)
    frame_every = n_t // n_frame
    ts_f, w0t, dxm = [], [], []
    p = psi_v.copy()
    ic = None
    for n in range(1, n_t + 1):
        t = n * dt
        xc = v * t
        Vt = m.shift_periodic(V889, xc)
        p = np.exp(-1j * Vt * dt * 0.5) * p
        p = np.fft.ifft(dec * np.fft.fft(p))
        p = np.exp(-1j * Vt * dt * 0.5) * p
        if n % frame_every == 0 or n == 1:
            E, phi = eig_k(Vt, K_EXP)
            E_ref = E
            A = np.array([np.vdot(phi[:, k], p) for k in range(K_EXP)])
            wts = np.abs(A) ** 2
            wts = wts / wts.sum()
            ts_f.append(t)
            w0t.append(float(wts[0]))
        if n % 10 == 0:
            w = np.abs(p) ** 2
            cx = float(np.sum(X * w) / max(w.sum(), 1e-300))
            dx = (cx - xc + N / 2.0) % N - N / 2.0
            dxm.append(dx)
            ic = int(round(cx)) + N // 2
            ic = max(1, min(N - 2, ic))
    ts_f = np.array(ts_f)
    w0t = np.array(w0t)
    dxm = np.array(dxm)
    half = len(dxm) // 2
    delta = float(np.mean(dxm[half:]))
    # 固定点谱重构：A_n * phi_n(delta)（匀速段本征值 E_ref 恒定）
    _, phi_d = eig_k(m.shift_periodic(V889, v * (n_t * dt)), K_EXP)
    idx_d = int(round(delta + 16)) % N
    An = np.array([A0[n] * phi_d[idx_d, n] for n in range(K_EXP)])
    t_ref = n_t * dt * 0.5
    z_rec = sum(An[n] * np.exp(-1j * E_ref[n] * (ts_f - t_ref))
                for n in range(K_EXP))
    msk = (ts_f >= t_ref)
    ph_r = np.unwrap(np.angle(z_rec[msk]))
    tt = ts_f[msk]
    A2 = np.vstack([np.ones(len(ph_r)), tt]).T
    rate_rec = -float(np.linalg.lstsq(A2, ph_r, rcond=None)[0][1])
    # 移动点实测 rate（同窗）
    ts2, zs2 = [], []
    p = psi_v.copy()
    for n in range(1, n_t + 1):
        t = n * dt
        xc = v * t
        Vt = m.shift_periodic(V889, xc)
        p = np.exp(-1j * Vt * dt * 0.5) * p
        p = np.fft.ifft(dec * np.fft.fft(p))
        p = np.exp(-1j * Vt * dt * 0.5) * p
        if n % 10 == 0 and t >= t_ref:
            w = np.abs(p) ** 2
            cx = float(np.sum(X * w) / max(w.sum(), 1e-300))
            i = int(round(cx)) + N // 2
            i = max(1, min(N - 2, i))
            fr = cx - (i - N // 2)
            a, b, c = p[i - 1], p[i], p[i + 1]
            zs2.append(a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr)
                       + c * (0.5 * fr * (fr + 1)))
            ts2.append(t)
    zs2 = np.asarray(zs2)
    ts2 = np.asarray(ts2)
    ph2 = np.unwrap(np.angle(zs2))
    A2b = np.vstack([np.ones(len(ph2)), ts2]).T
    rate = -float(np.linalg.lstsq(A2b, ph2, rcond=None)[0][1])
    return dict(H=H_b, w0_init=float(w_init[0]), ts=ts_f, w0t=w0t,
                delta=delta, rate_rec=rate_rec, rate=rate)


E_ref = None
print("== 静止谱缓存 ==")
_ = None

print("\n== 三档 ==")
rows = []
for v in (0.1, 0.2, 0.3):
    r = run(v)
    gm = m.gamma_of_v(v)
    exc = r["H"] - E0
    slow = E0 - r["rate"]
    r["exc"] = exc
    r["slow"] = slow
    r["b"] = r["rate"] / r["H"]
    r["a"] = r["rate"] / (E0 / gm)
    rows.append(dict(v=v, **r))
    print("  v=%.1f w0极差=%.4f 迁移=%.4f | <H>=%.4f rate=%.5f | "
          "调制(rec-rate)=%+.5f 激发能=%.5f 净钟慢=%+.5f | "
          "甲比=%.4f 乙比=%.4f"
          % (v, r["w0t"].max() - r["w0t"].min(),
             abs(float(np.polyfit(r["ts"], r["w0t"], 1)[0])) * (r["ts"][-1] - r["ts"][0]),
             r["H"], r["rate"], r["rate_rec"] - r["rate"], exc, slow,
             r["a"], r["b"]))

# ---------- 判据 ----------
print("\n== 判据 ==")
ranges = [r["w0t"].max() - r["w0t"].min() for r in rows]
migs = [abs(float(np.polyfit(r["ts"], r["w0t"], 1)[0])) * (r["ts"][-1] - r["ts"][0])
        for r in rows]
m1 = all(x <= 0.005 for x in ranges) and all(x <= 0.005 for x in migs)
print("  M1 权重恒定：极差 %s 迁移 %s（<=0.005）-> %s"
      % (["%.4f" % x for x in ranges], ["%.4f" % x for x in migs],
         "PASS" if m1 else "FAIL"))

v2s = np.array([r["v"] ** 2 for r in rows])
mods = np.array([r["rate_rec"] - r["rate"] for r in rows])
sl_m, ic_m = np.polyfit(v2s, mods, 1)
r2m = 1.0 - float(np.sum((mods - sl_m * v2s - ic_m) ** 2)) / float(
    np.sum((mods - mods.mean()) ** 2))
m2 = r2m >= 0.98 and 0.5 <= sl_m <= 1.2
print("  M2 调制项标度：斜率=%.4f R^2=%.5f -> %s"
      % (sl_m, r2m, "PASS" if m2 else "FAIL"))

excs = np.array([r["exc"] for r in rows])
sl_e, ic_e = np.polyfit(v2s, excs, 1)
r2e = 1.0 - float(np.sum((excs - sl_e * v2s - ic_e) ** 2)) / float(
    np.sum((excs - excs.mean()) ** 2))
m3 = r2e >= 0.98
print("  M3 激发能标度：斜率=%.4f R^2=%.5f -> %s" % (sl_e, r2e,
                                                    "PASS" if m3 else "FAIL"))

shares = [(r["exc"] / r["H"], r["slow"] / r["H"], 1 - r["b"]) for r in rows]
m4 = all(abs(s[0] + s[1] - s[2]) <= 1e-10 for s in shares)
print("  M4 分解闭合：激发份额+净钟慢份额-乙比扣除 max|差|=%.1e -> %s"
      % (max(abs(s[0] + s[1] - s[2]) for s in shares),
         "PASS" if m4 else "FAIL"))

# ---------- SV ----------
r_sv = run(0.2)
med_sv = float(np.median(r_sv["w0t"]))
med_0 = float(np.median(rows[1]["w0t"]))
sv = abs(med_sv - med_0) <= 0.01 * med_0
print("  SV 复跑 w0 中位=%.4f（原 %.4f）-> %s" % (med_sv, med_0,
                                                "PASS" if sv else "FAIL"))

results = dict(M1=dict(passed=bool(m1), ranges=ranges, migs=migs),
               M2=dict(passed=bool(m2), slope=sl_m, r2=r2m),
               M3=dict(passed=bool(m3), slope=sl_e, r2=r2e),
               M4=dict(passed=bool(m4)),
               SV=dict(passed=bool(sv)),
               rows=[dict(v=r["v"], H=r["H"], rate=r["rate"],
                          rate_rec=r["rate_rec"], exc=r["exc"],
                          slow=r["slow"], a=r["a"], b=r["b"],
                          delta=r["delta"]) for r in rows],
               E0=E0)
keys = ("M1", "M2", "M3", "M4", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1111_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
r02 = rows[1]
ax.plot(r02["ts"], r02["w0t"], "o-", ms=3, label=r"$w_0(t)$（v=0.2）")
ax.set_ylim(0.11, 0.15)
ax.set_xlabel("$t$")
ax.set_ylabel(r"$w_0(t)$")
ax.set_title("M1 权重恒定（极差 %.4f）" % ranges[1])
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(v2s, mods, "o-", label="调制项 rec−rate")
ax.plot(v2s, excs, "s--", label="激发能 <H>−E0")
ax.plot(v2s, sl_m * v2s + ic_m, ":", label=r"线性 $R^2=%.4f$" % r2m)
ax.set_xlabel(r"$v^2$")
ax.set_ylabel("各分量")
ax.set_title("M2/M3 两分量的 $v^2$ 标度")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot([r["v"] for r in rows],
        [r["slow"] for r in rows], "o-", label=r"净钟慢 $E_0-r$")
ax.plot([r["v"] for r in rows], [r["exc"] for r in rows], "s--",
        label=r"激发能 $\langle H\rangle-E_0$")
ax.set_xlabel("$v$")
ax.set_ylabel(r"$\langle H\rangle-r$ 的分解")
ax.set_title("M4 两项各半")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot([r["v"] for r in rows], [r["b"] for r in rows], "o-",
        label="一维乙比")
ax.plot([0.1, 0.2, 0.3], [0.9945, 0.9969, 0.9810], "s--",
        label="三维乙比（1086）")
ax.axhline(1.0, color="gray", ls=":")
ax.set_xlabel("$v$")
ax.set_ylabel(r"乙比 $r/\langle H\rangle$")
ax.set_title("维度差异（1104 号确认的复盘）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1111_1d_weight_series.png", dpi=150)
print("\n图已存 images/p1111_1d_weight_series.png")
