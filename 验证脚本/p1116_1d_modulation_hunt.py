# -*- coding: utf-8 -*-
"""调制项量级缺口的追查：排除轮（判据第 1116 号）。

一维扣除机制（第 1109-1111 号线）的排除轮。判据设计见
[[内部草稿/判据设计-调制项量级缺口的追查：排除轮（第1116号）]]。

  P1   读数伪影排除：三种读法的 rate 极差 <=5e-4。
  P2   二阶微扰失效确认：|预测|/实测 >=50（近简并爆炸）。
  P3   调制项标度复现：三点对 v^2 线性 R^2>=0.98（1111 号数据复用）。
  SV   复跑 v=0.2 的 para 读法 rate 相对差 <=1%。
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


def build_static(kappa=KAPPA, w=8.0):
    src0 = np.exp(-0.5 * (X / w) ** 2) / (np.sqrt(2.0 * np.pi) * w)
    psi = np.exp(-0.5 * (X / w) ** 2).astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    V_prev = np.zeros(N)
    for _ in range(300):
        V_new = m.root_well(m.poisson_field(m.t00_density(psi, V_prev), kappa))
        psi1, _ = m.ground_state_eig(V_new)
        psi = 0.7 * psi + 0.3 * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        V_prev = V_new
        if float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2))) < 1e-9:
            break
    V889 = m.root_well(m.poisson_field(m.t00_density(psi, V_prev), kappa))
    psi0, E0 = m.ground_state_eig(V889)
    return V889, psi0, E0


def H_of(p, V):
    return (float(np.real(np.vdot(np.fft.fft(p), OM * np.fft.fft(p))) / N)
            + float(np.sum(V * np.abs(p) ** 2)))


print("== 一维静止自生阱 ==")
V889, psi0, E0 = build_static()
print("  E0=%.6f" % E0)


def run(v, read_mode="para", n_t=12000, dt=0.01):
    psi_v = m.boost_state(psi0, v)
    H_b = H_of(psi_v, V889)
    dec = np.exp(-1j * OM * dt)
    p = psi_v.copy()
    ts, zs = [], []
    for n in range(1, n_t + 1):
        t = n * dt
        xc = v * t
        Vt = m.shift_periodic(V889, xc)
        p = np.exp(-1j * Vt * dt * 0.5) * p
        p = np.fft.ifft(dec * np.fft.fft(p))
        p = np.exp(-1j * Vt * dt * 0.5) * p
        if n % 10 == 0:
            w = np.abs(p) ** 2
            cx = float(np.sum(X * w) / max(w.sum(), 1e-300))
            if read_mode == "para":
                i = int(round(cx)) + N // 2
                i = max(1, min(N - 2, i))
                fr = cx - (i - N // 2)
                a, b, c = p[i - 1], p[i], p[i + 1]
                z = a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr) \
                    + c * (0.5 * fr * (fr + 1))
            elif read_mode == "nearest":
                z = p[int(round(cx)) + N // 2]
            else:
                z = p[int(round(v * t)) + N // 2]
            zs.append(z); ts.append(t)
    ts = np.asarray(ts); zs = np.asarray(zs)
    half = len(ts) // 2
    ph = np.unwrap(np.angle(zs[half:]))
    A = np.vstack([np.ones(len(ph)), ts[half:]]).T
    rate = -float(np.linalg.lstsq(A, ph, rcond=None)[0][1])
    return rate, H_b


print("\n== P1 三种读法（v=0.2）==")
v = 0.2
gm = m.gamma_of_v(v)
rates = {}
for mode in ("para", "nearest", "fixed"):
    r, H_b = run(v, read_mode=mode)
    rates[mode] = r
    print("  %-8s rate=%.5f  甲比=%.4f" % (mode, r, r / (E0 / gm)))
spread = max(rates.values()) - min(rates.values())
p1 = spread <= 5e-4
print("  P1 读法极差=%.1e（<=5e-4）-> %s" % (spread, "PASS" if p1 else "FAIL"))

# ---------- P2 二阶微扰对照 ----------
print("\n== P2 二阶非绝热移动对照 ==")


def eig_k(V, k=24, seed=42):
    def matvec(vv):
        return np.real(np.fft.ifft(OM * np.fft.fft(vv.astype(complex))) + V * vv)
    H = LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(42).standard_normal(N)
    w, vv = eigsh(H, k=k, which="SA", tol=1e-11, maxiter=60000, v0=v0)
    idx = np.argsort(w)
    return w[idx], vv[:, idx]


E, phi = eig_k(V889, 24)
p_op = 2.0 * np.sin(2.0 * np.pi * np.fft.fftfreq(N) / 2.0)
pm0 = np.array([np.vdot(phi[:, 0], p_op * phi[:, n]) for n in range(24)])
s2 = float(np.sum(np.abs(pm0)[1:] ** 2 / (E[1:] - E[0])))
pred = -v * v * s2
mod = 0.0354  # 第 1111 号 v=0.2 的 rec-rate
ratio = abs(pred) / mod
p2 = ratio >= 50
print("  二阶预测=%.4f（v=0.2） 实测调制=%.4f  比=%.1f（>=50）-> %s"
      % (pred, mod, ratio, "PASS" if p2 else "FAIL"))
print("  （爆炸根源：偶奇近简并对 E1-E0=%.4f——微扰分母趋零）"
      % (E[1] - E[0]))

# ---------- P3 标度复现（1111 号三点复用） ----------
print("\n== P3 调制项标度复现（1111 号三点）==")
v3 = np.array([0.01, 0.04, 0.09])
mods = np.array([0.0090, 0.0354, 0.0721])
sl, ic = np.polyfit(v3, mods, 1)
r2p = 1.0 - float(np.sum((mods - sl * v3 - ic) ** 2)) / float(
    np.sum((mods - mods.mean()) ** 2))
p3 = r2p >= 0.98
print("  斜率=%.4f R^2=%.5f（>=0.98）-> %s" % (sl, r2p,
                                              "PASS" if p3 else "FAIL"))

# ---------- SV ----------
print("\n== SV 复跑 para 读法 ==")
r_sv, _ = run(v, read_mode="para")
sv = abs(r_sv - rates["para"]) <= 0.01 * abs(rates["para"])
print("  复跑 rate=%.6f（原 %.6f）-> SV %s" % (r_sv, rates["para"],
                                              "PASS" if sv else "FAIL"))

results = dict(P1=dict(passed=bool(p1), spread=spread),
               P2=dict(passed=bool(p2), pred=pred, ratio=ratio,
                       dE1=float(E[1] - E[0])),
               P3=dict(passed=bool(p3), slope=sl, r2=r2p),
               SV=dict(passed=bool(sv), rate=r_sv))
keys = ("P1", "P2", "P3", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1116_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.bar([0, 1, 2], [rates["para"], rates["nearest"], rates["fixed"]],
       width=0.5)
ax.set_ylim(0.6455, 0.6470)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["抛物线\n插值", "最近格点", "固定阱心\n格点"])
ax.set_ylabel("rate")
ax.set_title("P1 读数伪影排除（极差 %.1e）" % spread)

ax = axes[1]
ax.bar([0, 1], [abs(mod), abs(pred)], width=0.4,
       color=["tab:blue", "tab:red"])
ax.set_yscale("log")
ax.set_xticks([0, 1])
ax.set_xticklabels(["实测调制\n(1111)", "二阶微扰预测\n（近简并爆炸）"])
ax.set_ylabel(r"$|\Delta E|$（$v=0.2$）")
ax.set_title("P2 微扰框架失效（比 %.0f 倍）" % ratio)

ax = axes[2]
ax.plot(v3, mods, "o-")
sl_line = sl * v3 + ic
ax.plot(v3, sl_line, ":", label=r"线性 $R^2=%.4f$" % r2p)
ax.set_xlabel(r"$v^2$")
ax.set_ylabel(r"$|{\rm rate}_{\rm rec}-{\rm rate}|$")
ax.set_title("P3 调制项标度复现")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1116_1d_modulation_hunt.png", dpi=150)
print("\n图已存 images/p1116_1d_modulation_hunt.png")
