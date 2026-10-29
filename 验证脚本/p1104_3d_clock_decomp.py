# -*- coding: utf-8 -*-
"""三维运动钟率口径甲偏差的拆账：维度方向的确认（判据第 1104 号）。

三维推广阶段 3 第三轮。判据设计见
[[内部草稿/判据设计-三维运动钟率口径甲偏差的拆账：维度方向的确认（第1104号）]]。

  N1   一维甲比负偏差复现：三档 <1 且随 v 单调下降。
  N2   一维乙比的 v^2 标度：1-乙比 线性 R^2>=0.99、斜率 in [1.0,2.0]。
  N3   三维乙比无标度：三档 in [0.97,1.01]（1086 号数据复用）。
  N4   方向相反：v=0.2 处一维乙比与三维乙比之差 >=0.05。
  SV   一维 v=0.2 复跑甲比相对差 <=1%。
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

N, X, OM = m.N, m.X, m.OM
KAPPA = 2.0e-4


def H_of(psi, V):
    return (float(np.real(np.vdot(np.fft.fft(psi), OM * np.fft.fft(psi))) / N)
            + float(np.sum(V * np.abs(psi) ** 2)))


print("== 一维静止自生阱（889/1004 协议）==")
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
print("  E0=%.6f" % E0)


def run_1d(v, n_t=12000, dt=0.01):
    gm = m.gamma_of_v(v)
    psi_v = m.boost_state(psi0, v)
    H_b = H_of(psi_v, V889)
    p = psi_v.copy()
    dec = np.exp(-1j * OM * dt)
    ts, zs = [], []
    for n in range(1, n_t + 1):
        t = n * dt
        Vt = m.shift_periodic(V889, v * t)
        p = np.exp(-1j * Vt * dt * 0.5) * p
        p = np.fft.ifft(dec * np.fft.fft(p))
        p = np.exp(-1j * Vt * dt * 0.5) * p
        if n % 10 == 0:
            w = np.abs(p) ** 2
            cx = float(np.sum(X * w) / max(w.sum(), 1e-300))
            i = int(round(cx)) + N // 2
            i = max(1, min(N - 2, i))
            fr = cx - (i - N // 2)
            a, b, c = p[i - 1], p[i], p[i + 1]
            zs.append(a * (0.5 * fr * (fr - 1)) + b * (1 - fr * fr)
                      + c * (0.5 * fr * (fr + 1)))
            ts.append(t)
    ts = np.asarray(ts)
    zs = np.asarray(zs)
    half = len(ts) // 2
    ph = np.unwrap(np.angle(zs[half:]))
    A = np.vstack([np.ones(len(ph)), ts[half:]]).T
    rate = -float(np.linalg.lstsq(A, ph, rcond=None)[0][1])
    return dict(rate=rate, H=H_b, a=rate / (E0 / gm), b=rate / H_b)


print("\n== 一维臂 A' 三档 ==")
rows1 = []
for v in (0.1, 0.2, 0.3):
    r = run_1d(v)
    rows1.append(dict(v=v, **r))
    print("  v=%.1f <H>=%.4f rate=%.5f 甲比=%.4f 乙比=%.4f"
          % (v, r["H"], r["rate"], r["a"], r["b"]))

# N1
a_list = [r["a"] for r in rows1]
n1 = all(x < 1.0 for x in a_list) and a_list[0] > a_list[1] > a_list[2]
print("  N1 -> %s（三档 %s）" % ("PASS" if n1 else "FAIL",
                                ["%.4f" % x for x in a_list]))

# N2
v2s = np.array([r["v"] ** 2 for r in rows1])
ym = np.array([1.0 - r["b"] for r in rows1])
sl, ic = np.polyfit(v2s, ym, 1)
r2n = 1.0 - float(np.sum((ym - sl * v2s - ic) ** 2)) / float(
    np.sum((ym - ym.mean()) ** 2))
n2 = r2n >= 0.99 and 1.0 <= sl <= 2.0
print("  N2 一维乙比标度：斜率=%.4f 截距=%.2e R^2=%.5f -> %s"
      % (sl, ic, r2n, "PASS" if n2 else "FAIL"))

# N3（1086 号数据复用）
b_3d = [0.9945, 0.9969, 0.9810]
n3 = all(0.97 <= x <= 1.01 for x in b_3d)
print("  N3 三维乙比 %s（in [0.97,1.01]）-> %s"
      % (["%.4f" % x for x in b_3d], "PASS" if n3 else "FAIL"))

# N4
n4 = abs(b_3d[1] - rows1[1]["b"]) >= 0.05
print("  N4 v=0.2 乙比差：一维 %.4f 对三维 %.4f（差 %.4f >=0.05）-> %s"
      % (rows1[1]["b"], b_3d[1], abs(b_3d[1] - rows1[1]["b"]),
         "PASS" if n4 else "FAIL"))

# SV
r_sv = run_1d(0.2)
sv = abs(r_sv["a"] - rows1[1]["a"]) <= 0.01 * abs(rows1[1]["a"])
print("  SV 复跑甲比=%.6f（原 %.6f）-> %s" % (r_sv["a"], rows1[1]["a"],
                                             "PASS" if sv else "FAIL"))

results = dict(N1=dict(passed=bool(n1), rows=a_list),
               N2=dict(passed=bool(n2), slope=sl, intercept=ic, r2=r2n),
               N3=dict(passed=bool(n3), b3d=b_3d),
               N4=dict(passed=bool(n4), diff=abs(b_3d[1] - rows1[1]["b"])),
               SV=dict(passed=bool(sv)),
               rows1=[dict(v=r["v"], H=r["H"], rate=r["rate"],
                           a=r["a"], b=r["b"]) for r in rows1])
keys = ("N1", "N2", "N3", "N4", "SV")
n_pass = sum(1 for k in keys if results[k]["passed"])
print("\n== 总计：%d/%d ==" % (n_pass, len(keys)))
for k in keys:
    print("  %s: %s" % (k, "PASS" if results[k]["passed"] else "FAIL"))
with open("_tools/p1104_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1, default=float)

# ---------- 图 ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
ax = axes[0, 0]
ax.plot([r["v"] for r in rows1], a_list, "o-", label="一维甲比")
ax.plot([0.1, 0.2, 0.3], [1.0090, 1.0505, 1.1060], "s--", label="三维甲比（1086）")
ax.axhline(1.0, color="gray", ls=":")
ax.set_xlabel("$v$")
ax.set_ylabel(r"甲比 $r/(E_0/\gamma)$")
ax.set_title("N1/N4 甲比方向相反（一维负、三维正）")
ax.legend(fontsize=8)

ax = axes[0, 1]
ax.plot(v2s, ym, "o-", label="一维 $1-$乙比")
ax.plot(v2s, sl * v2s + ic, "--",
        label=r"线性 $R^2=%.5f$、斜率 $%.2f$" % (r2n, sl))
ax.plot(v2s, 1 - np.array(b_3d), "^:", label="三维 $1-$乙比")
ax.set_xlabel(r"$v^2$")
ax.set_ylabel(r"$1-r/\langle H\rangle$")
ax.set_title("N2/N3 一维有 $1.5v^2$ 扣除、三维没有")
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot([r["v"] for r in rows1], [r["H"] for r in rows1], "o-",
        label=r"一维 $\langle H\rangle_b$")
ax.plot([r["v"] for r in rows1], [E0 / m.gamma_of_v(r["v"])
                                 for r in rows1], "s--",
        label=r"$E_0/\gamma$")
ax.plot([r["v"] for r in rows1], [r["rate"] for r in rows1], "^:",
        label="rate")
ax.set_xlabel("$v$")
ax.set_ylabel("能量与钟率")
ax.set_title("一维：rate 低于两条能量参考")
ax.legend(fontsize=8)

ax = axes[1, 1]
ax.plot([r["v"] for r in rows1], [r["b"] for r in rows1], "o-",
        label="一维乙比")
ax.plot([0.1, 0.2, 0.3], b_3d, "s--", label="三维乙比（1086）")
ax.axhline(1.0, color="gray", ls=":")
ax.set_xlabel("$v$")
ax.set_ylabel(r"乙比 $r/\langle H\rangle$")
ax.set_title("维度差异：一维下降、三维持平")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("images/p1104_3d_clock_decomp.png", dpi=150)
print("\n图已存 images/p1104_3d_clock_decomp.png")
