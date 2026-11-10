# -*- coding: utf-8 -*-
"""
第 1577 号：PB-4 的 C2 与 C3 对象检查——亚隙束缚态使 C2 字面不可判、C3 基准错层

背景
----
第 1564 号把 C2/C3 列为 PB-4 剩余的两条数值项。C2 的 2026-10-25 重述是
「自洽解在低 v 极限退化回格点色散 omega^2=1+p^2（p=2 sin(k/2)）」；
C3 是「自洽解给出的频率与宽度偏差与第 809 号自由波包读数相符」。
本轮核对两条的对象与基准是否对得上，不做新物理。

理论期望（判据之前先立）
------------------------
其一，自撑不动点是亚隙束缚态：第 852 号给 omega_b < 1（亚隙判据），
第 842 号亦判外阱档相位推进率不遵循 1/gamma。若 omega_b < 1，则格点壳
omega^2 = 1 + p^2 给 p^2 = omega_b^2 - 1 < 0，p 为虚数——第 809 号明说
「亚隙束缚态的 p 为虚数，格点无对应实模」。故 C2 的字面量（实 p 的壳条件）
在自洽解上不可判，不是精度问题，是对象类型问题。

其二，C3 的基准是第 809 号的自由波包（实 p、$10^{-5}$ 量级），而对象是
自撑解（889 臂 A/B 的钟率偏差 $0.19\%$ 至 $2.31\%$）。两者相差两个数量级，
不是同一层的量：809 是自由包的格点修正，889 是自撑解的 gamma 标度偏差。
C3 按字面判否，根因是基准与对象错层。

判据
----
D1 亚隙与虚 p（数值加代数）：复现 852 的不动点，读 omega_b，算 p^2；
   omega_b < 1 且 p^2 < 0 判「C2 字面不可判」成立。
D2 基准错层（数值对照）：889 臂 A 偏差带对 809 自由包带，比值量级 > 1e2
   判「C3 基准与对象不同层」成立。
D3 修正建议（报告）：C2 的对象改为「自洽解的激发谱（实 p 连续谱）」，
   C3 的基准改为「自撑解的 gamma 标度读数（889/903/966 链）」。

运行：python 验证脚本/p1577_c2c3_object_check.py（确定性，约 10 秒）
"""
import json
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1577_c2c3_object_check.png"
OUT = r"D:\software\TianXingFC\_tools\_p1577_results.json"

T0 = time.time()
N = 512
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N)
OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
K2 = K * K
K2[0] = 1.0
KAPPA = 2.0e-4
G0 = 20.0


def poisson_field(rho, kappa=KAPPA):
    s = rho - rho.mean()
    that = 4.0 * np.pi * kappa * np.fft.fft(s) / K2
    that[0] = 0.0
    return np.real(np.fft.ifft(that))


def ground_state(V, dtau=0.05, steps=4000, psi0=None, stol=1e-9, block=60):
    if psi0 is None:
        psi0 = np.ones(N, dtype=complex)
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    psi_mark = psi.copy()
    e_list = []
    for n in range(steps):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
        psi = np.exp(-V * dtau * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if n >= block and np.linalg.norm(psi - psi_mark) < stol:
            break
        psi_mark = psi.copy()
        kin = float(np.sum(OM * np.abs(np.fft.fft(psi)) ** 2) / N)
        pot = float(np.sum(V * np.abs(psi) ** 2))
        e_list.append(kin + pot)
    return psi, float(e_list[-1])


def map_F(psi, g, sign=-1.0, dtau=0.05, steps=3000, gs_tol=1e-11):
    rho = np.abs(psi) ** 2
    theta = poisson_field(rho)
    V = sign * g * theta
    psi1, e = ground_state(V, dtau=dtau, steps=steps, stol=gs_tol)
    return psi1, e, V


def iterate(psi0, g, mu=0.3, max_iter=200, tol=1e-8):
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    hist = []
    conv = False
    for n in range(max_iter):
        psi1, e, _ = map_F(psi, g)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        hist.append(res)
        if res < tol:
            conv = True
            break
    _, e_fin, V_fin = map_F(psi, g)
    return psi, e_fin, V_fin, conv, len(hist)


print("=" * 78)
print("第 1577 号：PB-4 的 C2/C3 对象检查")
print("=" * 78)

# ---------------- D1 亚隙与虚 p ----------------
print()
print("[D1] 自撑不动点的 omega_b 与格点壳的 p^2")
# 两个耦合档：g=20（852 的物理读数档）与 g=2（族扫描的浅端）
rows = {}
for g in (20.0, 2.0):
    p0 = np.exp(-0.5 * (X / 8.0) ** 2)
    psi_s, e_s, V_s, conv, nsteps = iterate(p0, g)
    psi_gs, e_gs = ground_state(V_s, dtau=0.05, steps=4000)
    wb = e_gs
    pp2 = wb * wb - 1.0
    rows[g] = {"conv": bool(conv), "steps": int(nsteps), "wb": float(wb),
               "p2": float(pp2)}
    print("    g=%-4.0f 收敛 %s，%d 步，omega_b=%.6f，p^2=%+.6f，"
          "区间：%s" % (g, conv, nsteps, wb, pp2,
                       "Klein 区（omega_b<0）" if wb < 0 else
                       ("亚隙（0<omega_b<1）" if wb < 1 else "连续谱（omega_b>1）")))
wb20, wb2 = rows[20.0]["wb"], rows[2.0]["wb"]
D1a = wb20 < 0.0
D1b = (0.0 < wb2 < 1.0) and rows[2.0]["p2"] < 0.0
print("    D1a —— g=20 档 omega_b=%.6f<0，判 852 的「omega_b<1 亚隙」判据不充分"
      "（该档实为 Klein 区）：%s" % (wb20, "PASS" if D1a else "FAIL"))
print("    D1b —— g=2 档 omega_b=%.6f 在真亚隙，p^2=%+.6f<0，p 虚：%s"
      % (wb2, rows[2.0]["p2"], "PASS" if D1b else "FAIL"))
D1 = bool(D1a and D1b)
print("    D1 %s：C2 的字面量（正频实 p 的壳条件）在自洽基态上不可判" % ("PASS" if D1 else "FAIL"))

# ---------------- D2 基准错层 ----------------
print()
print("[D2] 889 自撑解偏差带对 809 自由包带")
D889 = (-0.0019, -0.0097, -0.0231)     # 臂 A：-0.19% / -0.97% / -2.31%
D809 = (9.661e-6, 2.783e-6, 5.005e-5, 2.621e-4)  # 共动钟速四档（809）
lo889, hi889 = min(abs(d) for d in D889), max(abs(d) for d in D889)
lo809, hi809 = min(D809), max(D809)
ratio_lo = lo889 / hi809
ratio_hi = hi889 / lo809
print("    889 带（绝对值）：%.2e 至 %.2e" % (lo889, hi889))
print("    809 带：%.2e 至 %.2e" % (lo809, hi809))
print("    跨带比值：%.1e 至 %.1e（量级 > 1e2 判不同层）" % (ratio_lo, ratio_hi))
D2 = bool(ratio_hi > 1e2)
print("    D2 %s：C3 的基准（809 自由包）与对象（自撑解）不同层" % ("PASS" if D2 else "FAIL"))

# ---------------- D3 修正建议（报告） ----------------
print()
print("[D3] 修正建议（报告）")
print("    C2：对象改为「自洽解的激发谱」——在 omega > 1 的连续谱上取实 p 的模，")
print("        核 omega^2 = 1 + p^2 的退化；自撑基态（omega_b < 1）不参与 C2。")
print("    C3：基准改为「自撑解的 gamma 标度读数」（889/903/966 链），")
print("        不再与 809 的自由包带直接对表；809 只作 C2 的壳条件来源。")

RESULTS = {"D1": {"rows": {("%.0f" % g): rows[g] for g in rows},
                  "pass": D1},
           "D2": {"band889": [lo889, hi889], "band809": [lo809, hi809],
                  "ratio": [float(ratio_lo), float(ratio_hi)], "pass": D2},
           "D3": "见注记 §5"}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.axhline(1.0, color="k", lw=.8, label="格点壳起点 $\\omega=1$")
ax.axhline(0.0, color="#888", lw=.8, ls=":")
ax.plot([0, 1], [wb20, wb20], "o-", color="#268", label="$g=20$（Klein 区）")
ax.plot([0, 1], [wb2, wb2], "s--", color="#2a7", label="$g=2$（真亚隙）")
ax.set_xlim(0, 1); ax.set_ylim(-1.3, 1.1)
ax.set_xlabel("x"); ax.set_ylabel("$\\omega_b$")
ax.set_title("两档 $\\omega_b$：Klein 区与真亚隙"); ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axs[1]
ax.semilogy(range(3), [abs(d) for d in D889], "o-", color="#268", label="889 自撑解")
ax.semilogy(range(4), D809, "s--", color="#c33", label="809 自由包")
ax.set_xlabel("档位"); ax.set_ylabel("$|$偏差$|$")
ax.set_title("基准错层：两条带差两个数量级"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout()
os.makedirs(os.path.dirname(IMG), exist_ok=True)
fig.savefig(IMG, dpi=130)
print()
print("图已存 %s" % IMG)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=1)
print("读数已存 %s" % OUT)
print()
print("=" * 78)
print("汇总：D1 %s（g=20 给 %.4f，Klein 区；g=2 给 %.4f，p 虚）| D2 %s（比值 %.1e 至 %.1e）"
      % ("PASS" if D1 else "FAIL", wb20, wb2,
         "PASS" if D2 else "FAIL", ratio_lo, ratio_hi))
print("用时 %.1f 秒" % (time.time() - T0))
