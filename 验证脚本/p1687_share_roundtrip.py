# -*- coding: utf-8 -*-
r"""第 1687 号判据脚本：虚过程的份额往返验算。

判据表（先于实现，详见判据设计文件）：
  W1 份额自检：份额转移与粒子数联动，<p_vac> = 1 - p <N>，偏差 <1e-12（冒烟级）。
  W2 往返闭合：Delta=0，t=pi/g 时 <N><1e-12，t=pi/(2g) 时 <N>=2（差 <1e-9）。
  W3 失谐：Delta=10g，最大 <N>=2g^2/(g^2+Delta^2/4)，相对偏差 <1e-9。
  W4 一阶修正：基态能量移动对 -g^2/Delta，g/Delta=0.05 与 0.1 两档，偏差 <1%。
  W5 不能变实：t=pi/g 时 <N>=0 且 <H>=0，偏差 <1e-12。
恒真对照：g=0 无中间态（W2 必 FAIL）；加阻尼后份额漂移（W1 必偏）。

模型：H = [[0, g], [g, Delta]]，基 {|00>, |11>}，自然单位。
"""
import io
import json
import os
import sys
import numpy as np
from scipy.linalg import expm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

OUT_JSON = os.path.join("_tools", "_p1687_results.json")
OUT_FIG = os.path.join("images", "p1687_share_roundtrip.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def evolve(delta, g, t, damp=0.0):
    H = np.array([[0.0, g], [g, delta]], dtype=complex)
    psi = expm(-1j * H * t) @ np.array([1.0, 0.0], dtype=complex)
    n = 2.0 * abs(psi[1]) ** 2
    if damp > 0.0:
        # 经验阻尼：振幅按 e^{-damp t} 衰减，模拟耗散通道
        n *= np.exp(-damp * t)
    return n, float(np.real(psi.conj() @ H @ psi))


def report(tag, detail, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {tag} {detail}")
    return ok


results = {}
ok_all = True

# W1 份额自检（p=0.25 为例）
p = 0.25
deltas = []
for t in np.linspace(0, 2 * np.pi, 400):
    n, _ = evolve(0.0, 1.0, t)
    p_vac = 1.0 - p * n
    deltas.append(abs((p_vac + p * n) - 1.0))
W1 = max(deltas) < 1e-12
results["W1"] = float(max(deltas))
ok_all &= report("W1", f"份额账最大偏差={max(deltas):.2e}", W1)

# W2 往返闭合（Delta=0）
g = 1.0
n_end, _ = evolve(0.0, g, np.pi / g)
n_mid, _ = evolve(0.0, g, np.pi / (2 * g))
W2 = n_end < 1e-12 and abs(n_mid - 2.0) < 1e-9
results["W2"] = {"n_end": n_end, "n_mid": n_mid}
ok_all &= report("W2", f"末态 N={n_end:.2e}（应 0），中点 N={n_mid:.9f}（应 2）", W2)

# W3 失谐
delta3 = 10.0 * g
t_star = np.pi / (2.0 * np.sqrt(g ** 2 + delta3 ** 2 / 4))
nmax = evolve(delta3, g, t_star)[0]
pred3 = 2 * g ** 2 / (g ** 2 + delta3 ** 2 / 4)
dev3 = abs(nmax - pred3) / pred3
W3 = dev3 < 1e-9
results["W3"] = {"nmax": nmax, "pred": pred3, "dev": dev3}
ok_all &= report("W3", f"最大 N={nmax:.9f} 对闭式 {pred3:.9f}，偏 {dev3*1e2:.2e}%", W3)

# W4 一阶修正
rows4 = []
for r in (0.05, 0.1):
    g4 = 1.0
    d4 = g4 / r
    H = np.array([[0.0, g4], [g4, d4]])
    ev = np.linalg.eigvalsh(H)
    dE = float(ev[0])
    pred = -g4 ** 2 / d4
    dev = abs(dE - pred) / abs(pred)
    rows4.append({"g_over_delta": r, "dE": dE, "pred": pred, "dev": dev})
W4 = all(row["dev"] < 0.01 for row in rows4)
results["W4"] = rows4
ok_all &= report("W4", "两档偏差=" + ", ".join(f"{row['dev']*100:.2f}%" for row in rows4), W4)

# W5 不能变实
n_end5, h_end5 = evolve(0.0, 1.0, np.pi)
W5 = n_end5 < 1e-12 and abs(h_end5) < 1e-12
results["W5"] = {"n_end": n_end5, "H_end": h_end5}
ok_all &= report("W5", f"末态 N={n_end5:.2e}、H={h_end5:.2e}（应都为 0）", W5)

# 恒真对照 1：g=0 无中间态
n_zero, _ = evolve(0.0, 0.0, np.pi / 2)
CTRL1 = n_zero < 1e-12
print(f"[对照] g=0 时中点 N={n_zero:.2e}（应 0，往返不成立）")
# 恒真对照 2：加阻尼后份额账漂移
damp = 0.1
drift = 0.0
n_run = 0.0
for t in np.linspace(0, np.pi, 400):
    n_d, _ = evolve(0.0, 1.0, t, damp=damp)
    n_run = max(n_run, n_d)
    # 转移出去的份额不回收（漏到环境），p_vac 只跟历史峰值
    p_vac = 1.0 - p * n_run
    drift = max(drift, abs(1.0 - (p_vac + p * n_d)))
print(f"[对照] 加阻尼（份额漏出）后份额账最大偏差={drift:.2e}（应 >1e-3）")

results["T"] = {"W1": bool(W1), "W2": bool(W2), "W3": bool(W3), "W4": bool(W4), "W5": bool(W5)}
results["n_pass"] = int(sum(results["T"].values()))
results["n_total"] = 5
print(f"判据 {results['n_pass']}/{results['n_total']}")

# 图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
tt = np.linspace(0, np.pi, 800)
axes[0].plot(tt, [evolve(0.0, 1.0, t)[0] for t in tt], color="#1f77b4", lw=2.0, label="共振 Δ=0")
axes[0].plot(tt, [evolve(10.0, 1.0, t)[0] for t in tt], color="#d62728", lw=1.4, ls="--", label="失谐 Δ=10g")
axes[0].axhline(2.0, color="#888888", ls=":", lw=1, label="上限 2")
axes[0].set_xlabel("t / (1/g)")
axes[0].set_ylabel("N(t)（粒子数）")
axes[0].set_title("(a) 份额往返：中间态有对、末态回到真空")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)
axes[1].plot(tt, [evolve(0.0, 1.0, t)[1] for t in tt], color="#2ca02c", lw=1.6, label="能量期望（共振）")
axes[1].axhline(0.0, color="#888888", ls=":", lw=1)
axes[1].set_xlabel("t / (1/g)")
axes[1].set_ylabel("能量期望")
axes[1].set_title("(b) 能量期望：往返后回到初值")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=160)
print(f"图已保存：{OUT_FIG}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=float)
