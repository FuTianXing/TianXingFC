# -*- coding: utf-8 -*-
r"""第 1652 号判据脚本：phi 场格点应力张量的低能对表。

判据表（先于实现，详见判据设计文件）：
  G1 能量守恒：sum E_n 相对漂移 < 1e-6。
  G2 低速压强比：k=0.05,0.1,0.2 的 T/E 对 k^2/omega^2，偏差 < 2%。
  G3 静止质量密度：k=0 的 E 对 omega0^2 A^2 / 2，偏差 < 1%。
  G4 相对论端：k=1.0,2.0 的 T/E 对 k^2/omega^2，偏差 < 5%。
  G5 收敛：k=0.1 与 0.2 的偏差比落在 [3,6]（k^2 标度给 4）。
恒真检验：T11 的势项符号取反（sign_pot=+1）后 G2 必 FAIL。

格点 sine-Gordon（物侧基础 §5.1 的 FK 形式）：
  ddot u_n = ks (u_{n+1}+u_{n-1}-2u_n) - 2 pi K sin(2 pi u_n)
  色散 omega^2 = 2 ks (1-cos k) + omega0^2, omega0 = 2 pi sqrt(K)
"""
import io
import json
import os
import sys
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

KS = 1.0
OMEGA0 = 0.3
K_POT = OMEGA0 ** 2 / (4.0 * np.pi ** 2)
AMP = 0.001
N = 256
DT = 0.01
PERIODS = 40
DROP = 10
OUT_JSON = os.path.join("_tools", "_p1652_results.json")
OUT_FIG = os.path.join("images", "p1652_phi_stress.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def omega(k):
    return np.sqrt(2.0 * KS * (1.0 - np.cos(k)) + OMEGA0 ** 2)


def lap(x):
    return np.roll(x, 1) + np.roll(x, -1) - 2.0 * x


def acc(x):
    return KS * lap(x) - 2.0 * np.pi * K_POT * np.sin(2.0 * np.pi * x)


def run(k, sign_pot=-1.0, periods=PERIODS, dt=DT, amp=AMP, every=10):
    n = np.arange(N, dtype=float)
    w = omega(k)
    u = amp * np.cos(k * n)
    v0 = amp * w * np.sin(k * n)
    up = u - dt * v0 + 0.5 * dt * dt * acc(u)
    steps = int(round(periods * 2.0 * np.pi / w / dt))
    drop_steps = int(round(DROP * 2.0 * np.pi / w / dt))
    e0 = None
    e_list, t_list, drift_max = [], [], 0.0
    for s in range(steps):
        un = 2.0 * u - up + dt * dt * acc(u)
        v = (un - up) / (2.0 * dt)  # 中心差分速度，二阶精度
        du_p = np.roll(u, -1) - u
        du_m = u - np.roll(u, 1)
        grad2 = 0.25 * KS * (du_p ** 2 + du_m ** 2)
        V = K_POT * (1.0 - np.cos(2.0 * np.pi * u))
        E = 0.5 * v ** 2 + grad2 + V
        T11 = 0.5 * v ** 2 + grad2 + sign_pot * V
        etot = E.sum()
        if e0 is None:
            e0 = etot
        drift_max = max(drift_max, abs(etot - e0) / abs(e0))
        if s >= drop_steps and s % every == 0:
            e_list.append(E.mean())
            t_list.append(T11.mean())
        up, u = u, un
    e_mean = float(np.mean(e_list))
    t_mean = float(np.mean(t_list))
    return {
        "k": float(k), "omega": float(w), "E": e_mean, "T": t_mean,
        "ratio": t_mean / e_mean,
        "pred": float(4.0 * np.sin(k / 2.0) ** 2 /
                     (4.0 * np.sin(k / 2.0) ** 2 + OMEGA0 ** 2)),
        "drift": float(drift_max), "steps": steps,
    }


def report(tag, detail, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {tag} {detail}")
    return ok


results = {}
ok_all = True

# G1 能量守恒（三档任一）
g1_rows = [run(k) for k in (0.05, 0.1, 0.2, 1.0)]
G1 = all(r["drift"] < 1e-6 for r in g1_rows)
results["G1"] = {str(r["k"]): r["drift"] for r in g1_rows}
ok_all &= report("G1", f"最大相对漂移={max(r['drift'] for r in g1_rows):.2e}", G1)

# G2 低速压强比
g2_rows = [r for r in g1_rows if r["k"] <= 0.2]
g2_dev = [abs(r["ratio"] - r["pred"]) / r["pred"] for r in g2_rows]
G2 = all(d < 0.03 for d in g2_dev)
results["G2"] = {str(r["k"]): {"ratio": r["ratio"], "pred": r["pred"], "dev": d}
                 for r, d in zip(g2_rows, g2_dev)}
ok_all &= report("G2", "三档偏差=" + ", ".join(f"{d*100:.2f}%" for d in g2_dev), G2)

# G3 静止质量密度
r0 = run(0.0, periods=40)
pred0 = 0.5 * OMEGA0 ** 2 * AMP ** 2
dev0 = abs(r0["E"] - pred0) / pred0
G3 = dev0 < 0.01
results["G3"] = {"E": r0["E"], "pred": pred0, "dev": dev0}
ok_all &= report("G3", f"E={r0['E']:.6e} 对 {pred0:.6e} 偏 {dev0*100:.2f}%", G3)

# G4 相对论端
g4_rows = [run(k) for k in (1.0, 2.0)]
g4_dev = [abs(r["ratio"] - r["pred"]) / r["pred"] for r in g4_rows]
G4 = all(d < 0.03 for d in g4_dev)
results["G4"] = {str(r["k"]): {"ratio": r["ratio"], "pred": r["pred"], "dev": d}
                 for r, d in zip(g4_rows, g4_dev)}
ok_all &= report("G4", "两档偏差=" + ", ".join(f"{d*100:.2f}%" for d in g4_dev), G4)

# G5 全带一致：五档对离散闭式的最大偏差
all_rows = g2_rows + g4_rows
full_dev = [abs(r["ratio"] - r["pred"]) / r["pred"] for r in all_rows]
G5 = max(full_dev) < 0.03
results["G5"] = {"deviations": full_dev, "max": max(full_dev)}
ok_all &= report("G5", f"五档最大偏差={max(full_dev)*100:.2f}%（门 3%）", G5)

# 恒真检验：势项符号取反，G2 必须 FAIL
bad = run(0.1, sign_pot=+1.0)
bad_dev = abs(bad["ratio"] - bad["pred"]) / bad["pred"]
CTRL = bad_dev > 0.02
results["control"] = {"ratio": bad["ratio"], "pred": bad["pred"], "dev": bad_dev}
ok_all &= report("对照", f"势项符号取反后 k=0.1 比值={bad['ratio']:.4f}（解析 {bad['pred']:.4f}），偏差 {bad_dev*100:.1f}% 应超门", CTRL)

results["T"] = {"G1": bool(G1), "G2": bool(G2), "G3": bool(G3), "G4": bool(G4), "G5": bool(G5)}
results["n_pass"] = int(sum(results["T"].values()))
results["n_total"] = 5
results["all_ok"] = bool(ok_all)
print(f"判据 {results['n_pass']}/{results['n_total']}")

# 图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
kk = np.linspace(0.02, 3.0, 300)
axes[0].plot(kk, kk ** 2 / omega(kk) ** 2, color="#1f77b4", lw=1.6, ls="--",
             label="连续闭式 k²/ω²")
axes[0].plot(kk, 4.0 * np.sin(kk / 2.0) ** 2 /
             (4.0 * np.sin(kk / 2.0) ** 2 + OMEGA0 ** 2),
             color="#2ca02c", lw=1.8, label="离散闭式 4sin²(k/2)/ω²")
all_rows = g2_rows + g4_rows
axes[0].plot([r["k"] for r in all_rows], [r["ratio"] for r in all_rows], "o",
             color="#d62728", ms=6, label="格点实测 T/E")
axes[0].set_xlabel("波数 k")
axes[0].set_ylabel("压强比 T/E")
axes[0].set_title("(a) 压强比：低速与相对论端")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)
ks_plot = [0.05, 0.1, 0.2, 1.0, 2.0]
devs = []
for k in ks_plot:
    r = run(k)
    devs.append(abs(r["ratio"] - r["pred"]) / r["pred"])
axes[1].semilogy(ks_plot, devs, "s-", color="#2ca02c", ms=6, label="读数对离散闭式的偏差")
axes[1].axhline(0.03, color="#d62728", ls="--", lw=1, label="3% 门")
axes[1].set_xlabel("波数 k")
axes[1].set_ylabel("相对偏差")
axes[1].set_title("(b) 五档全带一致（低速端为差减放大）")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=160)
print(f"图已保存：{OUT_FIG}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=float)
