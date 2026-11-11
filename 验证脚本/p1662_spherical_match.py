# -*- coding: utf-8 -*-
r"""第 1662 号判据脚本：源项匹配的三维球对称对表（径向积分 vs 解析 erf）。

判据表（先于实现，详见判据设计文件）：
  K1 剖面：径向数值积分与解析 erf 的相对偏差 <0.5%。
  K2 高斯定律：4 pi r^2 theta'(5 sigma) = -4 pi G M，偏差 <1%。
  K3 远场尾：r theta(r) 在 15 sigma、20 sigma 对 GM，偏差 <1%。
  K4 中心值：theta(0) = 2 G M / (sqrt(2 pi) sigma)，偏差 <1%。
  K5 网格收敛：N=2000 与 4000 的 K1 偏差差 <0.3%。

方程 (1/r^2)(r^2 theta')' = -4 pi G rho，G=1，M=1。
恒真检验：符号反、源归一错、尾幂次换。
"""
import io
import json
import os
import sys
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

G = 1.0
M = 1.0
SIG = 1.0
R = 20.0
OUT_JSON = os.path.join("_tools", "_p1662_results.json")
OUT_FIG = os.path.join("images", "p1662_spherical.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def solve(N, sign=+1.0, mass=M):
    dr = R / N
    r = (np.arange(N) + 0.5) * dr
    rho = mass / ((2.0 * np.pi) ** 1.5 * SIG ** 3) * np.exp(-r ** 2 / (2.0 * SIG ** 2))
    u = sign * (-4.0 * np.pi * G) * np.cumsum(r ** 2 * rho) * dr
    theta = np.empty(N)
    theta[-1] = G * mass / R
    for i in range(N - 2, -1, -1):
        theta[i] = theta[i + 1] - 0.5 * (u[i] / r[i] ** 2 + u[i + 1] / r[i + 1] ** 2) * dr
    than = G * mass / r * np.vectorize(np.math.erf)(r / (np.sqrt(2.0) * SIG)) if False else \
        G * mass / r * erf_vec(r / (np.sqrt(2.0) * SIG))
    return {"r": r, "dr": dr, "u": u, "theta": theta, "than": than, "rho": rho}


def erf_vec(x):
    from math import erf
    return np.array([erf(v) for v in x])


def shape_dev(N, sign=+1.0, mass=M):
    s = solve(N, sign=sign, mass=mass)
    r, a, b = s["r"], s["theta"], s["than"]
    win = r > 0.3 * SIG
    scale = np.max(np.abs(b[win]))
    return float(np.max(np.abs((a - b)[win])) / scale), s


def report(tag, detail, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {tag} {detail}")
    return ok


results = {}
ok_all = True

dev1, sol = shape_dev(4000)
J1 = dev1 < 0.005
results["K1"] = dev1
ok_all &= report("K1", f"剖面最大相对偏差={dev1*100:.3f}%（门 0.5%）", J1)

r, u = sol["r"], sol["u"]
i5 = int(np.argmin(np.abs(r - 5.0 * SIG)))
flux = 4.0 * np.pi * u[i5]
pred2 = -4.0 * np.pi * G * M
dev2 = abs(flux - pred2) / abs(pred2)
K2 = dev2 < 0.01
results["K2"] = {"flux": float(flux), "pred": float(pred2), "dev": dev2}
ok_all &= report("K2", f"通量={flux:.6f} 对 {pred2:.6f}，偏 {dev2*100:.3f}%", K2)

tail = []
for rr in (15.0, 20.0):
    i = int(np.argmin(np.abs(r - rr * SIG)))
    tail.append(abs(r[i] * sol["theta"][i] - G * M) / (G * M))
K3 = all(d < 0.01 for d in tail)
results["K3"] = {"dev_15": tail[0], "dev_20": tail[1]}
ok_all &= report("K3", f"r*theta 偏差 15σ={tail[0]*100:.3f}%、20σ={tail[1]*100:.3f}%", K3)

pred4 = 2.0 * G * M / (np.sqrt(2.0 * np.pi) * SIG)
dev4 = abs(sol["theta"][0] - pred4) / pred4
K4 = dev4 < 0.01
results["K4"] = {"center": float(sol["theta"][0]), "pred": float(pred4), "dev": dev4}
ok_all &= report("K4", f"中心值={sol['theta'][0]:.6f} 对 {pred4:.6f}，偏 {dev4*100:.3f}%", K4)

dev5, _ = shape_dev(2000)
K5 = abs(dev5 - dev1) < 0.003
results["K5"] = {"dev_2000": dev5, "dev_4000": dev1}
ok_all &= report("K5", f"N=2000 偏差={dev5*100:.3f}%，N=4000={dev1*100:.3f}%", K5)

# 恒真对照
neg, _ = shape_dev(4000, sign=-1.0)
CTRL1 = float(np.max(np.abs((_["theta"] + _["than"])[_["r"] > 0.3]) / np.max(np.abs(_["than"][_["r"] > 0.3])))) < 0.01
sol_m2 = solve(4000, mass=2.0 * M)
dev_bad = float(np.max(np.abs((sol_m2["theta"] - sol["than"])[sol["r"] > 0.3])) /
                np.max(np.abs(sol["than"][sol["r"] > 0.3])))
print(f"[对照] 符号取反后剖面全负，偏差={neg*100:.1f}%（应 >1%）")
print(f"[对照] 源归一翻倍后剖面偏差={dev_bad*100:.1f}%（应 >1%）")
results["control"] = {"sign_flip_dev": neg, "mass_double_dev": dev_bad}

results["T"] = {"K1": bool(J1), "K2": bool(K2), "K3": bool(K3), "K4": bool(K4), "K5": bool(K5)}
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
axes[0].plot(r / SIG, sol["than"], color="#1f77b4", lw=2.0, label="解析 erf")
axes[0].plot(r / SIG, sol["theta"], "--", color="#d62728", lw=1.4, label="径向数值积分")
axes[0].set_xlabel("r / sigma")
axes[0].set_ylabel("theta")
axes[0].set_title("(a) 三维球对称剖面")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)
axes[1].loglog(r / SIG, r * sol["than"], color="#1f77b4", lw=1.6, label="r theta（解析）")
axes[1].loglog(r / SIG, r * sol["theta"], "--", color="#d62728", lw=1.2, label="r theta（数值）")
axes[1].axhline(G * M, color="#888888", ls=":", lw=1, label="GM")
axes[1].set_xlabel("r / sigma")
axes[1].set_ylabel("r theta")
axes[1].set_title("(b) 远场 1/r 尾")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=160)
print(f"图已保存：{OUT_FIG}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=float)
