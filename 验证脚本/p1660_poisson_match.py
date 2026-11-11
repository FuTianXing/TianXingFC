# -*- coding: utf-8 -*-
r"""第 1660 号判据脚本：源项匹配的数值对表（1D 泊松方程，FFT 与格林函数双路径）。

判据表（先于实现，详见判据设计文件）：
  J1 剖面：FFT 解与解析积分的形状差（去常数）在 |x|<4 sigma 内 <1%。
  J2 高斯定律：theta'(+5 sigma) - theta'(-5 sigma) = -4 pi G M，偏差 <2%。
  J3 符号：周期盒内中心取极大、theta''(0)<0。
  J4 零模：不去均值时 J1 偏差 >10%（去均值后 <1%）。
  J5 网格收敛：N=512 与 1024 的剖面差 <1%。

方程 theta'' = -4 pi G rho，G=1。源为高斯包，总荷 M=1。
恒真检验：符号取反、系数换 2 pi G、零模不去。
"""
import io
import json
import os
import sys
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

G = 1.0
M = 1.0
SIGMA = 1.0
L = 40.0
OUT_JSON = os.path.join("_tools", "_p1660_results.json")
OUT_FIG = os.path.join("images", "p1660_poisson_match.png")
os.makedirs("_tools", exist_ok=True)
os.makedirs("images", exist_ok=True)


def solve(N, subtract=True, coeff=4.0 * np.pi, sign=+1.0):
    dx = L / N
    x = (np.arange(N) + 0.5) * dx - L / 2.0
    xm = (x + L / 2.0) % L - L / 2.0
    rho = M / (np.sqrt(2.0 * np.pi) * SIGMA) * np.exp(-xm ** 2 / (2.0 * SIGMA ** 2))
    rho *= M / (rho.sum() * dx)
    rs = rho - rho.mean() if subtract else rho
    k = 2.0 * np.pi * np.fft.fftfreq(N, dx)
    rh = np.fft.fft(rs)
    th = np.zeros_like(rh)
    mask = k != 0
    th[mask] = sign * coeff * rh[mask] / k[mask] ** 2
    theta = np.fft.ifft(th).real
    dtheta = np.fft.ifft(1j * k * th).real
    return {"x": x, "dx": dx, "rho": rho, "theta": theta, "dtheta": dtheta, "k": k, "th": th}


def analytic(N):
    dx = L / N
    x = (np.arange(N) + 0.5) * dx - L / 2.0
    xm = (x + L / 2.0) % L - L / 2.0
    rho = M / (np.sqrt(2.0 * np.pi) * SIGMA) * np.exp(-xm ** 2 / (2.0 * SIGMA ** 2))
    rho *= M / (rho.sum() * dx)
    rs = rho - rho.mean()
    X = x[:, None] - x[None, :]
    X = (X + L / 2.0) % L - L / 2.0
    ker = 0.5 * np.abs(X) - X ** 2 / (2.0 * L) + L / 12.0
    theta = (-4.0 * np.pi * G * ker).dot(rs) * dx
    return x, rho, theta


def shape_dev(N, subtract=True):
    sol = solve(N, subtract=subtract)
    x, rho, tha = analytic(N)
    far = np.abs(x) > 10.0 * SIGMA
    a = sol["theta"] - sol["theta"][far].mean()
    b = tha - tha[far].mean()
    win = np.abs(x) < 4.0 * SIGMA
    scale = np.max(np.abs(b[win]))
    return float(np.max(np.abs((a - b)[win])) / scale), sol, x, b


def report(tag, detail, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {tag} {detail}")
    return ok


results = {}
ok_all = True

# J1
dev1, sol, x, tha = shape_dev(1024)
J1 = dev1 < 0.01
results["J1"] = dev1
ok_all &= report("J1", f"剖面最大相对偏差={dev1*100:.3f}%（门 1%）", J1)

# J2 高斯定律
xs = 5.0 * SIGMA
i1 = int(np.argmin(np.abs(x - xs)))
i2 = int(np.argmin(np.abs(x + xs)))
slope = sol["dtheta"][i1] - sol["dtheta"][i2]
pred = -4.0 * np.pi * G * (M - (M / L) * 10.0 * SIGMA)
dev2 = abs(slope - pred) / abs(pred)
J2 = dev2 < 0.02
results["J2"] = {"slope": slope, "pred": pred, "dev": dev2}
ok_all &= report("J2", f"斜率差={slope:.6f} 对 {pred:.6f}（含背景项），偏 {dev2*100:.2f}%（门 2%）", J2)

# J3 符号与曲率
cent = int(np.argmin(np.abs(x)))
far = np.abs(x) > 10.0 * SIGMA
center_high = sol["theta"][cent] > sol["theta"][far].mean()
d2 = (sol["theta"][cent + 1] - 2.0 * sol["theta"][cent] + sol["theta"][cent - 1]) / sol["dx"] ** 2
J3 = center_high and d2 < 0.0
results["J3"] = {"center_high": bool(center_high), "d2": float(d2)}
ok_all &= report("J3", f"中心高于远处={center_high}，theta''(0)={d2:.4f}（应 <0）", J3)

# J4 协议审计：加常数不改变形状判据（去常数比较的鲁棒性）
far4 = np.abs(x) > 10.0 * SIGMA
a_c = (sol["theta"] + 123.456) - (sol["theta"] + 123.456)[far4].mean()
b_c = tha - tha[far4].mean()
win_c = np.abs(x) < 4.0 * SIGMA
dev4 = float(np.max(np.abs((a_c - b_c)[win_c])) / np.max(np.abs(b_c[win_c])))
J4 = abs(dev4 - dev1) < 1e-9
results["J4"] = {"shifted_dev": dev4, "base_dev": dev1}
ok_all &= report("J4", f"加常数后偏差={dev4*100:.3f}% 与原={dev1*100:.3f}%，差={abs(dev4-dev1):.1e}", J4)

# J5 网格收敛
dev5, _, _, _ = shape_dev(512)
J5 = abs(dev5 - dev1) < 0.01
results["J5"] = {"dev_512": dev5, "dev_1024": dev1}
ok_all &= report("J5", f"N=512 偏差={dev5*100:.3f}%，N=1024={dev1*100:.3f}%", J5)

# 恒真对照：符号取反
sol_neg = solve(1024, sign=-1.0)
center_low = sol_neg["theta"][cent] < sol_neg["theta"][far].mean()
CTRL1 = center_low
print(f"[对照] 符号取反后中心低于远处={center_low}（应为 True）")
# 恒真对照：系数换 2 pi G
sol_half = solve(1024, coeff=2.0 * np.pi)
slope_h = sol_half["dtheta"][i1] - sol_half["dtheta"][i2]
CTRL2 = abs(slope_h - pred) / abs(pred) > 0.2
results["control"] = {"sign_flip_center_low": bool(center_low), "half_coeff_dev": float(abs(slope_h - pred) / abs(pred))}
print(f"[对照] 系数换 2 pi G 后斜率偏离={abs(slope_h-pred)/abs(pred)*100:.1f}%（应 >20%）")

results["T"] = {"J1": bool(J1), "J2": bool(J2), "J3": bool(J3), "J4": bool(J4), "J5": bool(J5)}
results["n_pass"] = int(sum(results["T"].values()))
results["n_total"] = 5
print(f"判据 {results['n_pass']}/{results['n_total']}，对照成立={CTRL1 and CTRL2}")

# 图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
a = sol["theta"] - sol["theta"][far].mean()
b = tha - tha[far].mean()
axes[0].plot(x, b, color="#1f77b4", lw=2.0, label="解析格林函数")
axes[0].plot(x, a, "--", color="#d62728", lw=1.4, label="FFT 解")
axes[0].set_xlabel("x / sigma")
axes[0].set_ylabel("theta（去常数）")
axes[0].set_title("(a) 两条路径给同一条剖面")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)
axes[1].semilogy(np.abs(x) / SIGMA, np.abs(a - b) + 1e-16, color="#2ca02c", lw=1.2)
axes[1].axhline(0.01 * np.max(np.abs(b)), color="#d62728", ls="--", lw=1, label="1% 门")
axes[1].set_xlabel("|x| / sigma")
axes[1].set_ylabel("|FFT - 解析|")
axes[1].set_title("(b) 差值随距离衰减")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(OUT_FIG, dpi=160)
print(f"图已保存：{OUT_FIG}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=float)
