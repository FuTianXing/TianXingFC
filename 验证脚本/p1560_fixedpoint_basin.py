# -*- coding: utf-8 -*-
"""
第 1560 号：PB-4 自指闭环——不动点的吸引盆地半径

背景
----
第 845 号把 PB-4 落成四映射闭环 psi -> rho -> theta -> V -> 基态 -> psi，
不动点方程 F[psi]=psi。第 852 号在 g=20、一维自洽阱上给：存在（61 至 63 步
收敛到 8e-9）、唯一（三初值最大差 9.4e-10）、压缩（零模补空间谱半径 0.156）。
第 876 号把阱换根式链、源换 T00，压缩率 0.200。
局部压缩给的是「不动点邻域内收敛」，盆地半径（多远的初值仍收敛到它）未测。
本轮补这一件：同一映射、同一 g，扫初值宽度与形状，定盆地的上下边界与形状容差。

理论期望（判据之前先立）
------------------------
F 在不动点处局部压缩（lambda=0.156），故邻域内必收敛；远离时四映射的
非线性（泊松的 1/k^2、基态的阈值选择）可能把迭代推到别的解或发散。
预期盆地是有限区间：初值太窄时泊松场更陡、阱更深，可能落到更紧的解；
初值太宽时阱太浅、基态铺到格点全宽，可能不收敛。
判据因此写成边界与唯一性，不预设盆地必然存在。

判据
----
T1 盆地边界：高斯初值宽 w0 in {4,6,8,12,16,20,30,40,60,80,120} 逐档迭代
   （g=20, mu=0.3, tol=1e-8, max_iter=200），报收敛档数与边界。
T2 唯一性跨盆地：所有收敛档的不动点到参考解（w0=8）的 L2 距离 < 1e-6。
T3 收敛速率：迭代步数随 |w0-w*| 单调增（报告），并与局部压缩率 0.156 的量级对照。
T4 形状容差：双峰、平顶、偏置高斯三种形状初值的收敛性与落到的不动点。

运行：python 验证脚本/p1560_fixedpoint_basin.py（确定性，约 3 分钟）
"""
import os
import json
import math
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1560_fixedpoint_basin.png"
OUT = r"D:\software\TianXingFC\_tools\_p1560_results.json"

T0 = time.time()
N = 512
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N)
OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
K2 = K * K
K2[0] = 1.0
KAPPA = 2.0e-4
G0 = 20.0
WS = (4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0)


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
    done = False
    for n in range(steps):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
        psi = np.exp(-V * dtau * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if n >= block and np.linalg.norm(psi - psi_mark) < stol:
            done = True
            break
        psi_mark = psi.copy()
        kin = float(np.sum(OM * np.abs(np.fft.fft(psi)) ** 2) / N)
        pot = float(np.sum(V * np.abs(psi) ** 2))
        e_list.append(kin + pot)
    return psi, float(e_list[-1]), np.asarray(e_list), done


def map_F(psi, g, sign=-1.0, dtau=0.05, steps=3000, gs_tol=1e-11):
    rho = np.abs(psi) ** 2
    theta = poisson_field(rho)
    V = sign * g * theta
    psi1, e, _, _ = ground_state(V, dtau=dtau, steps=steps, stol=gs_tol)
    return psi1, e, V, theta


def width_of(psi):
    w = np.abs(psi) ** 2
    xc = float(np.sum(X * w))
    return float(np.sqrt(np.sum((X - xc / max(np.sum(w), 1e-300)) ** 2 * w)))


def iterate(psi0, g, sign=-1.0, mu=0.3, max_iter=200, tol=1e-8, dtau=0.05, steps=1500, gs_tol=1e-11):
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    hist = []
    conv = False
    for n in range(max_iter):
        psi1, e, _, _ = map_F(psi, g, sign, dtau=dtau, steps=steps, gs_tol=gs_tol)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        hist.append(res)
        if res < tol:
            conv = True
            break
    return psi, np.asarray(hist), conv


print("=" * 78)
print("第 1560 号：PB-4 不动点的吸引盆地（g=%.1f, mu=0.3, tol=1e-8）" % G0)
print("=" * 78)

# ---------------- T1 盆地边界 ----------------
print()
print("[T1] 高斯初值宽扫描")
res = {}
ref = None
for w0 in WS:
    p0 = np.exp(-0.5 * (X / w0) ** 2)
    t1 = time.time()
    psi_f, hist, conv = iterate(p0, G0)
    dt = time.time() - t1
    wf = width_of(psi_f)
    dist = float("nan")
    if conv and ref is not None:
        dist = float(np.sqrt(np.sum(np.abs(psi_f - ref) ** 2)))
    if conv and ref is None:
        ref = psi_f
    res[w0] = {"conv": bool(conv), "steps": len(hist), "res": float(hist[-1]),
               "width": wf, "dist": dist, "sec": dt}
    print("    w0=%-5.0f 收敛 %-5s 步数 %3d 末残差 %.2e 宽度 %.3f 距参考 %s 用时 %.1fs"
          % (w0, str(conv), len(hist), hist[-1], wf,
             ("%.2e" % dist) if conv and ref is not None and w0 != 8.0 else "参考", dt))

conv_list = [w0 for w0 in WS if res[w0]["conv"]]
print("    收敛档 %d/%d，边界 [%.0f, %.0f]"
      % (len(conv_list), len(WS),
         min(conv_list) if conv_list else float("nan"),
         max(conv_list) if conv_list else float("nan")))
T1 = len(conv_list) >= 3
print("    T1 %s（至少 3 档收敛即判盆地非空）" % ("PASS" if T1 else "FAIL"))

# ---------------- T2 唯一性 ----------------
dists = [res[w0]["dist"] for w0 in conv_list if w0 != 8.0 and not math.isnan(res[w0]["dist"])]
T2 = len(dists) > 0 and max(dists) < 1e-6
print()
print("[T2] 跨盆地唯一性：收敛档到参考解的最大距离 %.2e（判据 < 1e-6）-> %s"
      % (max(dists) if dists else float("nan"), "PASS" if T2 else "FAIL"))

# ---------------- T3 速率 ----------------
print()
print("[T3] 收敛速率（报告）：步数对 |w0-w*|")
mono = True
prev = None
for w0 in conv_list:
    d = abs(w0 - 8.0)
    n = res[w0]["steps"]
    print("    |w0-8|=%-5.0f 步数 %3d" % (d, n))
    if prev is not None and n < prev:
        mono = False
    prev = n
print("    步数随距离单调增：%s（局部压缩率 0.156 对应每步缩 15.6%%）" % ("是" if mono else "否"))

# ---------------- T4 形状容差 ----------------
print()
print("[T4] 形状扰动初值")
shapes = {}
d = 15.0
shapes["双峰"] = np.exp(-0.5 * ((X - d) / 10.0) ** 2) + np.exp(-0.5 * ((X + d) / 10.0) ** 2)
shapes["平顶"] = np.where(np.abs(X) < 15.0, 1.0, 0.0) * 1.0
shapes["偏置"] = np.exp(-0.5 * ((X - 30.0) / 10.0) ** 2)
def aligned_dist(a, b):
    """模平移的 L2 距离：用密度互相关找最佳整数平移后比。"""
    da = np.abs(a) ** 2
    db = np.abs(b) ** 2
    c = np.real(np.fft.ifft(np.fft.fft(da) * np.conj(np.fft.fft(db))))
    sh = int(np.argmax(c))
    bs = np.roll(b, sh)
    return float(np.sqrt(np.sum(np.abs(a - bs) ** 2))), int(sh - N if sh > N // 2 else sh)


for name, p0 in shapes.items():
    psi_f, hist, conv = iterate(p0, G0)
    wf = width_of(psi_f)
    if conv and ref is not None:
        dist, sh = aligned_dist(psi_f, ref)
    else:
        dist, sh = float("nan"), 0
    shapes[name] = {"conv": bool(conv), "steps": len(hist), "width": wf,
                    "dist_aligned": dist, "shift": sh}
    print("    %-4s 收敛 %-5s 步数 %3d 宽度 %.3f 模平移后距参考 %.2e（平移 %+d 格）"
          % (name, str(conv), len(hist), wf, dist, sh))
T4 = all(v["conv"] and (not math.isnan(v["dist_aligned"])) and v["dist_aligned"] < 1e-6
         for v in shapes.values())
print("    T4 %s（三形状收敛到同一剖面，模平移）" % ("PASS" if T4 else "FAIL"))

RESULTS = {"T1": {"res": {str(k): v for k, v in res.items()},
                  "conv": [float(w) for w in conv_list], "pass": T1},
           "T2": {"dists": dists, "pass": T2},
           "T3": {"mono": bool(mono)},
           "T4": {"shapes": shapes, "pass": T4}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
allw = np.array(WS)
steps = np.array([res[w]["steps"] if res[w]["conv"] else 200 for w in WS])
conv = np.array([1.0 if res[w]["conv"] else 0.0 for w in WS])
ax.semilogx(allw, steps, "o-", color="#268")
for w in WS:
    if not res[w]["conv"]:
        ax.plot([w], [200], "rx", ms=10)
ax.set_xlabel("初值宽 $w_0$"); ax.set_ylabel("迭代步数（未收敛记 200）")
ax.set_title("收敛步数对初值宽（红叉=未收敛）"); ax.grid(alpha=.3, which="both")

ax = axs[1]
ww = [res[w]["width"] for w in conv_list]
ax.semilogx([w for w in conv_list], ww, "o-", color="#2a7")
ax.set_xlabel("初值宽 $w_0$"); ax.set_ylabel("不动点宽")
ax.set_title("所有收敛档落到同一宽度"); ax.grid(alpha=.3, which="both")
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
print("汇总：T1 %s（%d/%d 收敛）| T2 %s | T3 单调 %s | T4 %s"
      % ("PASS" if T1 else "FAIL", len(conv_list), len(WS),
         "PASS" if T2 else "FAIL", "是" if mono else "否",
         "PASS" if T4 else "FAIL"))
print("用时 %.1f 秒" % (time.time() - T0))
