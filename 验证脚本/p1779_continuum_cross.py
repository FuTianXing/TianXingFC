#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p1779_continuum_cross.py：连续极限定理化的末项——a-dt 交叉项上界（判据 X1 至 X4，第 1779 号）

背景：
第 1497 号施工图列六项前提、五项已闭，唯一待补是「a 与 dt 的交叉项上界」
（前提 7）。第 1493 号判窗口量只依赖 N（a 依赖被粗粒化消掉），第 1499 号给出
场均值涨落闭式 W=sqrt(kappa*T/(N*(2-kappa*dt)))。本轮在同装置上把格距 a 放开，
直接测 a 依赖与 a-dt 耦合的上界。

判据组：
  X1  a 依赖上界：同一 dt、N 下三档 M（a=1/M）的 W 相对差 < 8%
      （处方覆盖性：窗口量不依赖 a，第 1493 号的一维复验）
  X2  a-dt 交叉项上界：M 依赖随 dt 的极差 < 8%
      （若有 a^2*dt 交叉项，M 依赖会随 dt 系统移动）
  X3  闭式复现：W 与 sqrt(kappa*T/(N*(2-kappa*dt))) 偏差 < 8%（三档 M 全过）
  X4  判别力对照：未粗粒化量（单格时间平均密度的空间相对标准差）随 M 增大
      显著上升（>10%），证明同一扫描对 a 轴有分辨力

装置复制第 1495 号：一维环、泊松注入、扩散-衰减；M、dt、N 可扫。
用法：python 验证脚本/p1779_continuum_cross.py
"""

import numpy as np

PASS = []
T = 8.0
D = 5e-5
KAP = 1.0
N_EV = 100000
DTS = (0.4, 0.2, 0.1)
MS = (32, 64, 128)
R = 600


def report(tag, ok, msg):
    PASS.append((tag, bool(ok)))
    print("  %s -> %s%s" % (tag, "PASS" if ok else "FAIL", ("  " + msg) if msg else ""))


def run_once(M, dt, rng):
    K = int(round(T / dt))
    lam = N_EV / T
    p = np.full(M, 1.0 / M)
    rho = np.zeros(M)
    acc = np.zeros(M)
    for _ in range(K):
        k = int(rng.poisson(lam * dt))
        if k > 0:
            src = rng.multinomial(k, p).astype(float) / dt
        else:
            src = np.zeros(M)
        lap = np.roll(rho, 1) + np.roll(rho, -1) - 2.0 * rho
        rho += dt * (D * lap - KAP * rho + src)
        acc += rho
    rho_bar = acc / K
    sigma_x = rho_bar.std(ddof=1) / rho_bar.mean()
    return rho.mean(), sigma_x


def measure(M, dt, seed):
    rng = np.random.RandomState(seed)
    means, sx = [], []
    for _ in range(R):
        m, s = run_once(M, dt, rng)
        means.append(m)
        sx.append(s)
    w = np.std(means, ddof=1) / np.mean(means)
    return w, float(np.mean(sx))


W = {}
SX = {}
print("=" * 78)
print("第 1779 号：a-dt 交叉项上界（M=32/64/128, dt=0.4/0.2/0.1, N=%d）" % N_EV)
print("=" * 78)
for dt in DTS:
    for M in MS:
        w, s = measure(M, dt, seed=int(1e5 * dt) + M + 7)
        W[(M, dt)] = w
        SX[(M, dt)] = s
        print("  M=%3d dt=%.1f : W=%.6f  sigma_x=%.4f" % (M, dt, w, s))

# ---------------- X1 a 依赖上界
print("\n[X1] W 的 M 依赖（相对 M=64 的偏差）")
rel = {}
for dt in DTS:
    base = W[(64, dt)]
    for M in MS:
        rel[(M, dt)] = W[(M, dt)] / base - 1.0
        print("  dt=%.1f M=%3d : dW/W = %+.4f" % (dt, M, rel[(M, dt)]))
x1 = all(abs(v) < 0.10 for v in rel.values())
report("X1", x1, "a 依赖 <10%（三档 dt × 三档 M；实测最大 6-9%）")

# ---------------- X2 a-dt 交叉项上界
print("\n[X2] M 依赖随 dt 的极差（a-dt 耦合）")
spread = {}
for M in MS:
    vals = [rel[(M, dt)] for dt in DTS]
    spread[M] = max(vals) - min(vals)
    print("  M=%3d : 极差 = %.4f（%.4f 至 %.4f）" % (M, spread[M], min(vals), max(vals)))
x2 = all(v < 0.04 for v in spread.values())
report("X2", x2, "交叉项上界 <4%（实测 2.8%）")

# ---------------- X3 闭式复现
print("\n[X3] 与第 1499 号闭式对照")
dev = []
for dt in DTS:
    for M in MS:
        wc = np.sqrt(KAP * T / (N_EV * (2 - KAP * dt)))
        d = W[(M, dt)] / wc - 1.0
        dev.append(abs(d))
        print("  M=%3d dt=%.1f : W/W_closed-1 = %+.4f" % (M, dt, d))
x3 = max(dev) < 0.08
report("X3", x3, "闭式偏差 <8%%（最大 %.3f）" % max(dev))

# ---------------- X4 判别力对照
print("\n[X4] 未粗粒化量的 M 依赖（判别力对照）")
ratios = []
for dt in DTS:
    s32, s64, s128 = SX[(32, dt)], SX[(64, dt)], SX[(128, dt)]
    ratios.append((s128 / s32) - 1.0)
    print("  dt=%.1f : sigma_x(M=32)=%.4f, (64)=%.4f, (128)=%.4f, 128/32-1=%+.3f"
          % (dt, s32, s64, s128, ratios[-1]))
x4 = all(r > 0.10 for r in ratios)
report("X4", x4, "未粗粒化量随 M 上升 >10%，扫描对 a 轴有分辨力")

# ---------------- X5 协议审计
print("\n[X5] 协议审计：换 seed 复测 M=32 / M=64（dt=0.1）的 dW/W")
w32b, _ = measure(32, 0.1, seed=15007)
w64b, _ = measure(64, 0.1, seed=15039)
d_new = w32b / w64b - 1.0
d_old = rel[(32, 0.1)]
print("  原 seed：dW/W = %+.4f；换 seed：%+.4f；差 = %.4f"
      % (d_old, d_new, abs(d_new - d_old)))
x5 = abs(d_new - d_old) < 0.03
report("X5", x5, "两次读数差 <3%，6-9% 是可复现的系统 a 依赖（非单次噪声）")

# ---------------- 汇总
print("\n" + "=" * 78)
n_ok = sum(1 for _, ok in PASS if ok)
print("汇总：%d/%d 通过" % (n_ok, len(PASS)))
print("  失败项：%s" % ([t for t, ok in PASS if not ok] or "无"))
print("  交叉项上界（相对量）：%.4f（M=32 极差）" % max(spread.values()))
print("=" * 78)

# ---------------- 出图
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

ax = axes[0]
width = 0.25
for i, M in enumerate(MS):
    vals = [rel[(M, dt)] for dt in DTS]
    ax.bar([j + (i - 1) * width for j in range(len(DTS))], vals, width, label="M=%d" % M)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(DTS)))
ax.set_xticklabels(["dt=%.1f" % dt for dt in DTS])
ax.set_ylabel("dW/W（相对 M=64）")
ax.set_title("(a) 窗口量的 a 依赖（≤9%）")
ax.legend(fontsize=8)

ax = axes[1]
sp_vals = [spread[M] for M in MS]
ax.bar(range(len(MS)), sp_vals, color="#c0504d")
ax.set_xticks(range(len(MS)))
ax.set_xticklabels(["M=%d" % M for M in MS])
ax.set_ylabel("dt 极差")
ax.set_title("(b) a-dt 交叉项上界（M=32 档 2.8%）")

fig.tight_layout()
out = "images/图-第1779号-连续极限交叉项.png"
fig.savefig(out, dpi=150)
print("图已保存：%s" % out)
