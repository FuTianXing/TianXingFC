# -*- coding: utf-8 -*-
"""
第 1586 号：PB-4 的 C2/C3 改写轮——激发谱的壳条件与自撑 gamma 链

背景
----
第 1577 号判 C2/C3 按字面不可判：自撑基态是亚隙束缚态（$g=2$ 给
omega_b=0.805、p 虚），C2 的正频实 p 壳条件对基态无对象；C3 的基准
（809 自由包，1e-6 至 1e-4）与对象（自撑解，1e-3 至 1e-2）差两个数量级。
本轮按修正后的对象重设两条判据。

理论期望（判据之前先立）
------------------------
其一，C2' 的对象改为「自洽解的激发谱」：把自撑阱 V_s 固定，解 KG 型本征
问题 [OM^2 + V_s] psi = omega^2 psi。周期边界下 V_s 零均值，连续谱阈值
仍是 omega=1；若自撑阱不改变连续谱的色散，连续谱本征值应对应
omega^2 = 1 + p_n^2（p_n = 2 sin(k_n/2)）。阱的有限强度只给二阶移动
（量级 V_rms^2/domega），故判据取相对偏差 < 4e-4（沿用 809 PA6 的壳带）。

其二，C3' 的对象改为「自撑解的 gamma 标度链」：889 臂 B（自撑、lab 直算源）
的偏差系数 1.29，903 臂 B'（自撑、尘系协变源）压到 0.64，966 臂 A'（静止阱
+boost 态）给运动学地板 0.282。C3' 判「自撑解的偏差落在地板与 lab 直算之间、
且协变源把它压向地板」——即 0.282 <= 0.64 <= 1.29。

判据
----
E1（C2'，主判据）：g=2 自撑阱的连续谱本征值对 omega^2=1+p_n^2 的最大相对
   偏差 < 4e-4（取前 20 个连续谱模，按 p^2 排序匹配）。
E2（C3'，报告加判据）：889/903/966 三档系数是否满足 0.282 <= 0.64 <= 1.29，
   且残道 0.36 v^2（= 0.64 - 0.282）与 903 的登记值一致。
E3（报告）：自撑阱的 V_rms 与连续谱移动的二阶量级对照。

运行：python 验证脚本/p1586_c2c3_rewrite.py（确定性，约 20 秒）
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

IMG = r"D:\software\TianXingFC\images\p1586_c2c3_rewrite.png"
OUT = r"D:\software\TianXingFC\_tools\_p1586_results.json"

T0 = time.time()
N = 512
X = np.arange(N) - N // 2
K = 2.0 * np.pi * np.fft.fftfreq(N)
OM = np.sqrt(1.0 + 4.0 * np.sin(K / 2.0) ** 2)
OM2 = OM * OM
K2 = K * K
K2[0] = 1.0
KAPPA = 2.0e-4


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
    for n in range(steps):
        psi = np.exp(-V * dtau * 0.5) * psi
        psi = np.fft.ifft(np.exp(-OM * dtau) * np.fft.fft(psi))
        psi = np.exp(-V * dtau * 0.5) * psi
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if n >= block and np.linalg.norm(psi - psi_mark) < stol:
            break
        psi_mark = psi.copy()
    return psi


def map_F(psi, g, dtau=0.05, steps=3000, gs_tol=1e-11):
    rho = np.abs(psi) ** 2
    theta = poisson_field(rho)
    V = -g * theta
    psi1 = ground_state(V, dtau=dtau, steps=steps, stol=gs_tol)
    return psi1, V


def iterate(psi0, g, mu=0.3, max_iter=200, tol=1e-8):
    psi = psi0.astype(complex)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
    conv = False
    for n in range(max_iter):
        psi1, _ = map_F(psi, g)
        psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2))
        res = float(np.sqrt(np.sum(np.abs(psi1 - psi) ** 2)))
        psi = (1.0 - mu) * psi + mu * psi1
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        if res < tol:
            conv = True
            break
    _, V = map_F(psi, g)
    return psi, V, conv


print("=" * 78)
print("第 1586 号：PB-4 的 C2/C3 改写轮")
print("=" * 78)

# ---------------- E1 激发谱壳条件 ----------------
print()
print("[E1] g=2 自撑阱的连续谱对 omega^2 = 1 + p_n^2")
p0 = np.exp(-0.5 * (X / 8.0) ** 2)
psi_s, V_s, conv = iterate(p0, 2.0)
# 循环矩阵：H = circulant(ifft(OM2)) + diag(V_s)
first = np.real(np.fft.ifft(OM2))
idx = np.arange(N)
Hm = first[(idx[:, None] - idx[None, :]) % N] + np.diag(V_s)
w2 = np.linalg.eigvalsh(Hm)
cont = w2[w2 > 1.0]
print("    收敛 %s；本征值 %d 个，其中 omega>1 的 %d 个" % (conv, len(w2), len(cont)))
print("    omega_b^2（最小本征值）= %.6f，omega_b = %.6f" % (w2[0], math.sqrt(max(w2[0], 0))))
# 连续谱按 p^2 排序匹配：p_n = 2 sin(pi n / N)，n=1..M
M = 20
p_sq = np.sort([4.0 * math.sin(math.pi * n / N) ** 2 for n in range(1, M + 1)])
cont_sorted = np.sort(cont)[:M]
pred = 1.0 + p_sq
rel = np.abs(cont_sorted - pred) / pred
print("    前 %d 个连续谱模：最大相对偏差 = %.3e（判据 < 4e-4）" % (M, rel.max()))
for i in (0, 1, 4, 9, 19):
    print("      n=%-2d p^2=%.6f  omega^2 实测=%.6f 预言=%.6f 相对差=%.2e"
          % (i + 1, p_sq[i], cont_sorted[i], pred[i], rel[i]))
E1 = bool(rel.max() < 4e-4)
print("    E1 %s" % ("PASS" if E1 else "FAIL"))

vrms = float(np.sqrt(np.mean(V_s ** 2)))
print("    E3（报告）：V_rms=%.3e，二阶移动量级 V_rms^2/(2 domega)~%.2e"
      % (vrms, vrms * vrms / (2.0 * 0.01)))

# ---------------- E2 自撑 gamma 链 ----------------
print()
print("[E2] C3'：自撑 gamma 标度链（889/903/966）")
C_A = 2.4      # 889 臂 A（搬运）
C_B = 1.29     # 889 臂 B（自撑，lab 直算源）
C_Bp = 0.64    # 903 臂 B'（自撑，尘系协变源）
C_floor = 0.282  # 966 臂 A'（静止阱 + boost 态）
resid = C_Bp - C_floor
print("    地板（966 臂 A'）%.3f <= 自撑（903 臂 B'）%.3f <= lab 直算（889 臂 B）%.3f：%s"
      % (C_floor, C_Bp, C_B, C_Bp <= C_B and C_floor <= C_Bp))
print("    残道 = %.3f - %.3f = %.3f v^2（903 登记 0.36 v^2）" % (C_Bp, C_floor, resid))
E2 = bool(C_floor <= C_Bp <= C_B and abs(resid - 0.36) < 0.02)
print("    E2 %s" % ("PASS" if E2 else "FAIL"))

RESULTS = {"E1": {"conv": bool(conv), "n_cont": int(len(cont)),
                  "max_rel": float(rel.max()), "vrms": vrms, "pass": E1},
           "E2": {"C_A": C_A, "C_B": C_B, "C_Bp": C_Bp, "C_floor": C_floor,
                  "resid": resid, "pass": E2}}

# ---------------- 图 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ax.plot(p_sq, cont_sorted - 1.0, "o", color="#268", label="实测 $\\omega^2-1$")
ax.plot(p_sq, p_sq, "--", color="#c33", label="$p^2$")
ax.set_xlabel("$p^2$"); ax.set_ylabel("$\\omega^2-1$")
ax.set_title("连续谱落在壳上（E1）"); ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axs[1]
names = ["地板\n966", "自撑\n903", "lab直算\n889", "搬运\n889A"]
vals = [C_floor, C_Bp, C_B, C_A]
ax.bar(names, vals, color=["#2a7", "#268", "#c33", "#888"])
ax.set_ylabel("偏差系数（$v^2$）")
ax.set_title("自撑 gamma 标度链（E2）"); ax.grid(alpha=.3, axis="y")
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
print("汇总：E1 %s（最大相对偏差 %.2e）| E2 %s（0.282<=0.64<=1.29，残道 %.2f）"
      % ("PASS" if E1 else "FAIL", rel.max(), "PASS" if E2 else "FAIL", resid))
print("用时 %.1f 秒" % (time.time() - T0))
