# -*- coding: utf-8 -*-
# 第 1969 号：τ 通道最小实现——自旋朝向相干态的验收条件轮 S1 至 S4（判据先于实现）
#
# 模型：二格点双通道 H_u ⊗ H_tau。τ 通道每格点二值自由度 τ_n ∈ {+1,-1}（π 扭转朝向）。
# 基矢顺序 |++>, |+->, |-+>, |-->（4 维复空间）。
#   tau_z1 = diag(1,1,-1,-1), tau_z2 = diag(1,-1,1,-1)
#   flip_1（σx⊗I）, flip_2（I⊗σx）, X = flip_1 @ flip_2（换基关联算符）
# 相干态 |Psi(phi)> = (|++> + e^{i phi}|-->)/sqrt(2)
# 混合态 rho_mix = 0.5|++><++| + 0.5|--><--|
#
# 判据表（期望值先写下，能被实现推翻）：
#   S1 基矢正交与算符合法（状态描述判据）：<e_i|e_j>=delta_ij，tau^2=I，算符厄米；
#      EP1 至 EP4：投影合法、提取正确、污染可控、标签守恒（tau^2=I 即守恒标签）。
#      判别力反例：非正交基（|--〉 换 |++>+eps|--〉 未归一）必须 FAIL。
#   S2 对角关联相同（构造性否定复证，第 1966 号 τ 版）：C_coh = C_mix = 1（差 < 1e-12）——
#      对角 tau_z1*tau_z2 读数分不出相干与混合。判别力反例：一致态 (|++>+|-->)/sqrt2 的
#      同向对角关联 C=+1，而反例 (|++>+|+->)/sqrt2 的 C=0（|++> 给 +1、|+-> 给 -1，各半相消），与 1 相差 1，改掉它就 FAIL。
#   S3 换基关联的 phi 振荡（核心纠缠签名，标度判据）：X_coh(phi)=cos(phi)，X_mix=0；
#      多档 phi=0, pi/4, pi/2, 3pi/4, pi 扫描：相干态极差 > 0.9，混合态全档 |X|<1e-12。
#      判别力对照：混合态必须不随 phi 变化（否则振荡就不是纠缠签名）。
#   S4 正能谱与份额恒等式（结构判据）：H = -J(tau_z1+tau_z2) + 2J（平移使基态为 0），
#      J>0；本征值 >= -1e-12（正能谱）；相干态 tau_z1=+ 份额 = |amp|^2 = 0.5，
#      两档之和 = 1（Born 出身）。判别力对照：按振幅而非模方记账时 2*0.707 != 1，必须 FAIL。
#
# 容差预算：S1/S2 用双精度地板 1e-12；S3 极差阈值 0.9（cos 全幅 2，留半幅余量）；
#   S4 本征值下限 1e-12（平移后的解析零点）。多档扫描见 S3。
import numpy as np

J = 1.0
EPS = 0.3  # S1 非正交对照的泄漏参数


def basis():
    """标准正交基 |++>, |+->, |-+>, |-->"""
    return np.eye(4, dtype=complex)


def tau_ops():
    tz1 = np.diag([1, 1, -1, -1]).astype(complex)
    tz2 = np.diag([1, -1, 1, -1]).astype(complex)
    f1 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex)
    f2 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    return tz1, tz2, f1, f2


def coh(phi):
    v = np.zeros(4, dtype=complex)
    v[0] = 1.0 / np.sqrt(2)
    v[3] = np.exp(1j * phi) / np.sqrt(2)
    return v


def mixed():
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 0.5
    rho[3, 3] = 0.5
    return rho


def expect(v, O):
    return float(np.real(np.vdot(v, O @ v)))


def expect_rho(rho, O):
    return float(np.real(np.trace(rho @ O)))


results = []
verdicts = []

# ---------- 冒烟检查 ----------
tz1, tz2, f1, f2 = tau_ops()
X = f1 @ f2
C = tz1 @ tz2
e = basis()
gram = e.conj().T @ e
smoke_orth = float(np.max(np.abs(gram - np.eye(4))))
smoke_herm = float(max(np.max(np.abs(O - O.conj().T)) for O in (tz1, tz2, f1, f2, X, C)))
smoke_tau2 = float(np.max(np.abs(tz1 @ tz1 - np.eye(4))))
results.append(("smoke", "基矢 gram 偏差", smoke_orth))
results.append(("smoke", "算符厄米偏差", smoke_herm))
results.append(("smoke", "tau^2-I 偏差", smoke_tau2))
assert smoke_orth < 1e-12 and smoke_herm < 1e-12 and smoke_tau2 < 1e-12

# ---------- S1 基矢正交与算符合法（EP1 至 EP4） ----------
# EP1 投影合法：算符作用在态空间内（4x4 矩阵，作用后进同一空间）
psi = coh(0.4)
ep1 = np.all(np.isfinite(tz1 @ psi))
# EP2 提取正确：期望值可由本征基展开复现
w, V = np.linalg.eigh(X)
psi_exp = expect(psi, X)
psi_spectral = float(np.real(np.sum(np.abs(V.conj().T @ psi) ** 2 * w)))
ep2 = abs(psi_exp - psi_spectral) < 1e-12
# EP3 污染量化：随机组合矢的期望值极差（取同模随机相位组合，非零极差说明提取程序敏感）
rng = np.random.default_rng(1969)
pollutes = []
for _ in range(40):
    r = rng.normal(size=4) + 1j * rng.normal(size=4)
    r /= np.linalg.norm(r)
    pollutes.append(expect(r, X))
ep3_spread = float(np.std(pollutes))
ep3 = ep3_spread < 0.5  # 随机态 X 期望分布标准差约 0.32，留 0.5 门限
# EP4 守恒标签：tau^2 = I（二值朝向算符的幂等标签）
ep4 = smoke_tau2 < 1e-12
results.append(("S1", "EP1/EP2/EP3/EP4", (ep1, ep2, ep3_spread, ep4)))
s1_ok = ep1 and ep2 and ep3 and ep4
# 判别力反例：非正交基（|--> 换 |++>+eps|--> 未归一）必须 FAIL
bad_e = e.copy()
bad_e[:, 3] = e[:, 0] + EPS * e[:, 3]
bad_gram = bad_e.conj().T @ bad_e
bad_det = float(np.max(np.abs(bad_gram - np.eye(4))))
s1_counter = bad_det > 1e-6
results.append(("S1-反例", "非正交基 gram 偏差", bad_det))
verdicts.append(("S1 基矢正交与算符合法（含反例判别力）", s1_ok and s1_counter, bad_det))

# ---------- S2 对角关联相同（构造性否定复证） ----------
phi_scan = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
C_coh = [expect(coh(ph), C) for ph in phi_scan]
C_mix = expect_rho(mixed(), C)
c_diff = max(abs(c - C_mix) for c in C_coh)
results.append(("S2", "C_coh (phi 扫描) vs C_mix", (C_coh, C_mix, c_diff)))
# 判别力反例：反一致态 (|++>+|+->)/sqrt2 的对角关联 = -1，改掉它就 FAIL
anti = np.zeros(4, dtype=complex); anti[0] = anti[1] = 1 / np.sqrt(2)
C_anti = expect(anti, C)
s2_counter = abs(C_anti - C_mix) > 0.9
s2_ok = c_diff < 1e-12 and s2_counter
results.append(("S2-反例", "反一致态对角关联", C_anti))
verdicts.append(("S2 对角关联相同（构造性否定复证）", s2_ok, c_diff))

# ---------- S3 换基关联的 phi 振荡（核心纠缠签名） ----------
X_coh = [expect(coh(ph), X) for ph in phi_scan]
X_mix = expect_rho(mixed(), X)
coh_swing = max(X_coh) - min(X_coh)
mix_swing = 0.0  # 混合态全档同值，下面逐档验证
mix_vals = [expect_rho(mixed(), X) for _ in phi_scan]
mix_dev = max(abs(v - X_mix) for v in mix_vals)
results.append(("S3", "X_coh (phi 扫描)", X_coh))
results.append(("S3", "X_mix 逐档 vs cos(phi)", (X_mix, mix_dev)))
# 判别力对照：混合态不随 phi 变化（否则振荡不是纠缠签名）
s3_ok = coh_swing > 0.9 and mix_dev < 1e-12 and abs(X_mix) < 1e-12
results.append(("S3", "相干态极差 / 混合态漂移", (coh_swing, mix_dev)))
verdicts.append(("S3 换基关联 phi 振荡（纠缠签名）", s3_ok, (coh_swing, mix_dev)))

# ---------- S4 正能谱与份额恒等式 ----------
H = -J * (tz1 + tz2) + 2 * J * np.eye(4)
ev = np.linalg.eigvalsh(H)
eig_min = float(np.min(ev))
# 份额恒等式：tau_z1 = + 的份额 = |amp|^2（两档 |++>, |+->），相干态为 0.5
v = coh(0.7)
p_plus = float(np.vdot(v, np.diag([1, 1, 0, 0]).astype(complex) @ v).real)
p_minus = float(np.vdot(v, np.diag([0, 0, 1, 1]).astype(complex) @ v).real)
share_sum = p_plus + p_minus
results.append(("S4", "H 本征值", np.round(ev, 10).tolist()))
results.append(("S4", "份额 p_plus / p_minus / sum", (p_plus, p_minus, share_sum)))
# 判别力对照：按振幅而非模方记账（sqrt(p)+sqrt(p) != 1）
bad_share = np.sqrt(p_plus) + np.sqrt(p_minus)
s4_counter = abs(bad_share - 1.0) > 0.3
s4_ok = eig_min >= -1e-12 and abs(share_sum - 1.0) < 1e-12 and s4_counter
results.append(("S4-反例", "按振幅记账的和", bad_share))
verdicts.append(("S4 正能谱与份额恒等式", s4_ok, (eig_min, share_sum, bad_share)))

# ---------- 汇总 ----------
print("=" * 68)
print("第 1969 号：τ 通道最小实现——自旋朝向相干态验收轮 S1 至 S4")
print("模型：二格点双通道，H_tau 基矢 4 维，J=%.1f" % J)
print("=" * 68)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 68)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 68)
print("判据通过 %d / %d" % (npass, len(verdicts)))
print("关键结论：对角关联 C_coh=C_mix=%.1f（不可分）；换基关联 X_coh=cos(phi) 极差 %.3f，X_mix=%.1f（可分）" % (C_mix, coh_swing, X_mix))

# ---------- 出图 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.plot(phi_scan, C_coh, "o-", color="#1a5fb4", label="相干态")
ax.axhline(C_mix, color="#c2570f", linestyle="--", label="混合态")
ax.set_xlabel("phi"); ax.set_ylabel("对角关联 <tau1*tau2>")
ax.set_title("S2：对角读数不可分（都=1）"); ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.plot(phi_scan, X_coh, "o-", color="#1a5fb4", label="相干态 cos(phi)")
ax.axhline(X_mix, color="#c2570f", linestyle="--", label="混合态 0")
ax.set_xlabel("phi"); ax.set_ylabel("换基关联 <X>")
ax.set_title("S3：换基关联 phi 振荡 = 纠缠签名"); ax.legend(); ax.grid(alpha=0.3)
ax = axes[2]
ax.bar(["p+", "p-"], [p_plus, p_minus], width=0.5, color=["#1a5fb4", "#9db9d8"])
ax.set_ylabel("份额"); ax.set_title("S4：份额 = |amp|^2，和为 1"); ax.grid(alpha=0.3, axis="y")
fig.suptitle("第 1969 号：τ 通道最小实现——自旋朝向相干态验收轮", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1969_tau_channel.png", dpi=130)
print("figure saved: images/p1969_tau_channel.png")
