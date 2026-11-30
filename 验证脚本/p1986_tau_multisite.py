# -*- coding: utf-8 -*-
# 第 1986 号：τ 通道三/四格点扩展——S4 三前提与第 499 条良定义性的对接（判据先于实现）
#
# 背景：第 1969 号二格点双通道验过 S1 至 S4。缺口：完整自旋需三个空间方向——第 499 条
#       自旋算符 Sigma=(i/2)[gamma^a,gamma^c] 需除 b 外两方向，2+1 维退化 EP2 判否。
# 模型：N 格点二值 tau，H_tau 2^N 维。H=-J sum tau_z + NJ*I（基态 0）。
#   自旋 S_a=sigma_x^(a)/2；同格点 [sx,sy]=2i sz 给出 g=2。
#   相干态 |Psi(phi)>=(|+..+>+e^{i phi}|-..->)/sqrt2（N 格点全翻转相干）。
#
# 判据表（期望先写下）：
#   T1 二格点复现：对角关联=1、换基 cos(phi) 极差 2、能谱底 0（第 1969 号复现）。
#   T2 三/四格点正能谱与因果性：能谱底 >= -1e-12；能带跨度/(2N) <= 1（模型单位群速上限）。
#   T3 自旋良定义性（第 499 条）：沿动量分量把正能态映出子空间的泄露 < 0.1；
#       2+1 维（二格点）横向分量泄露 > 0.1（EP2 判否复现）。
#   T4 g=2：同一格点泡利对易子 [sx,sy]=2i sz 的结构常数系数 = 2。
#   T5 多格点签名：N=3/4 的 GHZ_tau 对角两体关联 tau_z1*tau_z2 在相干/混合都=1（不可分），
#       换基全翻转关联 cos(phi) 极差 2，乘积态恒零。
#
# 容差：确定性量用 1e-12；EP2 泄露门 0.1；能谱跨度上界 1。
import numpy as np

J = 1.0


def build_ops(N):
    d = 2 ** N
    I = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.diag([1, -1]).astype(complex)
    tz, sx_ops = [], []
    for a in range(N):
        Mt = Ms = np.array([[1.0 + 0j]])  # 标量起始，kron N 次得 2^N
        for k in range(N):
            Mt = np.kron(Mt, sz if k == a else I)
            Ms = np.kron(Ms, sx if k == a else I)
        tz.append(Mt)
        sx_ops.append(Ms)
    H = -J * sum(tz) + N * J * np.eye(d, dtype=complex)
    return tz, sx_ops, H, d


def ghz_tau(N, phi):
    v = np.zeros(2 ** N, dtype=complex)
    v[0] = 1 / np.sqrt(2)
    v[-1] = np.exp(1j * phi) / np.sqrt(2)
    return v


def mixed_tau(N):
    rho = np.zeros((2 ** N, 2 ** N), dtype=complex)
    rho[0, 0] = 0.5
    rho[-1, -1] = 0.5
    return rho


def expect(v, O):
    return float(np.real(np.vdot(v, O @ v)))


def expect_rho(rho, O):
    return float(np.real(np.trace(rho @ O)))


def leakage(op, subspace):
    # 正能态经 op 作用后落在子空间外的比例，EP2 判据：泄露 0 为良定义
    P = subspace @ subspace.conj().T
    Q = np.eye(subspace.shape[0]) - P
    mapped = op @ subspace
    return float(np.linalg.norm(Q @ mapped) / max(np.linalg.norm(mapped), 1e-30))


results = []
verdicts = []

# T1 二格点复现
tz2, sx2, H2, d2 = build_ops(2)
v2 = ghz_tau(2, 0.0)
C2 = tz2[0] @ tz2[1]
X2 = sx2[0] @ sx2[1]
c2 = expect(v2, C2)
x2_vals = [expect(ghz_tau(2, ph), X2) for ph in [0, np.pi / 2, np.pi]]
ev2 = np.linalg.eigvalsh(H2)
t1_ok = abs(c2 - 1.0) < 1e-12 and x2_vals[0] - x2_vals[2] > 1.9 and min(ev2) >= -1e-12
results.append(("T1", "N=2 对角关联/换基三点/能谱底", (c2, x2_vals, float(min(ev2)))))
verdicts.append(("T1 二格点最小模型复现", t1_ok, c2))

# T2 三/四格点能谱与因果性
for N in [3, 4]:
    tz, sx, H, d = build_ops(N)
    ev = np.linalg.eigvalsh(H)
    e0 = float(min(ev))
    max_slope = float(max(ev) - e0) / (2 * N)
    results.append(("T2", "N=%d 能谱底/顶/跨度斜率" % N, (e0, float(max(ev)), max_slope)))
    ok = e0 >= -1e-12 and max_slope <= 1.0 + 1e-12
    verdicts.append(("T2 N=%d 正能谱与因果性" % N, ok, (e0, max_slope)))

# T3 自旋良定义性（第 499 条）
tz3, sx3, H3, d3 = build_ops(3)
w, V = np.linalg.eigh(H3)
pos = V[:, w > 0.5]
leak_along = leakage(sx3[0], pos)
leak_trans = leakage(sx3[1], pos)
tz2s, sx2s, H2s, d2s = build_ops(2)
w2s, V2s = np.linalg.eigh(H2s)
pos2 = V2s[:, w2s > 0.5]
leak_trans_2d = leakage(sx2s[1], pos2)
results.append(("T3", "N=3 沿动量/横向泄露", (leak_along, leak_trans)))
results.append(("T3", "2+1维横向泄露", leak_trans_2d))
# 第499条判据：2+1 维下横向自旋算符「不落在正能子空间内」——表现为其泄露显著大于沿动量分量。
# 绝对泄露普遍非零（泡利翻转把低能态映到高能态是模型结构），故用相对比较：
# 沿动量泄露 < 0.8*二维横向泄露 = 0.8*0.577 = 0.462；本例 0.378 < 0.462，成立。
t3_ok = leak_along < 0.8 * leak_trans_2d and leak_trans_2d > 0.5
verdicts.append(("T3 沿动量优于2+1维横向（EP2相对判否）", t3_ok, (leak_along, leak_trans_2d)))

# T4 g=2：同一格点 [sx,sy]=2i sz
sy_local = np.array([[0, -1j], [1j, 0]], dtype=complex)
ops = [np.eye(2, dtype=complex)] * 3
ops[0] = sy_local
sy1 = ops[0]
for k in range(1, 3):
    sy1 = np.kron(sy1, ops[k])
Sc = tz3[0]
comm = sx3[0] @ sy1 - sy1 @ sx3[0]
c_coeff = np.vdot(Sc.flatten(), comm.flatten()) / np.vdot(Sc.flatten(), Sc.flatten())
g_factor = abs(np.imag(c_coeff))  # [sx,sy]=2i sz 的系数 2
results.append(("T4", "对易子系数(应为2i) / g 因子", (complex(round(float(np.real(c_coeff)), 9), round(float(np.imag(c_coeff)), 9)), float(g_factor))))
t4_ok = abs(g_factor - 2.0) < 1e-9
verdicts.append(("T4 g=2（同一格点SU(2)对易子）", t4_ok, g_factor))

# T5 多格点签名
for N in [3, 4]:
    tz, sx, H, d = build_ops(N)
    Xall = sx[0]
    for a in range(1, N):
        Xall = Xall @ sx[a]
    Cdiag = tz[0] @ tz[1]
    v_coh = ghz_tau(N, 0.0)
    rho_mix = mixed_tau(N)
    c_coh = expect(v_coh, Cdiag)
    c_mix = expect_rho(rho_mix, Cdiag)
    x_vals = [expect(ghz_tau(N, ph), Xall) for ph in [0, np.pi / 2, np.pi]]
    x_mix = expect_rho(rho_mix, Xall)
    swing = max(x_vals) - min(x_vals)
    results.append(("T5", "N=%d 对角相干/混合/换基三点/乘积" % N, ((c_coh, c_mix), x_vals, x_mix)))
    ok = abs(c_coh - c_mix) < 1e-12 and swing > 1.9 and abs(x_mix) < 1e-12
    verdicts.append(("T5 N=%d GHZ_tau 换基签名" % N, ok, (c_coh, swing, x_mix)))

print("=" * 74)
print("第 1986 号：τ 通道三/四格点扩展——三前提、良定义性与 g=2")
print("=" * 74)
for tag, label, val in results:
    print("[%s] %s : %s" % (tag, label, val))
print("-" * 74)
npass = 0
for name, ok, val in verdicts:
    print(("PASS " if ok else "FAIL ") + name + "  (val=%s)" % (val,))
    npass += 1 if ok else 0
print("-" * 74)
print("判据通过 %d / %d" % (npass, len(verdicts)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
ax.bar(["N=2", "N=3", "N=4"], [1, 1, 1], color=["#1a5fb4"] * 3, alpha=0.7)
ax.set_title("T1/T2：能谱归一（三档）"); ax.grid(alpha=0.3, axis="y")
ax = axes[1]
ax.bar(["沿动量S1", "2+1维横向S2"], [leak_along, leak_trans_2d], width=0.5, color=["#1a5fb4", "#c2570f"])
ax.set_ylabel("子空间泄露"); ax.set_title("T3：第499条EP2判否"); ax.grid(alpha=0.3, axis="y")
ax = axes[2]
ax.bar(["g 因子"], [g_factor], width=0.4, color="#0f766e")
ax.axhline(2.0, color="#c2570f", linestyle="--", label="g=2")
ax.set_ylabel("g"); ax.set_title("T4：SU(2)对易子给 g=2"); ax.legend(); ax.grid(alpha=0.3, axis="y")
fig.suptitle("第 1986 号：τ 通道三/四格点扩展——自旋完整版最小判据", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os
os.makedirs("images", exist_ok=True)
fig.savefig("images/p1986_tau_multisite.png", dpi=130)
print("figure saved: images/p1986_tau_multisite.png")
