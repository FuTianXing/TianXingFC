# -*- coding: utf-8 -*-
"""判据第 2178 号：狄拉克方程的实空间完整写法——块化、相位约定与连续极限。

对象：三维交错算符 D_stag = D1 + P1 D2 + P1 P2 D3 在 2x2 粗格胞上的实空间块化。
判据（先立期望）：
  E0 实空间块算符 D_blk 与格点直接作用逐位一致（N=6,8,10，机精度）。
  E1 粗格动量符号 S(k) 与块算符的局部 DFT 一致，且 d_j^± = i e^{±i k_j} sin k_j。
  E2 折叠变换 W(k) 酉，且 W(k) S(k) W(k)^dagger = M(k) = i sum sin k_j G_j。
  E3 G_j^2=I、两两反对易，M(k)^2 = -(sum sin^2 k_j) I。
  E4 块算符谱等于 ±sqrt(sum sin^2 k_j)（各二重）；小动量相对误差 O(k^2)、轴方向系数 1/3。
  E5 第四枚 beta=sigma_2⊗sigma_1 与三枚反对易；gamma^0=beta、gamma^j=beta G_j 给度规 (+,-,-,-)。
  E6 H = G_j sin k_j + m beta 的谱平方 = sum sin^2 k_j + m^2；协变矩阵奇异值零；小动量 O(k^2)。
  E7 反例：去相位、错相位、朴素导数均使折叠形式失败（残差 > 10^-2）。
  E8 狄拉克点计数：全布里渊区 8 点；折叠粗格 2 个不等价零点（k3=0,pi），近点斜率 1。
  E9 输入边界与鲁棒性：换 beta 族成员谱不变；缺第四枚仅三枚生成元给 Cl(3)（加 i 一枚为 2+1 号差）。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\software\TianXingFC"
OUT_FIG = os.path.join(ROOT, "验证脚本", "images", "p2178_dirac_realspace.png")
COPY_FIG = os.path.join(ROOT, "images", "p2178_dirac_realspace.png")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_p2178_results.json")
SEED = 2178
TOL = 1e-12
rng = np.random.default_rng(SEED)

# 泡利矩阵与固定生成元（张量因子次序：先方向 2 的褶皱，后方向 1 的褶皱，同第 636 号）
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
G1 = np.kron(I2, Z)
G2 = np.kron(Z, X)
G3 = np.kron(X, X)
GS = [G1, G2, G3]
BETA = np.kron(Y, X)


def shift1d(n):
    S = np.zeros((n, n))
    for i in range(n):
        S[i, (i + 1) % n] = 1.0
    return S


def d3_axis(x, axis):
    return 0.5 * (np.roll(x, -1, axis=axis) - np.roll(x, 1, axis=axis))


def staggered_action(psi, N):
    """直接作用：psi 形状 (N,N,N)，索引 (n1,n2,n3)。"""
    n1 = np.arange(N)[:, None, None]
    n2 = np.arange(N)[None, :, None]
    P1 = (-1.0) ** n1
    P12 = (-1.0) ** (n1 + n2)
    D1 = d3_axis(psi, 0)
    D2 = d3_axis(psi, 1)
    D3 = d3_axis(psi, 2)
    return D1 + P1 * D2 + P12 * D3


def psi_to_phi(psi, N):
    """四分量粗格场，分量次序 s=s1*2+s2: 0=00,1=01,2=10,3=11；形状 (H,H,N,4)。"""
    H = N // 2
    Phi = np.zeros((H, H, N, 4), dtype=complex)
    Phi[..., 0] = psi[0::2, 0::2, :]
    Phi[..., 1] = psi[0::2, 1::2, :]
    Phi[..., 2] = psi[1::2, 0::2, :]
    Phi[..., 3] = psi[1::2, 1::2, :]
    return Phi


def phi_to_psi(Phi, N):
    H = N // 2
    psi = np.zeros((N, N, N), dtype=complex)
    psi[0::2, 0::2, :] = Phi[..., 0]
    psi[0::2, 1::2, :] = Phi[..., 1]
    psi[1::2, 0::2, :] = Phi[..., 2]
    psi[1::2, 1::2, :] = Phi[..., 3]
    return psi


def d1m(x):
    return 0.5 * (x - np.roll(x, 1, axis=0))


def d1p(x):
    return 0.5 * (np.roll(x, -1, axis=0) - x)


def d2m(x):
    return 0.5 * (x - np.roll(x, 1, axis=1))


def d2p(x):
    return 0.5 * (np.roll(x, -1, axis=1) - x)


def apply_Dblk(Phi):
    """实空间块算符作用，Phi 形状 (H,H,N,4)。"""
    out = np.zeros_like(Phi, dtype=complex)
    p12 = np.array([1.0, -1.0, -1.0, 1.0])
    for s in range(4):
        out[..., s] += p12[s] * d3_axis(Phi[..., s], 2)
    # 方向 1
    out[..., 0] += d1m(Phi[..., 2])
    out[..., 1] += d1m(Phi[..., 3])
    out[..., 2] += d1p(Phi[..., 0])
    out[..., 3] += d1p(Phi[..., 1])
    # 方向 2 带 P1 符号
    out[..., 0] += d2m(Phi[..., 1])
    out[..., 1] += d2p(Phi[..., 0])
    out[..., 2] += -d2m(Phi[..., 3])
    out[..., 3] += -d2p(Phi[..., 2])
    return out


def dense_Dblk(N):
    H = N // 2
    dim = 4 * H * H * N
    Big = np.zeros((dim, dim), dtype=complex)
    for j in range(dim):
        Phi = np.zeros((H, H, N, 4), dtype=complex)
        Phi.reshape(-1)[j] = 1.0
        Big[:, j] = apply_Dblk(Phi).reshape(-1)
    return Big


def symbol_S(k1, k2, k3):
    """四分量实空间块算符在偶点晶胞原点约定的符号（parity-site 基）。"""
    q1, q2 = 2.0 * k1, 2.0 * k2
    dm1 = 0.5 * (1.0 - np.exp(-1j * q1))
    dp1 = 0.5 * (np.exp(1j * q1) - 1.0)
    dm2 = 0.5 * (1.0 - np.exp(-1j * q2))
    dp2 = 0.5 * (np.exp(1j * q2) - 1.0)
    d3v = 0.5 * (np.exp(1j * k3) - np.exp(-1j * k3))
    S = np.zeros((4, 4), dtype=complex)
    S[0, 0] = d3v; S[1, 1] = -d3v; S[2, 2] = -d3v; S[3, 3] = d3v
    S[0, 1] = dm2; S[1, 0] = dp2
    S[2, 3] = -dm2; S[3, 2] = -dp2
    S[0, 2] = dm1; S[2, 0] = dp1
    S[1, 3] = dm1; S[3, 1] = dp1
    return S


def Wmat(k1, k2):
    """折叠变换 W_{d,s} = 1/2 (-1)^{d1 s1 + d2 s2} e^{-i(k1 s1 + k2 s2)}，d 次序 (d2,d1)。"""
    W = np.zeros((4, 4), dtype=complex)
    for d2 in range(2):
        for d1 in range(2):
            row = d2 * 2 + d1
            for s1 in range(2):
                for s2 in range(2):
                    col = s1 * 2 + s2
                    W[row, col] = 0.5 * ((-1.0) ** (d1 * s1 + d2 * s2)) * np.exp(
                        -1j * (k1 * s1 + k2 * s2))
    return W


def W_hadamard():
    H = np.zeros((4, 4), dtype=complex)
    for d2 in range(2):
        for d1 in range(2):
            row = d2 * 2 + d1
            for s1 in range(2):
                for s2 in range(2):
                    col = s1 * 2 + s2
                    H[row, col] = 0.5 * ((-1.0) ** (d1 * s1 + d2 * s2))
    return H


def symbol_M(k1, k2, k3):
    return 1j * (np.sin(k1) * G1 + np.sin(k2) * G2 + np.sin(k3) * G3)


def eig4(M):
    return np.linalg.eigvalsh((M + M.conj().T) / 2.0)


res = {}

# ---------------- E0 实空间块化恒等 ----------------
e0_devs = {}
for N in [6, 8, 10]:
    H = N // 2
    psi = rng.standard_normal((N, N, N)) + 1j * rng.standard_normal((N, N, N))
    Phi = psi_to_phi(psi, N)
    back = phi_to_psi(apply_Dblk(Phi), N)
    direct = staggered_action(psi, N)
    e0_devs[str(N)] = float(np.abs(back - direct).max())
e0_max = max(e0_devs.values())
e0_pass = e0_max < TOL
res["E0"] = {"dev_by_N": e0_devs, "max": e0_max, "pass": bool(e0_pass)}

# ---------------- E1 局部粗格符号 ----------------
N = 8
H = N // 2
psi = rng.standard_normal((N, N, N)) + 1j * rng.standard_normal((N, N, N))
Phi = psi_to_phi(psi, N)
F = np.fft.fftn(Phi, axes=(0, 1, 2))
Fd = np.fft.fftn(apply_Dblk(Phi), axes=(0, 1, 2))
dev_local = 0.0
dev_phase = 0.0
for a in range(H):
    k1 = 2.0 * np.pi * a / N
    for b in range(H):
        k2 = 2.0 * np.pi * b / N
        for c in range(N):
            k3 = 2.0 * np.pi * c / N
            S = symbol_S(k1, k2, k3)
            tgt = Fd[a, b, c, :]
            pred = S @ F[a, b, c, :]
            dev_local = max(dev_local, float(np.abs(pred - tgt).max()))
            # 显式相位式
            q1 = 2.0 * k1
            q2 = 2.0 * k2
            ph = [abs(0.5 * (1 - np.exp(-1j * q1)) - 1j * np.exp(-1j * k1) * np.sin(k1)),
                  abs(0.5 * (np.exp(1j * q1) - 1) - 1j * np.exp(1j * k1) * np.sin(k1)),
                  abs(0.5 * (1 - np.exp(-1j * q2)) - 1j * np.exp(-1j * k2) * np.sin(k2)),
                  abs(0.5 * (np.exp(1j * q2) - 1) - 1j * np.exp(1j * k2) * np.sin(k2))]
            dev_phase = max(dev_phase, max(ph))
e1_pass = (dev_local < TOL) and (dev_phase < TOL)
res["E1"] = {"local_symbol_dev": dev_local, "phase_expr_dev": dev_phase, "pass": bool(e1_pass)}

# ---------------- E2 折叠变换 W(k) ----------------
dev_unit = 0.0
dev_fold = 0.0
for a in range(H):
    k1 = 2.0 * np.pi * a / N
    for b in range(H):
        k2 = 2.0 * np.pi * b / N
        for c in range(N):
            k3 = 2.0 * np.pi * c / N
            W = Wmat(k1, k2)
            dev_unit = max(dev_unit, float(np.abs(W.conj().T @ W - np.eye(4)).max()))
            S = symbol_S(k1, k2, k3)
            M = symbol_M(k1, k2, k3)
            dev_fold = max(dev_fold, float(np.abs(W @ S @ W.conj().T - M).max()))
e2_pass = (dev_unit < TOL) and (dev_fold < TOL)
res["E2"] = {"unitarity_dev": dev_unit, "fold_dev": dev_fold, "pass": bool(e2_pass)}

# ---------------- E3 生成元代数与常值平方 ----------------
dev_gi2 = max(float(np.abs(G @ G - np.eye(4)).max()) for G in GS)
dev_anticomm = 0.0
for i in range(3):
    for j in range(i + 1, 3):
        dev_anticomm = max(dev_anticomm, float(np.abs(GS[i] @ GS[j] + GS[j] @ GS[i]).max()))
dev_M2 = 0.0
for a in range(H):
    k1 = 2.0 * np.pi * a / N
    for b in range(H):
        k2 = 2.0 * np.pi * b / N
        for c in range(N):
            k3 = 2.0 * np.pi * c / N
            M = symbol_M(k1, k2, k3)
            dev_M2 = max(dev_M2, float(np.abs(M @ M + (np.sin(k1) ** 2 + np.sin(k2) ** 2 + np.sin(k3) ** 2) * np.eye(4)).max()))
e3_pass = max(dev_gi2, dev_anticomm, dev_M2) < TOL
res["E3"] = {"Gi2_dev": dev_gi2, "anticomm_dev": dev_anticomm, "M2_dev": dev_M2, "pass": bool(e3_pass)}

# ---------------- E4 谱、连续极限 ----------------
N6 = 6
H6 = N6 // 2
Big6 = dense_Dblk(N6)
Hmat = -1j * Big6
herm_dev = float(np.abs(Hmat - Hmat.conj().T).max())
ev = np.sort(np.linalg.eigvalsh(Hmat))
ana = []
for a in range(H6):
    k1 = 2.0 * np.pi * a / N6
    for b in range(H6):
        k2 = 2.0 * np.pi * b / N6
        for c in range(N6):
            k3 = 2.0 * np.pi * c / N6
            E = np.sqrt(np.sin(k1) ** 2 + np.sin(k2) ** 2 + np.sin(k3) ** 2)
            ana.extend([-E, -E, E, E])
ana = np.sort(np.array(ana))
spec_dev = float(np.abs(ev - ana).max())
ts = np.array([0.005, 0.01, 0.02, 0.03, 0.04, 0.05])
R = np.abs(np.sin(ts) ** 2 - ts ** 2) / ts ** 2
coeffs = R / ts ** 2
slope = float(np.polyfit(np.log(ts), np.log(R), 1)[0])
coeff_dev = float(np.max(np.abs(coeffs - 1.0 / 3.0)))
e4_pass = (herm_dev < TOL) and (spec_dev < TOL) and (abs(slope - 2.0) < 0.05) and (coeff_dev < 5e-3)
res["E4"] = {"herm_dev": herm_dev, "spectrum_dev": spec_dev, "slope": slope,
             "coeff_dev_from_one_third": coeff_dev, "min_coeff": float(coeffs.min()),
             "max_coeff": float(coeffs.max()), "pass": bool(e4_pass)}

# ---------------- E5 第四枚与 3+1 克利福德 ----------------
dev_beta2 = float(np.abs(BETA @ BETA - np.eye(4)).max())
dev_beta_anticomm = max(float(np.abs(BETA @ G + G @ BETA).max()) for G in GS)
dev_beta_herm = float(np.abs(BETA - BETA.conj().T).max())
euclid = [BETA, G1, G2, G3]
dev_cl4 = 0.0
for i in range(4):
    dev_cl4 = max(dev_cl4, float(np.abs(euclid[i] @ euclid[i] - np.eye(4)).max()))
    for j in range(i + 1, 4):
        dev_cl4 = max(dev_cl4, float(np.abs(euclid[i] @ euclid[j] + euclid[j] @ euclid[i]).max()))
g0 = BETA
gammas = [g0] + [g0 @ G for G in GS]
eta = np.diag([1.0, -1.0, -1.0, -1.0])
dev_metric = 0.0
for mu in range(4):
    for nu in range(4):
        tgt = 2.0 * eta[mu, nu] * np.eye(4)
        dev_metric = max(dev_metric, float(np.abs(gammas[mu] @ gammas[nu] + gammas[nu] @ gammas[mu] - tgt).max()))
# 四枚欧氏生成元中恰给一枚乘 i（代表：第一枚）后的负平方枚数
sq_neg = sum(1 for A in [1j * euclid[0], euclid[1], euclid[2], euclid[3]]
             if np.allclose(A @ A, -np.eye(4)))
e5_pass = max(dev_beta2, dev_beta_anticomm, dev_beta_herm, dev_cl4, dev_metric) < TOL and sq_neg == 1
res["E5"] = {"beta2_dev": dev_beta2, "beta_anticomm_dev": dev_beta_anticomm,
             "beta_herm_dev": dev_beta_herm, "cl4_dev": dev_cl4, "metric_dev": dev_metric,
             "negative_squares_with_i_on_one_of_four": int(sq_neg), "pass": bool(e5_pass)}

# ---------------- E6 加质量色散与协变方程 ----------------
dev_mass_spec = 0.0
dev_cov_sing = 0.0
for m in [0.2, 0.5, 1.0]:
    for a in range(H):
        k1 = 2.0 * np.pi * a / N
        for b in range(H):
            k2 = 2.0 * np.pi * b / N
            for c in range(N):
                k3 = 2.0 * np.pi * c / N
                Hs = np.sin(k1) * G1 + np.sin(k2) * G2 + np.sin(k3) * G3 + m * BETA
                evs = eig4(Hs)
                E = np.sqrt(np.sin(k1) ** 2 + np.sin(k2) ** 2 + np.sin(k3) ** 2 + m * m)
                tgt = np.sort(np.array([-E, -E, E, E]))
                dev_mass_spec = max(dev_mass_spec, float(np.abs(evs - tgt).max()))
                cov = E * gammas[0] - np.sin(k1) * gammas[1] - np.sin(k2) * gammas[2] - np.sin(k3) * gammas[3] - m * np.eye(4)
                smin = np.linalg.svd(cov, compute_uv=False).min()
                dev_cov_sing = max(dev_cov_sing, float(smin))
# 连续协变矩阵与低动量色散
coeff_m = []
for t in ts:
    E_c = np.sqrt(t * t + 0.5 ** 2)
    cov_c = E_c * gammas[0] - t * gammas[1] - 0.5 * np.eye(4)
    dev_cov_sing = max(dev_cov_sing, float(np.linalg.svd(cov_c, compute_uv=False).min()))
    Rm = np.abs((np.sin(t) ** 2 + 0.25) - (t * t + 0.25)) / (t * t)
    coeff_m.append(Rm / (t * t))
slope_m = float(np.polyfit(np.log(ts), np.log(np.abs((np.sin(ts) ** 2) - ts ** 2) / ts ** 2), 1)[0])
e6_pass = (dev_mass_spec < TOL) and (dev_cov_sing < 1e-11) and (abs(slope_m - 2.0) < 0.05) and (max(abs(np.array(coeff_m) - 1.0 / 3.0)) < 5e-3)
res["E6"] = {"mass_spectrum_dev": dev_mass_spec, "cov_singular_min": dev_cov_sing,
             "slope": slope_m, "coeff_dev": float(max(abs(np.array(coeff_m) - 1.0 / 3.0))), "pass": bool(e6_pass)}

# ---------------- E7 反例：去相位、错相位、朴素导数 ----------------
dev_had = 0.0
dev_wrong = 0.0
dev_naive_sq = 0.0
Hhad = W_hadamard()
for a in range(H):
    k1 = 2.0 * np.pi * a / N
    for b in range(H):
        k2 = 2.0 * np.pi * b / N
        for c in range(N):
            k3 = 2.0 * np.pi * c / N
            S = symbol_S(k1, k2, k3)
            M = symbol_M(k1, k2, k3)
            dev_had = max(dev_had, float(np.abs(Hhad @ S @ Hhad.T - M).max()))
            Wwrong = np.zeros((4, 4), dtype=complex)
            for d2 in range(2):
                for d1 in range(2):
                    row = d2 * 2 + d1
                    for s1 in range(2):
                        for s2 in range(2):
                            col = s1 * 2 + s2
                            Wwrong[row, col] = 0.5 * ((-1.0) ** (d1 * s1 + d2 * s2)) * np.exp(
                                1j * (k1 * s1 + k2 * s2))
            dev_wrong = max(dev_wrong, float(np.abs(Wwrong @ S @ Wwrong.conj().T - M).max()))
            diag = []
            for d2 in range(2):
                for d1 in range(2):
                    diag.append(1j * ((-1.0) ** d1 * np.sin(k1) + (-1.0) ** d2 * np.sin(k2) + np.sin(k3)))
            Mn = np.diag(diag)
            c0 = np.trace(Mn @ Mn) / 4.0
            dev_naive_sq = max(dev_naive_sq, float(np.abs(Mn @ Mn - c0 * np.eye(4)).max()))
e7_pass = (dev_had > 1e-2) and (dev_wrong > 1e-2) and (dev_naive_sq > 1e-2)
res["E7"] = {"drop_phase_dev": dev_had, "wrong_phase_dev": dev_wrong,
             "naive_square_nonconst_dev": dev_naive_sq, "pass": bool(e7_pass)}

# ---------------- E8 狄拉克点计数 ----------------
Ngrid = 16
kgrid = 2.0 * np.pi * np.arange(Ngrid) / Ngrid
count_full = 0
for k1 in kgrid:
    for k2 in kgrid:
        for k3 in kgrid:
            if np.sin(k1) ** 2 + np.sin(k2) ** 2 + np.sin(k3) ** 2 < 1e-12:
                count_full += 1
Hg = Ngrid // 2
k1g = 2.0 * np.pi * np.arange(Hg) / Ngrid
k2g = 2.0 * np.pi * np.arange(Hg) / Ngrid
count_fold = 0
for k1 in k1g:
    for k2 in k2g:
        for k3 in kgrid:
            if np.sin(k1) ** 2 + np.sin(k2) ** 2 + np.sin(k3) ** 2 < 1e-12:
                count_fold += 1
delta = 1e-4
slopes_e8 = []
for k0 in [0.0, np.pi]:
    for sgn in [1.0, -1.0]:
        E = np.sqrt(np.sin(0.0) ** 2 + np.sin(0.0) ** 2 + np.sin(k0 + sgn * delta) ** 2)
        slopes_e8.append(float(E / delta))
e8_pass = (count_full == 8) and (count_fold == 2) and max(abs(np.array(slopes_e8) - 1.0)) < 1e-4
res["E8"] = {"full_BZ_zeros": int(count_full), "folded_zeros": int(count_fold),
             "near_point_slopes": slopes_e8, "pass": bool(e8_pass)}

# ---------------- E9 输入边界与鲁棒性 ----------------
BETA2 = np.kron(I2, Y)
fam_res = 0.0
fam_spec = 0.0
thetas = [0.0, 0.3, 0.7, np.pi / 4.0]
for th in thetas:
    B = np.cos(th) * BETA + np.sin(th) * BETA2
    fam_res = max(fam_res, float(np.abs(B @ B - np.eye(4)).max()))
    for G in GS:
        fam_res = max(fam_res, float(np.abs(B @ G + G @ B).max()))
    for a in range(H):
        k1 = 2.0 * np.pi * a / N
        for b in range(H):
            k2 = 2.0 * np.pi * b / N
            for c in range(N):
                k3 = 2.0 * np.pi * c / N
                Hs = np.sin(k1) * G1 + np.sin(k2) * G2 + np.sin(k3) * G3 + 0.5 * B
                evs = eig4(Hs)
                E = np.sqrt(np.sin(k1) ** 2 + np.sin(k2) ** 2 + np.sin(k3) ** 2 + 0.25)
                tg = np.sort(np.array([-E, -E, E, E]))
                fam_spec = max(fam_spec, float(np.abs(evs - tg).max()))
# 缺第四枚：三枚生成元代数维数与加 i 一枚的号差
basis = [np.eye(4)]
for g in GS:
    basis.extend([g, 1j * g])
# 生成元乘积张成空间的实际维数（数值秩）
algeb = []
words = [np.eye(4)]
for g in GS:
    words.append(g)
for i in range(3):
    for j in range(3):
        if i != j:
            words.append(GS[i] @ GS[j])
words += [G1 @ G2 @ G3, 1j * np.eye(4)]
A = np.array([w.reshape(-1) for w in words])
rank3 = int(np.linalg.matrix_rank(A, tol=1e-10))
neg3 = sum(1 for A in [1j * GS[0], GS[1], GS[2]]
           if np.allclose(A @ A, -np.eye(4)))
e9_pass = (fam_res < TOL) and (fam_spec < TOL) and (rank3 == 8) and (neg3 == 1)
res["E9"] = {"beta_family_residual": fam_res, "beta_family_spectrum_dev": fam_spec,
             "cl3_algebra_rank": rank3, "three_gen_i_on_one_negative_squares": int(neg3),
             "pass": bool(e9_pass)}

# ---------------- 汇总 ----------------
all_pass = all(bool(res[k]["pass"]) for k in res)
res["summary"] = {"seed": SEED, "all_pass": bool(all_pass), "n_pass": int(sum(1 for k in res if res[k]["pass"]))}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)

print("=== 判据第 2178 号 ===")
for k in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]:
    print(k, json.dumps(res[k], ensure_ascii=False))
print("summary", json.dumps(res["summary"], ensure_ascii=False))

# ---------------- 图 ----------------
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.0))

# (a) 误差对照：主判据残差与反例残差
labels = ["E0 block", "E1 symbol", "E2 fold", "E3 M2", "E7 no phase", "E7 wrong phase", "E7 naive"]
vals = [max(res["E0"]["max"], 1e-17), max(res["E1"]["local_symbol_dev"], 1e-17),
        max(res["E2"]["fold_dev"], 1e-17), max(res["E3"]["M2_dev"], 1e-17),
        max(dev_had, 1e-17), max(dev_wrong, 1e-17), max(dev_naive_sq, 1e-17)]
colors = ["tab:blue"] * 4 + ["tab:red"] * 3
ax[0, 0].barh(range(len(vals)), np.log10(np.array(vals)), color=colors, height=0.55)
ax[0, 0].set_yticks(range(len(vals)))
ax[0, 0].set_yticklabels(labels)
ax[0, 0].set_xlabel(r"$\log_{10}$ 残差")
ax[0, 0].set_title("(a) 主判据与相位反例：判据有区分力")
ax[0, 0].axvline(np.log10(TOL), color="k", ls="--", lw=1.0)
ax[0, 0].grid(alpha=0.25, axis="x")

# (b) 沿 k3 的色散：块算符解析谱与连续极限
k3s = np.linspace(-np.pi, np.pi, 601)
E_lat = np.abs(np.sin(k3s))
ax[0, 1].plot(k3s, E_lat, color="tab:blue", label=r"$\pm\sqrt{\sum\sin^2 k_j}$ ($k_1=k_2=0$)")
ax[0, 1].plot(k3s, np.abs(k3s), color="tab:orange", ls="--", label=r"连续极限 $|k_3|$")
for k0 in [0.0, np.pi, -np.pi]:
    ax[0, 1].plot([k0], [0.0], "ko", ms=4)
ax[0, 1].set_xlabel(r"$k_3$")
ax[0, 1].set_ylabel("能量")
ax[0, 1].set_title("(b) 折叠粗格色散：k3=0 与 pi 两个狄拉克点")
ax[0, 1].legend(fontsize=8)
ax[0, 1].grid(alpha=0.25)

# (c) 小动量相对误差与 O(k^2)
ax[1, 0].loglog(ts, R, "o-", color="tab:blue", label=r"$(E_{\rm lat}^2-t^2)/t^2$（轴方向）")
ax[1, 0].loglog(ts, ts ** 2 / 3.0, "--", color="tab:red", label=r"$t^2/3$")
ax[1, 0].set_xlabel(r"$t$")
ax[1, 0].set_ylabel("相对偏差")
ax[1, 0].set_title("(c) 连续极限：相对误差按 $O(k^2)$，系数 1/3")
ax[1, 0].legend(fontsize=8)
ax[1, 0].grid(alpha=0.25, which="both")

# (d) 质量与折叠示意/残差汇总
ax[1, 1].axis("off")
txt = (
    "实空间块化（2x2 粗格胞）\n"
    "  n1=2m1+s1, n2=2m2+s2, s1,s2 in {0,1}\n"
    "  Phi_s(m1,m2,n3)=psi(2m1+s1,2m2+s2,n3)\n"
    "  D_blk 4x4 块矩阵：D3 项、d1±、d2± 与 P1 符号\n\n"
    "相位约定\n"
    "  W_{d,s}=1/2 (-1)^{d.s} e^{-i(k1 s1+k2 s2)}\n"
    "  W S W^dagger = i sum sin k_j G_j\n"
    "  相位来自偶点晶胞原点；去相位/错相位残差 %.2e / %.2e\n\n"
    "连续极限\n"
    "  E^2 = sum sin^2 k_j (+ m^2)\n"
    "  E^2 相对误差斜率 %.4f，系数 %.4f（理论 1/3）\n"
    "  折叠后 2 个狄拉克点（全 BZ 8 个）\n"
    "  第四枚 beta 取候选族代表（输入）；3+1 度规 (+,-,-,-)"
) % (dev_had, dev_wrong, slope, float(np.mean(coeffs)))
ax[1, 1].text(0.02, 0.98, txt, va="top", fontsize=10, linespacing=1.5)
ax[1, 1].set_title("(d) 实空间完整写法与读数摘要")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
os.makedirs(os.path.dirname(COPY_FIG), exist_ok=True)
fig.savefig(OUT_FIG, dpi=170)
fig.savefig(COPY_FIG, dpi=170)
print("图已存：%s" % OUT_FIG)
print("图已复制：%s" % COPY_FIG)
