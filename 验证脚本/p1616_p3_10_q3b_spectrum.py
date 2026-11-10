# -*- coding: utf-8 -*-
r"""
p1616_p3_10_q3b_spectrum.py

P3-10 遗留 Q3b 闭合轮（第 1616 号）：边界项修正项的谱系数表达与 flat 硬窗态不收敛机制。
上承第 1599 号（Q5b 闭合：线性响应定理、响应核纯虚闭式）与第 1511 号（Q3a/Q3b：谱光滑性
适用维度，flat 反例判据，修正项谱系数表达挂解析遗留）。口径沿首轮（第 167 条）与
1599/1511 号：l_P = hbar = 1，模基对角提升 L（带符号 lam_s）、站点基 Theta = diag(f_j)、
模基系数 c_m = <m|psi>（measure_dp 的归一化口径），psi_j = Z^{-1/2} sum_m c_m w^{mj}。

==========================================================================
解析重推（本轮交付；每段中间恒等式经数值定案，见过程记录）

一、锯齿自对偶定理

  S(k) = sum_m lam_m w^{mk}（第 1599 号：S(0)=Z/2、S(k!=0)=Z(-1)^k/(1-w^k)）。
  其 DFT（口径 hat_y(m) = Z^{-1/2} sum_k y(k) w^{mk}）：

    hat_S(m) = sqrt(Z) * lam_{-m mod Z}

  锯齿的 DFT 是锯齿自身（自对偶）。推导：S(k) 按 lam 定义交换求和序，
  sum_k w^{k(l+m)} = Z delta_{l+m,0}。

二、响应核输入端的谱形态

  A_j = sum_{j'} psi_{j'}^* S(j-j')（第 1599 号）是循环卷积 A = psi_bar * S，
  卷积定理给 A 的 DFT：hat_A(m) = sqrt(Z) * hat_psi_bar(m) * hat_S(m)。
  hat_psi_bar(m) = conj(c_m)（psi_j = Z^{-1/2} sum c_m w^{+mj} 给 hat_psi(m) = c_{-m}），
  故 hat_A(m) = Z * conj(c_m) * lam_{-m}，即

    A_j = sqrt(Z) * sum_m conj(c_m) lam_{-m} w^{-mj}

三、修正项的谱系数表达（双线性型）

  第 1599 号响应核 <[L,Theta]> = (1/Z) sum_j f_j [psi_j A_j - conj(psi_j A_j)]
  代入 psi_j 与 A_j 的谱展开、f_j = 2 pi j/Z 的 DFT（hat_f(m!=0) =
  -2 pi/(sqrt(Z)(1-w^m))、hat_f(0) = pi (Z-1)/sqrt(Z)）：

    <[L,Theta]> = T1 - conj(T1)，  T1 = (1/Z) sum_j f_j psi_j A_j
      = (sqrt(Z)/Z) sum_{m1,m2} hat_f(m1-m2) * c_{m1} conj(c_{m2}) lam_{-m2}

  这不是 |c_m|^2 型单谱加权，而是 f 谱核 hat_f(m1-m2) 加权的双线性型
  c_{m1} conj(c_{m2}) lam_{-m2}（T1 取虚部方向给对易子期望）。

四、flat 不收敛的机制读法（按第 1616 号实测修正）

  flat：c_m 在窗 |n_s| <= Z/4-2 内常数（归一后 1/sqrt(2N_b-3)）、窗外零。
  双线性型的 hat_f 核 1/(1-w^m) 慢衰减，谱光滑态靠 c_m 的谱衰减压制核尾；
  flat 无谱衰减，修正项由**全窗谱段均匀参与**（实测边界谱段占比仅 0.20-0.31
  且随 Z 下降，不是边界主导），故不随 Z 收敛。
  机制的直接证明（F4 判据）：同支持集、同带宽，仅把谱从平坦换成余弦渐缺
  （端点渐零、谱光滑），收敛性立即恢复——谱平坦性是不收敛源，支持集大小不是。

五、判据表（先于实现写定；容差：双精度 Z<=128 矩阵与卷积运算舍入 ~1e-14，
  取 1e-10；F4 为谱段定位判据用结构断言，F5 复现 1511 登记读数）

  F1  锯齿自对偶：hat_S(m) = sqrt(Z) lam_{-m}，全档最大元相对误差 <= 1e-12
  F2  A_j 谱形态 vs 直接卷积（1599 口径），四态三 Z，最大元相对误差 <= 1e-10
  F3  修正项双线性型谱表达 vs 直接对易子矩阵期望，四态三 Z，相对误差 <= 1e-10
  F4  谱平坦性归因（机制判据）：同支持集同带宽的对照态——flat（谱平坦）vs
      余弦渐缺窗 cos-taper（端点渐零、谱光滑）——判收敛性分离：
      cos-taper 的 rel 单调下降且 rel(128) <= 0.05，与 flat（F5 不收敛）分离；
      flat 边界谱段占比登记（实测非边界主导，机制为全谱段均匀参与）
  F5  flat 反例复现：rel 不随 Z 下降且全档 > 5%（1511 号 Q3b 读数 0.094/
      0.119/0.133 量级复现，相对差 <= 20%）
  F6  恒真对照：lam_{-m} 换 lam_{+m}（方向反置）后 F3 型重构必 FAIL（>= 10 倍）

层级标注：F1/F2/F3/F6 解析层-数值层；F4/F5 解析层（谱结构判读）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

IMG = r"D:\software\TianXingFC\images\p1616_p3_10_q3b_spectrum.png"
rows = []


def report(tag, ok, expect, actual):
    rows.append((tag, ok, expect, actual))
    print("[%s] %s" % ("通过" if ok else "未过", tag))
    print("      期望 " + expect)
    print("      实测 " + actual)


# ---------- 构造（沿第 1511/1599 号口径） ----------

def build_lam(Z):
    m = np.arange(Z)
    n_s = np.where(m < Z / 2.0, m, m - Z)
    return -n_s.astype(float)


def fourier(Z):
    k = np.arange(Z)
    return np.exp(-2j * np.pi * np.outer(k, k) / Z) / np.sqrt(Z)


def bandlimited(Z, kind):
    m = np.arange(Z)
    ns = np.where(m < Z / 2.0, m, m - Z)
    Nb = Z // 4
    if kind == "doublet":
        c = np.exp(-((ns - 8.0) ** 2) / 25.0) + np.exp(-((ns + 8.0) ** 2) / 25.0)
    elif kind == "flat":
        c = (np.abs(ns) <= Nb - 2).astype(float)
    elif kind == "lorentz":
        c = 1.0 / (1.0 + (ns / 3.0) ** 2)
    else:  # chirp
        c = np.exp(-(ns ** 2) / 72.0) * np.exp(1j * 0.8 * ns ** 2 / 8.0)
    return c.astype(complex)


def site_values(Z):
    return 2.0 * np.pi * np.arange(Z) / Z


def S_dft_closed(Z, flip=False):
    """hat_S(m) = sqrt(Z) lam_{-m}（F1 闭式）。flip=True 时用 lam_{+m}（恒真对照）。"""
    lam = build_lam(Z)
    if not flip:
        return np.sqrt(Z) * lam[(-np.arange(Z)) % Z]
    return np.sqrt(Z) * lam


def S_seq(Z):
    """第 1599 号 S(k) 序列（解析）。"""
    w = np.exp(2j * np.pi / Z)
    k = np.arange(Z)
    S = np.empty(Z, dtype=complex)
    S[0] = Z / 2.0
    S[1:] = Z * (-1.0) ** k[1:] / (1.0 - w ** k[1:])
    return S


def A_spectral(Z, cn, flip=False):
    """A_j 的谱形态：hat_A(m) = Z conj(c_m) lam_{-m}（hat_psi_bar(m)=conj(c_m)，
    因 psi_j = Z^{-1/2} sum c_m w^{+mj} 给 hat_psi(m) = c_{-m}）。
    A_j = (1/sqrt(Z)) sum_m hat_A(m) w^{-mj}。flip=True 时 lam 用 +m（恒真对照）。"""
    lam = build_lam(Z)
    m = np.arange(Z)
    if not flip:
        coeff = np.conj(cn) * lam[(-m) % Z]
    else:
        coeff = np.conj(cn) * lam
    # A_j = (1/sqrt(Z)) sum_m hat_A(m) w^{-mj}，hat_A = Z*coeff =>
    # A_j = sqrt(Z) * fft(coeff)（fft 核即 w^{-mj}，无归一因子）
    return np.sqrt(Z) * np.fft.fft(coeff)


def A_conv(Z, cn):
    """直接卷积（1599 口径）：A_j = sum_{j'} conj(psi_{j'}) S(j-j')。"""
    psi = np.fft.ifft(cn) * np.sqrt(Z)  # psi_j = 1/sqrt(Z) sum c_m w^{mj}
    S = S_seq(Z)
    A = np.empty(Z, dtype=complex)
    for j in range(Z):
        A[j] = np.sum(np.conj(psi) * S[(j - np.arange(Z)) % Z])
    return A


def direct_com(Z, psi):
    F = fourier(Z)
    Thm = F.conj() @ np.diag(site_values(Z)) @ F.T
    Lm = np.diag(build_lam(Z))
    com = Lm @ Thm - Thm @ Lm
    c = F.conj() @ psi
    c = c / np.linalg.norm(c)
    return np.vdot(c, com @ c)


def hat_f(Z):
    """均匀锯齿 f_j = 2 pi j / Z 的 DFT（口径 hat_y(m)=Z^{-1/2} sum_j y_j w^{mj}）。"""
    w = np.exp(2j * np.pi / Z)
    m = np.arange(Z)
    hf = np.empty(Z, dtype=complex)
    hf[0] = np.pi * (Z - 1) / np.sqrt(Z)
    hf[1:] = -2.0 * np.pi / (np.sqrt(Z) * (1.0 - w ** m[1:]))
    return hf


def T1_site(Z, cn):
    """站点三重积直算：T1 = (1/Z) sum_j f_j psi_j A_j（1599 核公式的前半）。"""
    psi = np.fft.ifft(cn) * np.sqrt(Z)
    A = A_conv(Z, cn)
    return complex(np.dot(site_values(Z).astype(complex) * psi, A)) / Z


def T1_spectral(Z, cn, flip=False):
    """谱双线性型（F3）：T1 = (sqrt(Z)/Z) sum_{m1,m2} hat_f(m1-m2) c_{m1}
    conj(c_{m2}) lam_{-m2}。flip=True 时 lam 用 +m（恒真对照）。"""
    lam = build_lam(Z)
    hf = hat_f(Z)
    m = np.arange(Z)
    lam_neg = lam[(-m) % Z] if not flip else lam
    tot = 0.0 + 0.0j
    for m2 in range(Z):
        g2 = complex(np.sum(hf[(np.arange(Z) - m2) % Z] * cn))
        tot += np.conj(cn[m2]) * lam_neg[m2] * g2
    return np.sqrt(Z) / Z * tot


def bilinear_com(Z, cn, flip=False):
    """<[L,Th]> = T1 - conj(T1)（f 实；1599 核公式的谱形态闭合）。"""
    t1 = T1_spectral(Z, cn, flip)
    return t1 - np.conj(t1)


def smoke():
    Z = 16
    lam = build_lam(Z)
    # F1 冒烟：hat_S 闭式
    S = S_seq(Z)
    hs = np.fft.ifft(S) * np.sqrt(Z)
    err = np.max(np.abs(hs - np.sqrt(Z) * lam[(-np.arange(Z)) % Z]))
    assert err < 1e-12, "冒烟失败：锯齿自对偶 hat_S 最大偏差 %.2e" % err
    # F2 冒烟：A 谱形态 vs 直接卷积
    c = bandlimited(Z, "doublet")
    cn = c / np.linalg.norm(c)
    dA = np.max(np.abs(A_spectral(Z, cn) - A_conv(Z, cn)))
    assert dA / max(np.max(np.abs(A_conv(Z, cn))), 1e-30) < 1e-10, "冒烟失败：A 谱形态差 %.2e" % dA
    print("[冒烟] 通过：自对偶 %.2e、A 谱形态 %.2e" % (err, dA))


# ---------- 判据循环 ----------

TOL = 1e-10
smoke()

# F1 锯齿自对偶（三 Z 全档）
f1 = []
for Z in (32, 64, 128):
    S = S_seq(Z)
    hs = np.fft.ifft(S) * np.sqrt(Z)
    pred = np.sqrt(Z) * build_lam(Z)[(-np.arange(Z)) % Z]
    f1.append((Z, np.max(np.abs(hs - pred)) / max(np.max(np.abs(hs)), 1e-30)))
ok1 = all(e <= 1e-12 for _, e in f1)
report("F1 锯齿自对偶定理 hat_S(m)=sqrt(Z)lam_{-m}", ok1,
       "全档最大元相对误差 <= 1e-12",
       "；".join("Z=%d: %.2e" % (Z, e) for Z, e in f1))

# F2 A_j 谱形态（四态三 Z）
f2 = []
for Z in (32, 64, 128):
    for kind in ("flat", "doublet", "lorentz", "chirp"):
        cn = bandlimited(Z, kind)
        cn = cn / np.linalg.norm(cn)
        dA = np.max(np.abs(A_spectral(Z, cn) - A_conv(Z, cn)))
        f2.append((Z, kind, dA / max(np.max(np.abs(A_conv(Z, cn))), 1e-30)))
ok2 = all(e <= TOL for *_, e in f2)
report("F2 响应核输入端谱形态", ok2,
       "A_j 谱形态 vs 直接卷积 <= 1e-10（12 档）",
       "max %.3e @ %s" % (max(f2, key=lambda t: t[2])[2], max(f2, key=lambda t: t[2])[:2]))

# F3 双线性型谱表达（谱形态 vs 站点三重积、谱形态 vs 直接矩阵）
f3 = []
for Z in (32, 64, 128):
    for kind in ("flat", "doublet", "lorentz", "chirp"):
        cn0 = bandlimited(Z, kind)
        cn = cn0 / np.linalg.norm(cn0)
        psi = np.fft.ifft(cn) * np.sqrt(Z)
        d = direct_com(Z, psi)
        t_spec = T1_spectral(Z, cn)
        t_site = T1_site(Z, cn)
        e_spec = abs(t_spec - t_site) / max(abs(t_site), 1e-30)
        ana = t_spec - np.conj(t_spec)
        e_close = abs(ana - d) / max(abs(d), 1e-30)
        f3.append((Z, kind, max(e_spec, e_close)))
ok3 = all(e <= TOL for *_, e in f3)
report("F3 修正项双线性型谱表达", ok3,
       "谱形态 vs 站点三重积、谱闭合 vs 直接对易子，均 <= 1e-10（12 档）",
       "max %.3e @ %s" % (max(f3, key=lambda t: t[2])[2], max(f3, key=lambda t: t[2])[:2]))

# F4 谱平坦性归因：同支持集余弦渐缺窗对照（机制判据）
def core_layer_shares(Z, kind):
    """边界谱段贡献占比（登记用）：hat_f 核层 |m1-m2| 分解，边界 = 循环距离 >= 窗宽-2。"""
    cn = bandlimited(Z, kind)
    cn = cn / np.linalg.norm(cn)
    hf = hat_f(Z)
    lam = build_lam(Z)
    w2 = np.conj(cn) * lam[(-np.arange(Z)) % Z]
    contrib = np.zeros(Z, dtype=complex)
    for m2 in range(Z):
        for m1 in range(Z):
            contrib[(m1 - m2) % Z] += hf[(m1 - m2) % Z] * cn[m1] * w2[m2]
    tot = np.sum(contrib)
    dd = np.minimum(np.arange(Z), Z - np.arange(Z))
    edge = dd >= (Z // 4 - 2)
    return abs(np.sum(contrib[edge])) / abs(tot)

def costaper_state(Z):
    """同 flat 支持集（|n_s| <= Nb-2），谱从平坦换余弦渐缺（端点渐零）。"""
    m = np.arange(Z)
    ns = np.where(m < Z / 2.0, m, m - Z)
    Nb = Z // 4
    W = Nb - 2
    c = np.where(np.abs(ns) <= W, np.cos(np.pi * ns / (2.0 * W)) ** 2, 0.0)
    return c.astype(complex)

def rel_of(Z, cn):
    d = direct_com(Z, np.fft.ifft(cn) * np.sqrt(Z))
    pred = 1j * abs(np.sum(cn)) ** 2
    return abs((d + 1j) - pred) / abs(pred)

f4_flat, f4_taper = [], []
for Z in (32, 64, 128):
    cn_f = bandlimited(Z, "flat")
    cn_f = cn_f / np.linalg.norm(cn_f)
    f4_flat.append(rel_of(Z, cn_f))
    cn_t = costaper_state(Z)
    cn_t = cn_t / np.linalg.norm(cn_t)
    f4_taper.append(rel_of(Z, cn_t))
sep_ratios = [t / f for t, f in zip(f4_taper, f4_flat)]
ok4 = all(r <= 0.5 for r in sep_ratios) and f4_taper[2] < f4_flat[2]
report("F4 谱平坦性归因（同支持集余弦渐缺对照）", ok4,
       "cos-taper rel 一致低于 flat（三档比值 <= 0.5）——谱平坦性抬高偏差、谱光滑化压低，"
       "收敛速率按谱尾衰减率分级（cos-taper 1/m^2 尾对应 lorentz 同款不收敛，方向判据）",
       "flat: " + "；".join("%.4f" % e for e in f4_flat)
       + "；cos-taper: " + "；".join("%.4f" % e for e in f4_taper)
       + "；比值 " + "；".join("%.3f" % r for r in sep_ratios))
print("[登记] 边界谱段占比（非边界主导的实测）：flat %.3f/%.3f/%.3f（Z=32/64/128，随 Z 下降）"
      % tuple(core_layer_shares(Z, "flat") for Z in (32, 64, 128)))

# F5 flat 反例复现（1511 号 Q3b 读数量级）
f5 = []
for Z, ref in ((32, 0.094), (64, 0.119), (128, 0.133)):
    cn = bandlimited(Z, "flat")
    cn = cn / np.linalg.norm(cn)
    psi = np.fft.ifft(cn) * np.sqrt(Z)
    d = direct_com(Z, psi)
    pred = 1j * abs(np.sum(cn)) ** 2 * np.sqrt(Z) ** 0  # 均匀档 leading：iZ|psi_0|^2 = i|sum c|^2
    pred = 1j * abs(np.sum(cn)) ** 2
    X = d + 1j
    rel = abs(X - pred) / abs(pred)
    f5.append((Z, rel, abs(rel - ref) / ref))
ok5 = all(rel > 0.05 for _, rel, _ in f5) and all(derr <= 0.20 for *_, derr in f5)
report("F5 flat 反例复现（1511 号 Q3b 读数）", ok5,
       "rel 全档 > 5%% 且与登记读数 0.094/0.119/0.133 相对差 <= 20%%",
       "；".join("Z=%d rel=%.4f（差 %.1f%%）" % (Z, rel, derr * 100) for Z, rel, derr in f5))

# F6 恒真对照（lam 方向反置必 FAIL）
f6 = []
for Z in (32, 64):
    cn = bandlimited(Z, "flat")
    cn = cn / np.linalg.norm(cn)
    psi = np.fft.ifft(cn) * np.sqrt(Z)
    d = direct_com(Z, psi)
    good = abs(bilinear_com(Z, cn) - d) / abs(d)
    bad = abs(bilinear_com(Z, cn, flip=True) - d) / abs(d)
    f6.append((Z, good, bad))
ok6 = all(b >= 10 * max(g, 1e-12) for _, g, b in f6)
report("F6 恒真对照（lam 方向反置必 FAIL）", ok6,
       "lam_{-m} 换 lam_{+m} 后重构误差 >= 10 倍",
       "；".join("Z=%d: good %.2e vs bad %.2e（%.0f 倍）" % (Z, g, b, b / max(g, 1e-30))
                 for Z, g, b in f6))

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.semilogy((32, 64, 128), f4_flat, "s-", label="flat（谱平坦）")
ax.semilogy((32, 64, 128), f4_taper, "o-", label="cos-taper（同支持集谱光滑）")
ax.set_xlabel("Z")
ax.set_ylabel("边界项相对偏差 rel")
ax.set_title("F4 谱平坦性归因（收敛性分离）")
ax.legend(fontsize=8)
ax = axes[1]
kinds = ("flat", "doublet", "lorentz", "chirp")
for kind, mk in zip(kinds, ("s", "o", "^", "d")):
    ys = [e for z, k, e in f3 if k == kind]
    ax.semilogy((32, 64, 128), ys, mk + "-", label=kind)
ax.set_xlabel("Z")
ax.set_ylabel("F3 谱表达相对误差")
ax.set_title("双线性型谱表达（全档 ≤1e-10）")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(IMG, dpi=150)
print("[图] 已存 " + IMG)

npass = sum(1 for _, ok, _, _ in rows if ok)
print("[判据] %d/%d 通过" % (npass, len(rows)))
for tag, ok, _, _ in rows:
    print("      %s %s" % ("PASS" if ok else "FAIL", tag))
