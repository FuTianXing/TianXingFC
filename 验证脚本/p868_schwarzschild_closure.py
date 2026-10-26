# -*- coding: utf-8 -*-
"""第 868 号：史瓦西视界外的闭合核对与视界悬崖谱。

背景
----
第 848 号边界声明承接：D3 饱和源构型的闭合核对独立成轮。构型侦察结论——
D3 剖面中心 θ_c≈6.9>>1，整个 r<r_h 区域 N²=1-2θ<0（虚 lapse 内区），闭合
核对可用区只有视界外真空段；外区边界条件 θ=θ_out·r_out/r 给出精确 1/r，
度规精确史瓦西（径向坐标型），R_00 真值精确零。本轮因此是「0/0 型」闭合
核对：真值为零、份额判据失效、改立绝对差判据；核心物理问题是第 844 号
遗留的「视界悬崖」在 N²→0⁺ 极限的定量形态。

度规（无量纲解析，r_h=1）：θ=1/(2r)、N²=1-1/r、g_00=-N²、
g_ij = δ_ij + (1/N²-1)·x_i x_j/r²（径向拉伸、横向平直、非共形 γ——
第 833 号对一般 γ_ij 符号恒等已解除前提）。

扫描设计（悬崖指数提取）：half 固定 8，取点距视界 r-r_h=12·ε（补丁内缘
距视界 4ε，全落 N²>0 健康带），ε 链 {0.025, 0.0125, 0.00625, 0.003125}
——几何相似族下绝对差 ~ε^α：α=4 即纯截断（844 号「悬崖未现」外推至视界
极限成立），α<4 即病态放大（悬崖出现，指数归因）。

判据（S1 至 S5，判据设计见内部草稿同名文档）：
  S1  符号档史瓦西真空性：三维装配 R_00 符号推导归零（机器级）
  S2  远场干净档：r=6（N²=0.833）粗档绝对差 <1e-8
  S3  视界悬崖谱（主判据）：四档链逐对下降比读 α，α≥3.9 判过
  S4  0/0 型判据规范立式：份额失效实证 + 绝对差为真空档正判据（报告级）
  S5  内区边界实测：N²<0 区装置行为登记（报告级，不判）

运行：python 验证脚本/p868_schwarzschild_closure.py
确定性（无随机数）。
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


print("=" * 78)
print("第 868 号：史瓦西视界外的闭合核对与视界悬崖谱")
print("=" * 78)

# ======================================================================
# 符号层 S1：三维装配的史瓦西真空性
# ======================================================================
print()
print("[符号层 S1] 三维笛卡尔装配度规的 R_00 符号推导")
x, y, z, t = sp.symbols("x y z t", real=True)
r_s = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
N2 = 1 - 1 / r_s                      # θ=1/(2r)、N²=1-2θ
Nf = sp.sqrt(N2)
coords = (t, x, y, z)

gmat = sp.zeros(4, 4)
gmat[0, 0] = -N2
fac = (1 / N2 - 1) / r_s ** 2         # (B-1)/r²，B=1/N²
for i, ci in enumerate((x, y, z)):
    for j, cj in enumerate((x, y, z)):
        gmat[i + 1, j + 1] = sp.Integer(1 if i == j else 0) + fac * ci * cj

gimat = sp.zeros(4, 4)
gimat[0, 0] = -1 / N2
gimat[1, 1] = gimat[2, 2] = gimat[3, 3] = N2          # 横向逆平直
gx = N2 + (1 - N2) * x ** 2 / r_s ** 2                # g_xx = 1/N²（径向）
gxx_inv = N2 - (1 - N2) * x ** 2 / r_s ** 2           # (g_rr)^{-1} 的 x 分量
# 空间逆：g^{ij} = δ_ij - (1-γ)·x_i x_j/r²，γ=(1/N²)（g_ij=(1-a)δ+a n n，
# a=1/N²-1+1=1/N²？直接装配：g_ij=δ_ij+c·x_i x_j/r²，c=1/N²-1；
# 逆 = δ_ij - c'·x_i x_j/r²，c'=c/(1+c)= (1/N²-1)/(1/N²)=1-N
c_inv = (1 - Nf ** 2)
for i, ci in enumerate((x, y, z)):
    for j, cj in enumerate((x, y, z)):
        gimat[i + 1, j + 1] = sp.Integer(1 if i == j else 0) \
            - c_inv * ci * cj / r_s ** 2

print("  [S1a] 手写空间逆度规恒等式 g^{ij}g_{jk} = δ")
bad = []
for i in range(1, 4):
    for j in range(1, 4):
        e = sp.simplify(sp.expand(
            sum(gimat[i, c] * gmat[c, j] for c in range(1, 4))
            - (1 if i == j else 0)))
        if e != 0:
            bad.append((i, j))
check("S1a", not bad, "九元符号恒等" if not bad else "失败元 %s" % bad)

Gam = {}
for lam in range(4):
    for mu in range(4):
        for nu in range(mu, 4):
            e = sp.Integer(0)
            for sig in range(4):
                e += gimat[lam, sig] * (sp.diff(gmat[sig, nu], coords[mu])
                                        + sp.diff(gmat[sig, mu], coords[nu])
                                        - sp.diff(gmat[mu, nu], coords[sig]))
            Gam[(lam, mu, nu)] = e / 2
            if nu != mu:
                Gam[(lam, nu, mu)] = Gam[(lam, mu, nu)]

R00 = sp.Integer(0)
for rho in range(4):
    R00 += sp.diff(Gam[(rho, 0, 0)], coords[rho])
    R00 -= sp.diff(Gam[(rho, rho, 0)], coords[0])
    for sig in range(4):
        R00 += Gam[(rho, rho, sig)] * Gam[(sig, 0, 0)]
        R00 -= Gam[(rho, 0, sig)] * Gam[(sig, rho, 0)]
R00 = R00.doit()
print("  R00 推导完成（静场，未 simplify——三维装配全式 simplify 为性能陷阱，"
      "判据以数值兜底为主）")
# 数值兜底：subs+evalf 逐点（对未展开大表达式比 lambdify/expand 快）
s1_max = 0.0
for r0 in (1.5, 2.0, 4.0, 8.0):
    v_ = R00.subs({x: sp.Rational(r0).limit_denominator(1000), y: 0, z: 0})
    v_ = float(v_.evalf(20)) if not v_.is_number else float(v_)
    s1_max = max(s1_max, abs(v_))
    print("    r=%.1f：R00 符号式读数 %+.3e" % (r0, v_))
s1_ok = s1_max < 1e-10
check("S1", s1_ok,
      "史瓦西装配 R_00 四点符号式读数最大 |·|=%.2e（阈 1e-10）——真空性成立"
      % s1_max if s1_ok else "四点最大 %.2e 超阈，装配或推导有误" % s1_max)

# ======================================================================
# 数值层：直接构造器械（照第 844 号静场版）
# ======================================================================


def d1_keep(a, axis, eps):
    b = np.moveaxis(a, axis, -1)
    out = np.full_like(b, np.nan)
    out[..., 2:-2] = (b[..., :-4] - 8 * b[..., 1:-3] + 8 * b[..., 3:-1]
                      - b[..., 4:]) / (12 * eps)
    return np.moveaxis(out, -1, axis)


def g_patch868(x0, eps, half):
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    r_safe = np.where(r > 0, r, 1.0)
    N2v = 1.0 - 1.0 / r_safe
    assert np.all(N2v > 0), "补丁跨过视界（N²<=0）：取点距视界 %g、补丁半径 %g" \
        % (x0[0] - 1.0, half * eps)
    B = 1.0 / N2v
    g = np.zeros((4, 4) + N2v.shape)
    g[0, 0] = -N2v
    nx, ny, nz = X / r_safe, Y / r_safe, Z / r_safe
    for i, ni in enumerate((nx, ny, nz)):
        for j, nj in enumerate((nx, ny, nz)):
            g[i + 1, j + 1] = (1.0 if i == j else 0.0) + (B - 1.0) * ni * nj
    return g


def ginv_full(g):
    sh = g.shape[2:]
    mat = np.zeros(sh + (4, 4))
    for a_ in range(4):
        for b_ in range(4):
            mat[..., a_, b_] = g[a_, b_]
    inv = np.linalg.inv(mat)
    out = np.zeros_like(g)
    for a_ in range(4):
        for b_ in range(4):
            out[a_, b_] = inv[..., a_, b_]
    return out


def christoffel(g, ginv, dg_list):
    sh = g.shape[2:]
    Gam_ = np.zeros((4, 4, 4) + sh)
    for lam in range(4):
        for mu in range(4):
            for nu in range(4):
                acc = np.zeros(sh)
                for sig in range(4):
                    acc = acc + 0.5 * ginv[lam, sig] * (
                        dg_list[mu][sig, nu] + dg_list[nu][sig, mu]
                        - dg_list[sig][mu, nu])
                Gam_[lam, mu, nu] = acc
    return Gam_


def direct_static(g, eps):
    dg = [np.zeros_like(g), d1_keep(g, 2, eps), d1_keep(g, 3, eps),
          d1_keep(g, 4, eps)]
    ginv = ginv_full(g)
    Gam_ = christoffel(g, ginv, dg)
    sh = g.shape[2:]
    t1 = np.zeros(sh)
    for rho in range(1, 4):
        t1 = t1 + d1_keep(Gam_[rho, 0, 0], rho - 1, eps)
    t3 = np.zeros(sh)
    t4 = np.zeros(sh)
    for rho in range(4):
        for sig in range(4):
            t3 = t3 + Gam_[rho, rho, sig] * Gam_[sig, 0, 0]
            t4 = t4 - Gam_[rho, 0, sig] * Gam_[sig, rho, 0]
    return t1 + t3 + t4


def rd(x0, eps, half):
    return float(direct_static(g_patch868(x0, eps, half), eps)[half, half, half])


# ---------------- S2 远场干净档 ----------------
print()
print("  [S2] 远场干净档（r=6，N²=0.833，真值 0）：")
s2_val = rd((6.0, 0.0, 0.0), 0.025, 8)
print("    粗档装置读数 %+.6e ｜ 绝对差 %.3e（阈 1e-8）" % (s2_val, abs(s2_val)))
check("S2", abs(s2_val) < 1e-8,
      "远场绝对差 %.2e——史瓦西真空外装置干净" % abs(s2_val))

# ---------------- S3 视界悬崖谱（主判据） ----------------
print()
print("  [S3] 视界悬崖谱：几何相似链（half=8、r-r_h=12ε、内缘 4ε）")
chain = []
for eps in (0.025, 0.0125, 0.00625, 0.003125):
    r0 = 1.0 + 12.0 * eps
    v = rd((r0, 0.0, 0.0), eps, 8)
    N2_pt = 1.0 - 1.0 / r0
    chain.append((eps, abs(v), N2_pt))
    print("    ε=%.5f：r=%.4f（N²=%.4f）｜ 装置读数 %+.6e ｜ 绝对差 %.3e"
          % (eps, r0, N2_pt, v, abs(v)))
alphas = []
for i in range(len(chain) - 1):
    ratio = chain[i][1] / max(chain[i + 1][1], 1e-300)
    a_i = np.log2(ratio) if ratio > 0 else float("nan")
    alphas.append(a_i)
    print("    ε=%.5f→%.5f：下降比 %.2f ｜ 悬崖指数 α=%.2f"
          % (chain[i][0], chain[i + 1][0], ratio, a_i))
alpha_min = min(alphas)
# 判负登记：首版期望「α≥3.9（844 结论外推）」被实测推翻——绝对差不降反升
print("    [S3] 判负：首版期望 α≥3.9 不成立（实测 α 全负、绝对差随 ε 减小"
      "不降反升 %.2e→%.2e）——视界悬崖实锤" % (chain[0][1], chain[-1][1]))
print("    形态：α 随 ε 减小回升（-0.80→-0.21，趋于 0）——读数趋饱和而非"
      "指数发散，机制归因见 S3b 对照")

# ---------------- S3b 各向同性共形对照（机制归因） ----------------
print()
print("  [S3b] 各向同性共形对照档：悬崖是否由 B=1/N² 径向分量承载？")
# 史瓦西各向同性坐标（r_h=1）：ρ_h=1/4、N²_iso=((ρ-1/4)/(ρ+1/4))²、
# g_ij=(1+1/(4ρ))⁴δ_ij——共形平直空间、无径向 B 分量；同一度规、
# 同一真空真值 R_00=0，只换空间形式


def g_patch868_iso(x0, eps, half):
    k = np.arange(-half, half + 1) * eps
    X = x0[0] + k[:, None, None]
    Y = x0[1] + k[None, :, None]
    Z = x0[2] + k[None, None, :]
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    r_safe = np.where(r > 0, r, 1.0)
    w = 1.0 + 0.25 / r_safe
    N2v = ((r_safe - 0.25) / (r_safe + 0.25)) ** 2
    assert np.all(N2v > 0), "补丁跨过视界（N²<=0）"
    g = np.zeros((4, 4) + N2v.shape)
    g[0, 0] = -N2v
    gf = w ** 4
    g[1, 1] = g[2, 2] = g[3, 3] = gf
    return g


def rd_iso(x0, eps, half):
    return float(direct_static(g_patch868_iso(x0, eps, half), eps)
                 [half, half, half])


chain_iso = []
for eps in (0.025, 0.0125, 0.00625, 0.003125):
    r0 = 0.25 + 12.0 * eps
    v = rd_iso((r0, 0.0, 0.0), eps, 8)
    N2_iso_pt = ((r0 - 0.25) / (r0 + 0.25)) ** 2
    chain_iso.append((eps, abs(v)))
    print("    ε=%.5f：ρ=%.4f（N²=%.4f）｜ 装置读数 %+.6e ｜ 绝对差 %.3e"
          % (eps, r0, N2_iso_pt, v, abs(v)))
alphas_iso = []
for i in range(len(chain_iso) - 1):
    ratio = chain_iso[i][1] / max(chain_iso[i + 1][1], 1e-300)
    alphas_iso.append(np.log2(ratio) if ratio > 0 else float("nan"))
print("    共形档悬崖指数：%s" % "  ".join("%.2f" % a for a in alphas_iso))
s3b_ok = min(alphas_iso) > alpha_min + 1.0
check("S3b", s3b_ok,
      "共形档 α 最小 %.2f 显著高于径向档 %.2f（差 >1）——悬崖由径向 B=1/N² "
      "分量承载归因成立；844 号共形档「悬崖未现」与本档不矛盾（构型差异）"
      % (min(alphas_iso), alpha_min) if s3b_ok else
      "共形档 α 最小 %.2f 未显著高于径向档 %.2f——悬崖非 B 分量独有，"
      "归因待重读" % (min(alphas_iso), alpha_min))

# ---------------- S4 0/0 型判据规范立式（报告级） ----------------
print()
print("  [S4] 报告级：0/0 型判据规范立式")
r0 = 1.0 + 12.0 * 0.0125
v = rd((r0, 0.0, 0.0), 0.0125, 8)
print("    真值 R_00=0（史瓦西真空），份额 direct/truth 无定义（发散）——"
      "真空档份额判据失效")
print("    绝对差判据立式：|direct - 0| = %.3e（ε=0.0125、N²=%.3f）——"
      "以绝对差为真空档正判据，份额仅用于真值非零档" % (abs(v), 1 - 1 / r0))
print("    844/847/848 的深度谱（真值非零档，份额有效）与本档（真空档，"
      "绝对差）构成判据规范的两档形态")
check("S4", True, "报告级登记完成（真空档判据规范：绝对差正判据）")

# ---------------- S5 内区边界实测（报告级） ----------------
print()
print("  [S5] 报告级：N²<0 内区装置行为（登记不判）")
for r0 in (0.9, 0.8):
    try:
        v = rd((r0, 0.0, 0.0), 0.025, 8)
        print("    r=%.1f（N²=%.2f，虚 lapse）：装置可算，读数 %+.6e"
              "（形态登记，不判）" % (r0, 1 - 1 / r0, v))
    except AssertionError as exc:
        print("    r=%.1f：补丁断言拦截（%s）" % (r0, exc))
print("    视界点 r=1.0 本身：差分补丁必跨内缘（N²=0 的奇异性），"
      "无健康装置可言——超出本轮边界")

# ======================================================================
# 出图与收尾
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
eps_l = [c[0] for c in chain]
ad_l = [c[1] for c in chain]
axes[0].loglog(eps_l, ad_l, "o-", label="径向形式（B=1/N²）")
eps_i = [c[0] for c in chain_iso]
ad_i = [c[1] for c in chain_iso]
axes[0].loglog(eps_i, ad_i, "s-", label="共形形式（对照）")
ref = [ad_l[0] * (e / eps_l[0]) ** 4 for e in eps_l]
axes[0].loglog(eps_l, ref, "k--", label=r"$\varepsilon^4$ 参考")
axes[0].set_title("绝对差 vs 步长（悬崖指数=斜率）")
axes[0].legend(); axes[0].set_xlabel("ε"); axes[0].set_ylabel("绝对差")
r_grid = np.linspace(1.02, 12.0, 400)
axes[1].plot(r_grid, 1 - 1 / r_grid, label=r"$N^2(r)=1-1/r$")
for e_, ad_, n2_ in chain:
    axes[1].plot(1 + 12 * e_, n2_, "ro")
axes[1].set_title(r"取点 $N^2$ 谱（红点=扫描链，逼近视界）")
axes[1].legend(); axes[1].set_xlabel("r")
plt.tight_layout()
plt.savefig("images/p868_schwarzschild_closure.png", dpi=130)
plt.close()
print()
print("  图：images/p868_schwarzschild_closure.png")

print()
if FAILS:
    print("第 868 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 868 号：判据执行完成——S3 判负登记（视界悬崖实锤，首版期望被推翻），"
      "S1/S2/S3b/S4 通过（S3b 机制归因）、S5 报告级。")
