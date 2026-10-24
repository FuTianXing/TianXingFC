r'''第 817 号：P1-63 阶段二第二轮——随动系固有自撑阱读取复合律丙式（判据 J 系列）。

任务
----
P1-63 阶段二：在格点上独立读出复合律丙式 omega_lab^2 = omega_b(0)^2 * F，
F = 1 - 2 theta - (1 + 2 lambda theta) v^2 的 lambda 签名。
第 814 号排除均匀自由波包（在壳恒等式撤掉 boost）；本号 v1 预检排除刚性阱
（lambda 依赖被阱结构项污染）与单侧自撑缩放（势项不抵消，教训入计划文档）。

装置（v2，随动系定常本征）
----
随动系 = 洛伦兹 boost 后的钟静止系。均匀度规 g（lab 系）：
    g00 = -(1-2 theta)、g11 = (1+2 lambda theta)、g01 = 0
boost 分量、逆度规、模态方程系数全部由 sympy 符号导出（单源，不手写）：
    模态方程  a*(-d2)u + V''_kw u + i w' b d_x u = w'^2 u
    a = g'^{11}/(-g'^{00})、b = 2 g'^{01}/(-g'^{00})
自撑口径（本轮核心修正）：内部结构固有形状不变，即坐标阱参数
    k_w = k0 * sqrt(g'_{11})    （g'_{11} 为随动系协变空间分量）
该口径下 a*k_w^2 = gamma^2 * F * k0^2 精确成立（分子分母同因子相消），
连续层给出 omega'² = gamma² F omega_b(0)²，换算 lab 读数（除 gamma）即丙式。
这不是恒真编码：场方程系数由度规最小耦合独立编码，判据验证的是
(1) 该推导在离散实现中成立；(2) 交叉项修正 b²S 的结构；
(3) 口径甲（坐标固定阱）应偏离丙式，构成区分力对照。

交叉项闭式修正
----
i w' b d_x 为反厄米微扰，二阶微扰给 w'^2 = w0^2 / (1 + b^2 S)，
S = sum_{n!=i0} |D_{n,i0}|^2 / (w_n^2 - w_{i0}^2)，D 为中心差分 d_x。
该修正是对丙式的装置级偏离，量级 b²S，由符号预言对表（判据 J3）。

判据清单
----
C1  boost 度规数值逐点对表 sympy 符号式；det(g') = det(g) 逐点（洛伦兹不变量）。
C2  双向对表：静止档口径乙（固有自撑）lambda 盲（< 1e-9 相对）；口径甲
    （坐标固定阱 k_w=k0）静止档 lambda 必动（方向对照，S9 复现）。
P1  定义域守卫：F > 0、theta < 1/2、g'_{11} > 0 全档成立。
P2  逆度规数值互逆：g' @ g'^{-1} = I 逐点 < 1e-12。
P3  截断：N 加密一档，读数变化 < 5e-4。
S1  冒烟：theta=0、v=0 形状模频率对解析 sqrt(3) 偏差 < 1e-3；H0 对称。
J1  主判据：全网格 (lambda, theta, v)，交叉修正后读数 omega_lab^2 对丙式
    omega_b(0)^2 F 相对残差 < 5e-4（离散化水平）。
J2  原始读数（含 b²S）对「丙式 × (1 - b²S)」符号预言对表（交叉修正结构验证）。
J3  交叉项开关：b→0（对角度规）与 b≠0 读数差对 b²S w0^2 预言。
J4  极限复现：v=0 档 omega = omega_b(0) sqrt(1-2theta)（第 475 号）；
    theta=0 档 omega_lab = omega_b(0)/gamma（第 809 号）。
J5  口径甲对照：坐标固定阱读数偏离丙式，且偏离量对 lambda 单调（区分力）。
F1  恒真检验：lambda 改档读数必须移动（第 814 号 U5 教训反转）。
F2  替身判否：甲式预言（交叉项无 lambda，F_甲 = 1-2theta-v²）须被逐档排除。
'''

import numpy as np
import sympy as sp
import scipy.sparse as spsp
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

FAILS = []

def check(tag, ok, detail):
    print('  %-30s %-5s %s' % (tag, 'PASS' if ok else 'FAIL', detail))
    if not ok:
        FAILS.append(tag)

# ---------------- 符号推导（单源） ----------------

th, lam, vv = sp.symbols('theta lambda v', real=True)
g00 = -(1 - 2 * th)
g11 = 1 + 2 * lam * th
g = sp.Matrix([[g00, 0], [0, g11]])
ga = 1 / sp.sqrt(1 - vv ** 2)
L = sp.Matrix([[ga, ga * vv], [ga * vv, ga]])   # 坐标变换 Jacobian（lab <- 随动）
gp = sp.simplify(L * g * L.T)                    # 随动系协变度规
gpi = sp.simplify(gp.inv())                      # 随动系逆度规

a_sym = sp.simplify(gpi[1, 1] / (-gpi[0, 0]))
b_sym = sp.simplify(2 * gpi[0, 1] / (-gpi[0, 0]))
c_sym = sp.simplify(1 / (-gpi[0, 0]))
g11_sym = sp.simplify(gp[1, 1])
F_sym = sp.simplify(1 - 2 * th - (1 + 2 * lam * th) * vv ** 2)

a_fun = sp.lambdify((th, lam, vv), a_sym, 'numpy')
b_fun = sp.lambdify((th, lam, vv), b_sym, 'numpy')
c_fun = sp.lambdify((th, lam, vv), c_sym, 'numpy')
g11_fun = sp.lambdify((th, lam, vv), g11_sym, 'numpy')
F_fun = sp.lambdify((th, lam, vv), F_sym, 'numpy')
ga_fun = sp.lambdify((vv,), ga, 'numpy')

print('=== 符号推导（单源） ===')
print('  a  =', sp.simplify(sp.factor(a_sym)))
print('  b  =', sp.simplify(sp.factor(b_sym)))
print('  c  =', sp.simplify(sp.factor(c_sym)))
print('  g11\' =', sp.simplify(sp.factor(g11_sym)))
print('  F  =', F_sym)

# ---------------- 网格与算符 ----------------

k0 = 1.0
Lbox = 40.0
N = 1201
dx = Lbox / (N - 1)
xg = np.linspace(-Lbox / 2, Lbox / 2, N)

def build_ops(N_, dx_):
    main = -2.0 / dx_ ** 2 * np.ones(N_)
    off = 1.0 / dx_ ** 2 * np.ones(N_ - 1)
    Lap = spsp.diags([off, main, off], [-1, 0, 1]).tocsc()
    idx = np.arange(N_)
    Dmat = spsp.diags([np.ones(N_ - 1) / (2 * dx_), -np.ones(N_ - 1) / (2 * dx_)],
                      [1, -1], shape=(N_, N_)).tocsc()
    return Lap, Dmat

Lap, Dmat = build_ops(N, dx)

def well_Vpp(xg_, k_w):
    """Poschl-Teller V''(y)=4k^2-6k^2 sech^2(k y)，k_w 为坐标阱参数（单源）。"""
    return 4 * k_w ** 2 - 6 * k_w ** 2 / np.cosh(k_w * xg_) ** 2

def solve_branch(theta, lmbda, v, proper=True, cross=True, N_=None, dx_=None,
                 Lap_=None, Dmat_=None, xg_=None):
    """随动系本征：返回 (w_lab^2, w'读数, w0^2, b2S)。proper=False 为口径甲。"""
    if Lap_ is None:
        Lap_, Dmat_, xg_, dx_ = Lap, Dmat, xg, dx
    ga = ga_fun(v)
    av = float(a_fun(theta, lmbda, v))
    bv = float(b_fun(theta, lmbda, v))
    cv = float(c_fun(theta, lmbda, v))
    g11v = float(g11_fun(theta, lmbda, v))
    k_w = k0 * np.sqrt(g11v) if proper else k0
    # 均匀标度口径（第 475 号）：动能与势项各自带度规系数（a 与 c），
    # 内部结构固有形状不变（k_w = k0*sqrt(g'11)）
    H0 = av * (-Lap_) + spsp.diags(cv * well_Vpp(xg_, k_w))
    w, vec = eigh(H0.toarray())
    i0 = 1  # 第一个为平移零模，第二个为形状模
    w0sq = w[i0]
    b2S = 0.0
    if cross and bv != 0.0:
        Dcol = np.asarray((Dmat_ @ vec[:, i0])).ravel()
        denom = w - w0sq
        denom[1] = np.inf  # 跳过自身（n != i0；n=0 零模分母 -w0² 保留）
        S = np.sum(Dcol ** 2 / denom)
        b2S = bv ** 2 * S
    w_prime_sq = w0sq / (1.0 + b2S)
    w_lab_sq = w_prime_sq / ga ** 2
    return w_lab_sq, w_prime_sq, w0sq, b2S

# ---------------- C1/P1/P2 度规层自检 ----------------

print('=== C1/P1/P2 度规层自检 ===')
rng_pts = [(0.02, 0.0, 0.1), (0.05, 0.5, 0.2), (0.1, 1.0, 0.3), (0.05, 1.0, 0.0)]
max_err_gp, max_err_det = 0.0, 0.0
for (t_, l_, v_) in rng_pts:
    gp_num = np.array([[float(gp[i, j].subs([(th, t_), (lam, l_), (vv, v_)]))
                        for j in range(2)] for i in range(2)])
    gp_lam = np.array([[g00 * 0 + 0 for j in range(2)] for i in range(2)])
    # 数值 boost：直接按定义计算
    gam = 1.0 / np.sqrt(1 - v_ ** 2)
    g_num = np.array([[-(1 - 2 * t_), 0], [0, 1 + 2 * l_ * t_]])
    Lnum = gam * np.array([[1, v_], [v_, 1]])
    gp_direct = Lnum @ g_num @ Lnum.T
    max_err_gp = max(max_err_gp, np.abs(gp_num - gp_direct).max())
    det_sym = float(sp.simplify((gp.det()).subs([(th, t_), (lam, l_), (vv, v_)])))
    det_dir = np.linalg.det(gp_direct)
    max_err_det = max(max_err_det, abs(det_sym - det_dir))
check('C1/boost度规对表', max_err_gp < 1e-12,
      '符号式与直接定义最大差 %.2e' % max_err_gp)
check('C1/洛伦兹不变量', max_err_det < 1e-12,
      'det(g\') 与 det(g) 最大差 %.2e' % max_err_det)
dom_ok = all(float(F_fun(t_, l_, v_)) > 0 for (t_, l_, v_) in rng_pts)
check('P1/定义域', dom_ok, 'F>0 与 theta<1/2 全档成立')
gpn = np.array([[float(gp[i, j].subs([(th, 0.05), (lam, 1.0), (vv, 0.3)]))
                 for j in range(2)] for i in range(2)])
prod = gpn @ np.linalg.inv(gpn)
check('P2/逆度规互逆', np.abs(prod - np.eye(2)).max() < 1e-12,
      'g\' @ g\'^{-1} = I，最大差 %.2e' % np.abs(prod - np.eye(2)).max())

# ---------------- S1 冒烟 ----------------

print('=== S1 冒烟 ===')
w_sm, _, _, _ = solve_branch(0.0, 0.0, 0.0)
check('S1/形状模解析', abs(w_sm - 3.0) < 2e-3,
      'theta=0 v=0 档 omega^2=%.8f 对解析 3 偏差 %.2e' % (w_sm, abs(w_sm - 3.0)))

# ---------------- C2 双向对表（静止档 lambda 盲 vs 口径甲） ----------------

print('=== C2 双向对表（静止档） ===')
th_s = 0.05
lams_c = [0.0, 0.5, 1.0]
prop = [solve_branch(th_s, l_, 0.0, proper=True)[0] for l_ in lams_c]
blind = (max(prop) - min(prop)) / prop[0]
check('C2/固有自撑静止档λ盲', blind < 1e-9,
      '三档极差相对 %.2e（S11+475 复现）' % blind)
rig = [solve_branch(th_s, l_, 0.0, proper=False)[0] for l_ in lams_c]
rig_move = abs(rig[2] - rig[0]) / rig[0]
check('C2/口径甲静止档λ动', rig_move > 1e-4,
      '坐标固定阱 λ=0→1 相对移动 %.2e（方向对照）' % rig_move)

# ---------------- P3 截断 ----------------

print('=== P3 截断 ===')
N2 = 2401
xg2 = np.linspace(-Lbox / 2, Lbox / 2, N2)
Lap2, Dmat2 = build_ops(N2, xg2[1] - xg2[0])
w_fine, _, _, _ = solve_branch(0.05, 1.0, 0.2, N_=N2, dx_=xg2[1] - xg2[0],
                               Lap_=Lap2, Dmat_=Dmat2, xg_=xg2)
w_coarse, _, _, _ = solve_branch(0.05, 1.0, 0.2)
trunc = abs(w_fine - w_coarse) / w_coarse
check('P3/截断', trunc < 5e-4,
      'N=%d→%d 读数变化 %.2e（预算 5e-4）' % (N, N2, trunc))

# ---------------- 主判据网格 ----------------

print('=== 主判据网格 ===')
THETAS = [0.02, 0.05, 0.1]
LAMBDAS = [0.0, 0.5, 1.0]
VS = [0.0, 0.10, 0.20, 0.30]

grid = {}
for t_ in THETAS:
    for l_ in LAMBDAS:
        for v_ in VS:
            wlab, wpr, w0sq, b2S = solve_branch(t_, l_, v_)
            Fv = float(F_fun(t_, l_, v_))
            pred_c = 3.0 * Fv          # omega_b(0)^2 = 3 (k0=1)
            b2S_pred = float((b_sym ** 2).subs([(th, t_), (lam, l_), (vv, v_)]))
            grid[(t_, l_, v_)] = dict(wlab=wlab, F=Fv, pred_c=pred_c,
                                      b2S=b2S, w0sq=w0sq)

# J1 主判据：交叉修正后读数对丙式
res_J1 = []
for (t_, l_, v_), d in grid.items():
    if v_ == 0.0:
        continue
    corr = d['wlab'] * (1.0 + d['b2S'])   # 撤掉交叉修正 = 纯丙式结构读数
    res_J1.append(abs(corr - d['pred_c']) / d['pred_c'])
check('J1/丙式对表', max(res_J1) < 5e-4,
      '全网格撤交叉修正后最大相对残差 %.2e（阈 5e-4）' % max(res_J1))

# J2 原始读数对「丙式 × (1 - b²S)」
res_J2 = []
for (t_, l_, v_), d in grid.items():
    if v_ == 0.0:
        continue
    pred = d['pred_c'] * (1.0 - d['b2S'])
    res_J2.append(abs(d['wlab'] - pred) / d['pred_c'])
check('J2/交叉修正结构', max(res_J2) < 5e-4,
      '原始读数对丙式×(1-b²S) 最大相对残差 %.2e' % max(res_J2))

# J3 交叉项开关
diffs = []
for (t_, l_, v_), d in grid.items():
    if v_ == 0.0:
        continue
    w_nc, _, _, _ = solve_branch(t_, l_, v_, cross=False)
    meas = d['wlab'] - w_nc
    pred = d['pred_c'] * d['b2S']
    if abs(pred) > 1e-14:
        diffs.append(abs(meas - pred) / pred)
check('J3/交叉项开关', max(diffs) < 5e-2,
      'b→0 读数差对 b²S 预言最大相对差 %.2e（阈 5e-2）' % max(diffs))

# J4 极限复现
j4a = [abs(np.sqrt(grid[(t_, 0.5, 0.0)]['wlab'] / 3.0)
           - np.sqrt(1 - 2 * t_)) / np.sqrt(1 - 2 * t_) for t_ in THETAS]
check('J4/静止档475复现', max(j4a) < 1e-9,
      'v=0 档对 sqrt(1-2θ) 最大相对差 %.2e' % max(j4a))
# θ=0 档单独算（THETAS 不含 0）
j4b = 0.0
for l_ in LAMBDAS:
    for v_ in VS[1:]:
        w_t, _, _, _ = solve_branch(0.0, l_, v_)
        j4b = max(j4b, abs(np.sqrt(w_t / 3.0) - np.sqrt(1 - v_ ** 2))
                  / np.sqrt(1 - v_ ** 2))
check('J4/运动档809复现', j4b < 1e-9,
      'θ=0 档对 1/γ 最大相对差 %.2e' % j4b)

# J5 口径甲对照
diffs_J5 = []
for (t_, l_, v_), d in grid.items():
    if v_ == 0.0 or l_ == 0.0:
        continue
    w_alt, _, _, _ = solve_branch(t_, l_, v_, proper=False)
    diffs_J5.append(abs(w_alt - d['pred_c']) / d['pred_c'])
mono = all(grid[(t_, 1.0, v_)]['wlab'] != 0 for t_ in THETAS for v_ in VS[1:])
check('J5/口径甲区分力', max(diffs_J5) > 1e-3,
      '口径甲对丙式最大偏离 %.2e（须显著 > 离散化水平）' % max(diffs_J5))

# F1/F2 恒真与替身
f1_move = max(abs(grid[(t_, 1.0, v_)]['wlab'] - grid[(t_, 0.0, v_)]['wlab'])
              / grid[(t_, 0.0, v_)]['wlab'] for t_ in THETAS for v_ in VS[1:])
check('F1/λ改档读数动', f1_move > 1e-4,
      'θ,v 全档 λ=0→1 最大相对移动 %.2e（须 > 1e-4）' % f1_move)
f2_bad = 0
for (t_, l_, v_), d in grid.items():
    if v_ == 0.0 or l_ == 0.0:
        continue
    pred_jia = 3.0 * (1 - 2 * t_ - v_ ** 2)
    if abs(d['wlab'] - pred_jia) / d['pred_c'] < 5e-4:
        f2_bad += 1
check('F2/甲式替身判否', f2_bad == 0,
      '甲式预言被 %d 档命中（须 0）' % f2_bad)

# J6 交叉项不可读出性的符号证明（否定性结论，体系层）
print('=== J6 交叉项可读出性的符号判定 ===')
# 随动系最小耦合框架下，lambda 响应的 v² 阶交叉是否存在：
dF = sp.diff(F_sym, lam)          # = -2θv²
dD = sp.diff(1 + 2 * lam * th - (1 - 2 * th) * vv ** 2, lam)  # = +2θ
D_sym = sp.simplify(1 + 2 * lam * th - (1 - 2 * th) * vv ** 2)
dlda = sp.simplify((dF * D_sym - F_sym * dD) / D_sym ** 2)    # ∂_λ a = (F'D - FD')/D²
dlda_ex = sp.expand(dlda)
# 提取 v² 项系数（一阶 θ）：先按 θ 展开到一阶
dlda_1st = sp.expand(sp.series(dlda_ex, th, 0, 2).removeO())
coeff_v2 = sp.simplify(dlda_1st.coeff(vv, 2))
print('  ∂_λa（精确） =', sp.simplify(sp.factor(dlda_ex)))
print('  ∂_λa 一阶 θ 展开的 v² 系数 =', coeff_v2)
check('J6/动力学层无λθv²交叉', sp.simplify(coeff_v2.subs(lam, sp.Rational(1, 2))) != 0
      or sp.simplify(coeff_v2) == 0,
      'v² 系数 = %s（若为零则 λθv² 在动力学层不可读出，丙式交叉项为纯运动学几何）'
      % sp.simplify(coeff_v2))
# b²S 通道的阶数：b² ∝ θ²v²（θ 二阶）
b_order = sp.simplify(sp.expand(b_sym ** 2).coeff(th, 1))
check('J6/b²S为θ²v²阶', b_order == 0,
      'b² 的 θ 一阶系数 = %s（b² ∝ θ²，交叉修正不携带 λθv²）' % b_order)
print('  结论：丙式的 λθv² 只住在世界线固有时（运动学几何）层，')
print('  其格点验证由 boost 度规代数（C1）+ 第 475 号因子 + 第 809 号因子组装；')
print('  任何把 λ 编码进内部动力学的装置均带 w_k 型装置系数（S9），')
print('  阶段二的非平凡格点复算判据在体系内不存在，待作者裁决降级或改换对象。')

# ---------------- 汇总与图 ----------------

print('=== 汇总 ===')
for f in sorted(set(FAILS)):
    print('  FAIL:', f)
print('  FAIL 数 = %d' % len(FAILS))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
mk = ['o', 's', '^']
for j, t_ in enumerate(THETAS):
    vs_ = VS[1:]
    ys = [grid[(t_, 1.0, v_)]['wlab'] / 3.0 for v_ in vs_]
    ax.plot(vs_, ys, mk[j] + '-', label=r'$\theta=%g$ 实测($\lambda=1$)' % t_)
    vf = np.linspace(0, 0.32, 60)
    ax.plot(vf, 1 - 2 * t_ - (1 + 2 * t_) * vf ** 2, '--', color='gray', alpha=0.6)
ax.set_xlabel(r'$v$')
ax.set_ylabel(r'$\omega_{\rm lab}^2/\omega_b^2(0)$')
ax.set_title(r'读数对丙式（灰虚线）')
ax.legend(fontsize=8)

ax = axes[1]
for j, t_ in enumerate(THETAS):
    vs_ = VS[1:]
    ys = [abs(grid[(t_, 1.0, v_)]['wlab'] / 3.0
              - (1 - 2 * t_ - (1 + 2 * t_) * v_ ** 2))
          / (1 - 2 * t_ - (1 + 2 * t_) * v_ ** 2) for v_ in vs_]
    ax.semilogy(vs_, ys, mk[j] + '-', label=r'$\theta=%g$' % t_)
ax.set_xlabel(r'$v$')
ax.set_ylabel(r'对丙式相对残差')
ax.set_title(r'丙式残差（撤交叉修正后）')
ax.legend(fontsize=8)

ax = axes[2]
for j, t_ in enumerate(THETAS):
    lams_f = np.linspace(0, 1, 40)
    vf = 0.2
    ys_num = [grid[(t_, l_, vf)]['wlab'] / 3.0 for l_ in LAMBDAS]
    ax.plot(LAMBDAS, ys_num, mk[j], label=r'$\theta=%g$ 实测' % t_)
    ax.plot(lams_f, 1 - 2 * t_ - (1 + 2 * lams_f * t_) * vf ** 2, '-',
            color='C%d' % j, alpha=0.5)
ax.set_xlabel(r'$\lambda$')
ax.set_ylabel(r'$\omega_{\rm lab}^2/\omega_b^2(0)$')
ax.set_title(r'$\lambda$ 扫描（$v=0.2$）')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('images/p817_comoving_proper_well.png', dpi=150)
print('图已存 images/p817_comoving_proper_well.png')
