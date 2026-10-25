"""源侧归属判据：尘埃档三种定标供源的 O(v^2) 系数判别（判据第 822 号）。

问题（判据设计：内部草稿/判据设计-源侧归属判据：尘埃档三种定标供源的
O(v^2)系数判别（第822号））：第十八笔把第 815 号的 GR-库内差额归给内压 3p，
按气体情形算（所需系数 3/2 = 动质量份 1/2 + 内压份 1）。尘埃 p=0，内压份为
零；若尘埃档 T00 与 T00+Tii 给出同一读数，那句归因就要改述。

装置：第 815 号稳态谱解（FFT 泊松）。晶格系稳态尾迹方程
  a^2*Theta_xixi + Theta_yy + Theta_zz = -s,   a^2 = 1 - beta^2
闭式 Theta = gamma*s0 / (4*pi*sqrt(gamma^2*xi^2 + rho^2))。
装置自带几何因子 gamma（delta 函数 Jacobian + 坐标缩放），源强 s0 是纯定标。

口径（源强侧系数）：
  读数比值 R(beta) = 横向峰值(beta)/横向峰值(0)，1/L 两点外推（L=128,256）
  源强侧读数 = R(beta)/gamma(beta)，净掉几何因子
六档定标（统一从通用式 T00+Tii = T00*(1 + tii_ratio) 出发）：
  T00           s0*gamma^2           闭式 gamma^2          系数 1  （核心）
  T00+Tii 共动  s0*gamma^2*(1+0)     闭式 gamma^2          系数 1  （核心）
                （共动系读法：Tii 份只认内压，尘埃 p=0 给 0）
  J0            s0*gamma             闭式 gamma            系数 1/2（核心）
  T00+Tii 晶格  s0*gamma^2*(1+b^2)   闭式 gamma^2(1+b^2)   系数 2  （替身 A）
                （晶格系分量读法：Tii = gamma^2*beta^2，动能流应力，非内压）
  静质量        s0*1                 闭式 1                系数 0  （替身 B，
                即第 815 号原档：定标固定，读数增长全部来自几何）
  GR 对表       s0*gamma(1+b^2)      闭式 gamma(1+b^2)     系数 3/2（对表档）

判读：核心三档预期系数 1、1、1/2。若 C2 与 C3 同读数（尘埃档 T00 与
T00+Tii 共动系恒等）且 C4 给 1/2，则「缺 3p」在尘埃档无独立对象，第十八笔
的气体归因须改述；替身 A（系数 2）被分离证明判据有区分力。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

H = 1.0
S0 = 1.0
B_DIST = 6.0
SIZES = (128, 256)
SIZES_FINE = (256, 512)
BETAS = [0.2, 0.4, 0.6, 0.8]
BETAS_REPORT = [0.9, 0.99]
OUT = 'images/p822_source_convention_dust.png'

MODES = ['T00', 'TJ_comoving', 'J0', 'TJ_lattice', 'M', 'GR']
MODE_LABEL = {
    'T00': r'$T_{00}$ 档（$\gamma^2$）',
    'TJ_comoving': r'$T_{00}+T_{ii}$ 共动系读法（尘埃 $T_{ii}=0$）',
    'J0': r'$J^0$ 档（$\gamma$）',
    'TJ_lattice': r'$T_{00}+T_{ii}$ 晶格系读法（替身 A）',
    'M': r'静质量档（替身 B）',
    'GR': r'GR 对表档（$\gamma(1+\beta^2)$）',
}
TOL = 0.02


def gamma_of(b):
    return 1.0 / np.sqrt(1.0 - b ** 2)


def tii_ratio(mode, beta):
    """应力迹与 T00 之比的两种读法（尘埃档）。

    共动系读法：Tii 份只认内压，尘埃 p=0 给 0。
    晶格系分量读法：Tii = gamma^2*beta^2（动能流应力），比值 beta^2。
    """
    if mode == 'TJ_comoving':
        return 0.0
    if mode == 'TJ_lattice':
        return beta ** 2
    raise ValueError(mode)


def s0_factor(mode, beta):
    """各档源强定标因子 s0(beta)/s0(0)。"""
    g = gamma_of(beta)
    if mode in ('TJ_comoving', 'TJ_lattice'):
        return g ** 2 * (1.0 + tii_ratio(mode, beta))
    if mode == 'T00':
        return g ** 2
    if mode == 'J0':
        return g
    if mode == 'M':
        return 1.0
    if mode == 'GR':
        return g * (1.0 + beta ** 2)
    raise ValueError(mode)


CLOSURE = {
    'T00': lambda b: gamma_of(b) ** 2,
    'TJ_comoving': lambda b: gamma_of(b) ** 2,
    'J0': lambda b: gamma_of(b),
    'TJ_lattice': lambda b: gamma_of(b) ** 2 * (1.0 + b ** 2),
    'M': lambda b: 1.0 + 0.0 * b,
    'GR': lambda b: gamma_of(b) * (1.0 + b ** 2),
}


def solve_steady(beta, N, s0=S0):
    L = N * H
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=H)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij')
    src = np.zeros((N, N, N))
    src[0, 0, 0] = s0 / H ** 3
    S = np.fft.fftn(src)
    a2 = 1.0 - beta ** 2
    den = a2 * KX ** 2 + KY ** 2 + KZ ** 2
    den[0, 0, 0] = 1.0
    th = np.real(np.fft.ifftn(S / den))
    x = np.arange(N) * H
    x = np.where(x > L / 2, x - L, x)
    o = np.argsort(x)
    return th[np.ix_(o, o, o)], x[o]


def idx(x, val):
    return int(np.argmin(np.abs(x - val)))


def lateral_peak(th, x, b=B_DIST):
    """横向峰值：xi=0 切片，沿 y 轴 rho=b（整格点，第 815 号同位）。"""
    return th[idx(x, 0.0), idx(x, float(b)), idx(x, 0.0)]


def extrap(beta, mode, sizes=SIZES):
    """1/L 两点线性外推（r=2，同格距变盒长）：v_inf = 2*v2 - v1。"""
    vals = {}
    for N in sizes:
        th, x = solve_steady(beta, N, s0=S0 * s0_factor(mode, beta))
        vals[N] = lateral_peak(th, x)
    n1, n2 = sizes
    return 2.0 * vals[n2] - vals[n1]


print('=' * 78)
print('判据 C1：装置回归（静态锚复现第 815 号 S1 的登记偏差）')
th0, x0 = solve_steady(0.0, SIZES[-1])
DEV815 = {1.0: 0.041, 3.0: 0.0025}   # 第 815 号 S1 登记偏差（r=1 与 r=3 锚位）
c1a = 0.0
for r in [1.0, 2.0, 3.0, 4.0]:
    num = th0[idx(x0, 0.0), idx(x0, r), idx(x0, 0.0)]
    ref = S0 / (4 * np.pi * r)
    dev = abs(num / ref - 1)
    if r in DEV815:
        c1a = max(c1a, abs(dev / DEV815[r] - 1))
        tag = f'复现 815 S1（{DEV815[r]:g}），复现偏差 {abs(dev / DEV815[r] - 1):.2%}'
    else:
        tag = '偶数格交替偏差，离散格林函数近场伪影，只登记'
    print(f'  静态锚 r={r:>4.1f}  谱解={num:>12.8f}  连续={ref:>12.8f}  '
          f'偏差={dev:>10.3e}  {tag}')
print(f'  C1a 复现偏差最大 {c1a:.2%} -> {"PASS" if c1a < 0.05 else "FAIL"}（一致带 5%）')

base = extrap(0.0, 'T00')
print(f'  外推静态基准（xi=0, rho={B_DIST:g}）= {base:.10f}')
geo = {b: extrap(b, 'M') / base for b in BETAS}
for b in BETAS:
    print(f'  几何档（静质量替身）beta={b:.1f}  R={geo[b]:.6f}  '
          f'R/gamma-1={geo[b] / gamma_of(b) - 1:>10.3e}')
c1b = max(abs(geo[b] / gamma_of(b) - 1) for b in BETAS)
print(f'  C1b 几何档 R/gamma 对 1 最大偏差 {c1b:.3e} -> '
      f'{"PASS" if c1b < TOL else "FAIL"}（阈 2%，兼替身 B 对表）')

print()
print('=' * 78)
print('六档读数（1/L 外推，源强侧 = R/gamma）')
R = {mode: {} for mode in MODES}
for mode in MODES:
    assert abs(s0_factor(mode, 0.0) - 1.0) < 1e-15, '定标因子在 beta=0 须为 1'
    for b in BETAS + BETAS_REPORT:
        R[mode][b] = extrap(b, mode) / base
SREAD = {mode: {b: R[mode][b] / gamma_of(b) for b in R[mode]} for mode in MODES}
hdr = '  ' + f"{'beta':>5}" + ''.join(f"{m:>13}" for m in MODES) + '   （总读数 R）'
print(hdr)
for b in BETAS + BETAS_REPORT:
    print('  ' + f'{b:>5.2f}' + ''.join(f'{R[m][b]:>13.6f}' for m in MODES))
hdr = '  ' + f"{'beta':>5}" + ''.join(f"{m:>13}" for m in MODES) + '   （源强侧 R/gamma）'
print(hdr)
for b in BETAS + BETAS_REPORT:
    print('  ' + f'{b:>5.2f}' + ''.join(f'{SREAD[m][b]:>13.6f}' for m in MODES))

print()
print('=' * 78)
print('判据 C2 至 C5：源强侧对闭式全档逐点对表（判定档 beta=0.2 至 0.8）')


def table_dev(mode, betas):
    cl = CLOSURE[mode]
    return max(abs(SREAD[mode][b] / cl(b) - 1) for b in betas)


c2 = table_dev('T00', BETAS)
print(f'  C2  T00 档 对 gamma^2        最大偏差 {c2:.3e} -> '
      f'{"PASS" if c2 < TOL else "FAIL"}（系数 1）')

c3_id = all(R['TJ_comoving'][b] == R['T00'][b] for b in BETAS + BETAS_REPORT)
c3 = table_dev('TJ_comoving', BETAS)
print(f'  C3  T00+Tii 共动系档 与 T00 档逐位同：{c3_id}；'
      f'对 gamma^2 最大偏差 {c3:.3e} -> '
      f'{"PASS" if c3 < TOL and c3_id else "FAIL"}（尘埃 Tii=0 恒等式，系数 1）')

c4 = table_dev('J0', BETAS)
print(f'  C4  J0 档 对 gamma           最大偏差 {c4:.3e} -> '
      f'{"PASS" if c4 < TOL else "FAIL"}（系数 1/2）')

c5 = table_dev('TJ_lattice', BETAS)
sep = {b: CLOSURE['TJ_lattice'](b) / CLOSURE['T00'](b) - 1 for b in (0.6, 0.8)}
print(f'  C5  替身 A（晶格系分量） 对 gamma^2(1+beta^2) 最大偏差 {c5:.3e} -> '
      f'{"PASS" if c5 < TOL else "FAIL"}（系数 2）')
print(f'      与 gamma^2 的理论分离：beta=0.6 档 {sep[0.6]:.1%}、'
      f'beta=0.8 档 {sep[0.8]:.1%}（门槛 30%）')
c5_sep = min(sep.values()) > 0.30

print()
print('=' * 78)
print('判据 C6：恒真检验——boost 不变替身（R 恒 1）须被核心档分离')
r60 = {m: R[m][0.6] for m in ('T00', 'TJ_comoving', 'J0')}
for m, v in r60.items():
    print(f'  {m:<14} R(beta=0.6)={v:.6f}  分离 {v:.2f} 倍')
c6 = min(r60.values()) >= 1.25
print(f'  C6 {"PASS" if c6 else "FAIL"}（最小分离 {min(r60.values()):.3f} 倍，'
      f'门槛 1.25 倍，第 815 号 S6 同款）')

print()
print('=' * 78)
print('判据 C7：收敛与协议审计')
print('  （a）细档复测：L=256/512 外推，核心三档源强侧对闭式')
fine = {}
for m in ('T00', 'TJ_comoving', 'J0'):
    for b in (0.6, 0.8):
        rf = extrap(b, m, SIZES_FINE) / base
        fine[(m, b)] = rf / gamma_of(b)
        d = abs(fine[(m, b)] / CLOSURE[m](b) - 1)
        print(f'  {m:<14} beta={b:.1f}  源强侧细档={fine[(m, b)]:.6f}  '
              f'闭式={CLOSURE[m](b):.6f}  偏差={d:.3e}')
c7a = max(abs(v / CLOSURE[m](b) - 1) for (m, b), v in fine.items())
print(f'  C7a 最大偏差 {c7a:.3e} -> {"PASS" if c7a < TOL else "FAIL"}（阈 2%）')
print('  （b）低档表观系数 c(0.2)=(SREAD-1)/beta^2 对闭式系数')
TRUE_COEF = {'T00': 1.0, 'TJ_comoving': 1.0, 'J0': 0.5}
c7b_rows = []
for m, tc in TRUE_COEF.items():
    c_app = (SREAD[m][0.2] - 1.0) / 0.2 ** 2
    dev = abs(c_app / tc - 1)
    c7b_rows.append(dev)
    print(f'  {m:<14} c(0.2)={c_app:.6f}  真值={tc:.1f}  偏差={dev:.2%}')
c7b = max(c7b_rows)
print(f'  C7b 最大偏差 {c7b:.2%} -> {"PASS" if c7b < 0.08 else "FAIL"}'
      f'（阈 8%，容差来自 gamma 展开四阶项 beta^2 量级）')
print('  （c）三窗口线性拟合截距（协议审计，不作判定线）：')
for m in ('T00', 'J0'):
    line = f'  {m:<14}'
    for win in (0.4, 0.6, 0.8):
        bs = [b for b in BETAS if b <= win]
        A = np.vstack([np.ones(len(bs)), [b ** 2 for b in bs]]).T
        y = np.array([SREAD[m][b] for b in bs])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        line += f'  C(win<={win})={coef[1]:.4f}'
    print(line)

print()
print('=' * 78)
print('判据 C8：GR 对表档——源补 gamma(1+beta^2) 后总读数对 gamma^2(1+beta^2)')
c8_rows = []
for b in BETAS:
    gr_tot = R['GR'][b]
    gr_exp = gamma_of(b) ** 2 * (1.0 + b ** 2)
    d = abs(gr_tot / gr_exp - 1)
    c8_rows.append((b, d))
    print(f'  beta={b:.1f}  总读数={gr_tot:.6f}  GR 期望={gr_exp:.6f}  偏差={d:.3e}')
for b in BETAS_REPORT:
    gr_tot = R['GR'][b]
    gr_exp = gamma_of(b) ** 2 * (1.0 + b ** 2)
    print(f'  beta={b:.2f}  总读数={gr_tot:.6f}  GR 期望={gr_exp:.6f}  '
          f'偏差={abs(gr_tot / gr_exp - 1):.3e}（报告档）')
c8 = max(d for _, d in c8_rows)
print(f'  C8 最大偏差（判定档）{c8:.3e} -> {"PASS" if c8 < 0.05 else "FAIL"}（阈 5%）')

print()
print('=' * 78)
verdict = [('C1a', c1a < 0.05), ('C1b', c1b < TOL), ('C2', c2 < TOL),
           ('C3', c3 < TOL and c3_id), ('C4', c4 < TOL), ('C5', c5 < TOL and c5_sep),
           ('C6', c6), ('C7a', c7a < TOL), ('C7b', c7b < 0.08), ('C8', c8 < 0.05)]
n_pass = sum(1 for _, ok in verdict if ok)
for name, ok in verdict:
    print(f'  {name}: {"PASS" if ok else "FAIL"}')
print(f'判据 {n_pass}/{len(verdict)} 通过')

# ---------------------------------------------------------------- 出图
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

ax = axes[0]
bs_grid = np.linspace(0.0, 0.99, 200)
styles = {'T00': ('o', 'tab:green'), 'TJ_comoving': ('s', 'tab:blue'),
          'J0': ('^', 'tab:orange'), 'TJ_lattice': ('D', 'tab:red'),
          'M': ('v', 'gray'), 'GR': ('P', 'purple')}
for m in MODES:
    mk, cl = styles[m]
    bs = BETAS if m != 'TJ_comoving' else [0.4, 0.8]
    ax.plot(bs, [SREAD[m][b] for b in bs], mk, color=cl,
            label=MODE_LABEL[m], ms=5)
    ax.plot(bs_grid, CLOSURE[m](bs_grid), '-', color=cl, alpha=0.45, lw=1.2)
ax.set_xlabel(r'$\beta$')
ax.set_ylabel(r'源强侧读数 $R/\gamma$')
ax.set_title('(a) 六档源强侧对闭式：核心档 1、1、1/2，替身 2，对表 3/2')
ax.legend(fontsize=7.2)
ax.grid(alpha=0.3)

ax = axes[1]
for m in ('T00', 'J0', 'M'):
    mk, cl = styles[m]
    ax.plot(BETAS, [R[m][b] for b in BETAS], mk + '-', color=cl,
            label=MODE_LABEL[m], ms=5)
ax.plot(bs_grid, gamma_of(bs_grid) ** 2 * (1 + bs_grid ** 2), '--', color='black',
        lw=1.4, label=r'GR 期望 $\gamma^2(1+\beta^2)$')
ax.axhline(1.0, color='gray', ls=':', lw=1.0, label='boost 不变（恒真替身）')
ax.set_xlabel(r'$\beta$')
ax.set_ylabel(r'总读数 $R$（相对静态）')
ax.set_title('(b) 总读数：GR 期望与库内各档的差额位置')
ax.legend(fontsize=7.2)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT, dpi=130)
print(f'图已存 {OUT}')
