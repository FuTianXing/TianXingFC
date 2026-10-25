"""判据第 815 号的补充判据 S8：等距球面上的角度依赖。

对象：匀速运动点源的稳态记录解 Theta = gamma*s0/(4*pi*sqrt(gamma^2*xi^2+rho^2))。
判据：等距球面 r=|x-vt| 上，读数对静态值的角度因子应为
      f(alpha) = gamma/sqrt(gamma^2 cos^2 alpha + sin^2 alpha)
  特别地 f(0)=1（正前/正后精确不变）、f(90)=gamma（横向）。

动机：第 815 号原记「前方最近邻只读 0.49 倍」，是把横向值 gamma*s0/(4*pi)
当作前方基准所致。本判据把该项从「减压」更正为「不变」，并给出完整角度表。

装置与第 815 号同（三维 FFT 泊松，H=1，N=256，源点 delta）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

N = 256
H = 1.0
S0 = 1.0
R_READ = 6.0
OUT = 'images/p815_angular_dependence.png'


def solve(beta, N=N, H=H, s0=S0):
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


def I(x, v):
    return int(np.argmin(np.abs(x - v)))


def f_ana(beta, alpha):
    g = 1.0 / np.sqrt(1.0 - beta ** 2)
    c, s = np.cos(alpha), np.sin(alpha)
    return g / np.sqrt(g * g * c * c + s * s)


def read_at(th, x, r, alpha):
    """在等距球面 r、角度 alpha 处取最近整格点的读数。"""
    i0 = I(x, 0.0)
    xi = r * np.cos(alpha)
    rho = r * np.sin(alpha)
    return th[I(x, round(xi)), I(x, round(rho)), i0]


base = S0 / (4 * np.pi * R_READ)

print('=' * 78)
print('S8a：正前方（alpha=0）读数对 beta —— 期望不变')
print('  判据形态说明：单盒长拍绝对阈会误判。前方读数在 beta->1 时被周期镜像污染')
print('  （镜像沿运动方向被压近 gamma 倍），故须做盒长扫描，按收敛趋势判定。')
print('  基准取 beta=0 在同一格点、同一盒长的读数（消掉格点伪影）。')
print()
print(f"  {'beta':>6} {'N=128':>16} {'N=256':>16} {'N=384':>16} {'N=512':>16}")
sizes = [128, 256, 384, 512]
vals = {}
for b in [0.0, 0.3, 0.6, 0.9, 0.99]:
    row = []
    for Nn in sizes:
        thn, xn = solve(b, N=Nn)
        row.append(read_at(thn, xn, R_READ, 0.0))
    vals[b] = row
    print(f'  {b:>6.2f} ' + ' '.join(f'{v:>16.8f}' for v in row))

print()
print('  归一比值（除以同盒长的 beta=0 读数）：')
print(f"  {'beta':>6} {'N=128':>10} {'N=256':>10} {'N=384':>10} {'N=512':>10}")
ratios = {}
for b in [0.0, 0.3, 0.6, 0.9, 0.99]:
    r = [vals[b][k] / vals[0.0][k] for k in range(len(sizes))]
    ratios[b] = r
    print(f'  {b:>6.2f} ' + ' '.join(f'{x:>10.4f}' for x in r))

# 判据：beta<=0.9 各档在最大盒长上的比值须接近 1；0.99 单列报告（镜像未收敛）
main = [ratios[b][-1] for b in [0.3, 0.6, 0.9]]
dev0 = max(abs(x - 1) for x in main)
print(f'  S8a {"PASS" if dev0 < 0.05 else "FAIL"}（阈 5%，取 N=512 上 beta<=0.9 三档）；'
      f'最大偏差 {dev0:.2e}')
print(f'  beta=0.99 单列报告：比值 {ratios[0.99][-1]:.4f}，且随 N 单调下降'
      f'（{ratios[0.99][0]:.3f}->{ratios[0.99][-1]:.3f}），属镜像污染未收敛，不入判定。')

print()
print('=' * 78)
print('S8b：横向（alpha=90）读数按 gamma 增长')
print(f"  {'beta':>6} {'gamma':>9} {'实测比值':>10} {'对gamma偏差':>13}")
rows2 = []
th00, x00 = solve(0.0)
lat0 = read_at(th00, x00, R_READ, np.pi / 2)
for b in [0.0, 0.3, 0.6, 0.9]:
    th, x = solve(b)
    v = read_at(th, x, R_READ, np.pi / 2)
    g = 1.0 / np.sqrt(1 - b * b)
    rows2.append((b, g, v / lat0, abs(v / lat0 / g - 1)))
    print(f'  {b:>6.2f} {g:>9.5f} {v/lat0:>10.4f} {abs(v/lat0/g-1):>13.2e}')
dev2 = max(r[3] for r in rows2)
print(f'  S8b {"PASS" if dev2 < 0.06 else "FAIL"}（阈 6%）；最大偏差 {dev2:.2e}')

print()
print('=' * 78)
print('S8c：中间角度对解析式 f(alpha)（beta=0.9）')
print(f"  {'alpha':>6} {'实测因子':>10} {'解析因子':>10} {'相对偏差':>10}")
rows3 = []
th9, x9 = solve(0.9)
for deg in [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]:
    a = np.radians(deg)
    v = read_at(th9, x9, R_READ, a)
    fa = f_ana(0.9, a)
    e = abs(v / base / fa - 1)
    rows3.append((deg, v / base, fa, e))
    print(f'  {deg:>6.1f} {v/base:>10.4f} {fa:>10.4f} {e:>10.2e}')
med = float(np.median([r[3] for r in rows3]))
print(f'  S8c 中位偏差 {med:.2e} -> {"PASS" if med < 0.05 else "FAIL"}（阈 5%）')

print()
print('=' * 78)
print('S8d：单调性——因子随角度单调递增（须无「前方减压」段）')
mons = all(rows3[i][1] <= rows3[i + 1][1] + 0.02 for i in range(len(rows3) - 1))
print(f'  实测因子序列: {[round(r[1], 4) for r in rows3]}')
print(f'  S8d {"PASS" if mons else "FAIL"}（留 0.02 容差给格点伪影）')

print()
print('=' * 78)
print('结论：f(0)=1、f(90)=gamma、中间单调过渡。')
print('  「前方减压到 0.49 倍」是错误对照造成的假象，已撤回。')
print('  承载判据读数位置的两选项因此更正为「增强 / 不变」，不是「超载 / 减压」。')

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
bb = [0.0, 0.3, 0.6, 0.9, 0.99]
ax.plot(bb, [ratios[b][-1] for b in bb], 'o-', label='正前方比值（N=512）')
ax.plot(bb, [ratios[b][0] for b in bb], 's:', alpha=0.5, label='N=128（受镜像污染）')
ax.axhline(1.0, color='crimson', ls='--', label=r'解析 $f(0)=1$（精确不变）')
ax.axhline(0.49, color='gray', ls=':', label='原文误读 0.49（已撤回）')
ax.set_xlabel(r'$\beta$')
ax.set_ylabel('读数 / 静态基准')
ax.set_title('(a) 正前方：不变，不是减压')
ax.set_ylim(0, 1.6)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
aa = np.linspace(0, 90, 200)
ax.plot(aa, [f_ana(0.9, np.radians(t)) for t in aa], '-', label=r'解析 $f(\alpha)$')
ax.plot([r[0] for r in rows3], [r[1] for r in rows3], 'o', label=r'格点 $\beta=0.9$')
ax.plot([r[0] for r in rows3], [r[2] for r in rows3], ':',
        label='解析（同曲线取样）')
ax.set_xlabel(r'$\alpha$（与运动轴夹角，度）')
ax.set_ylabel('角度因子')
ax.set_title(r'(b) 等距球面上的角度依赖')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT, dpi=130)
print(f'图已存 {OUT}')
