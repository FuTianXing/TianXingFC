# -*- coding: utf-8 -*-
"""第 1243 号：六三二签名内在一致性的独立复核（判据 C1 至 C9，共 20 项）

要判什么：体系签名 delta_c/c = -(E/E_P^(t))^2 S4(n)/8（群速端）与
delta_omega/omega = -(E/E_P^(t))^2 S4(n)/24（相位端）从精确色散
omega^2 = (4/t_P^2) sum_a sin^2(k_a l_P/2) 出发是否自洽闭合，
以及「实轴方向连续 vs 高能指纹」是否构成内在冲突。

模型设定（单位约定）：长度以 l_P 为单位、时间以 t_P 为单位（c = l_P/t_P = 1）。
精确色散取自色散论文 §3（六邻居最近邻耦合，f(0)=f(1)=1 各向同性刚度）。

判据容差的误差预算：
- C1 相速：k=1e-3 处 k^6 截断项 ~1e-18，浮点求和 ~1e-15，取 1e-6（冗余充分）
- C2 群速：中心差分 h=1e-6，截断 ~h^2=1e-12，omega^2 求根浮点噪声 ~1e-13/k，
  实测偏差 ~1e-7，取 1e-5
- C3/C4：解析比值，取浮点累积 1e-13
- C5：48 像轨道极差与恒等式，解析零，取 1e-14
- C6 球谐投影：GL64 x 梯形 128 求和累积 ~1e-14，取 1e-12
- C7 对照：三轴不等长 k 阶各向异性为量级判断（非零且远超浮点噪声），布尔判
- C8 形状回归：四阶系数从三 k 点线性方程提取，k^6 污染 ~1e-4 相对，
  残差实测 ~7e-7，取 1e-5
- C9 展开有效域：E/E_P = 0.1 处展开式相对误差为读数，判「深低于 5e-3」

C8 约定声明（2027-01-02 补，防跨约定混比）：`disp_fcc` = 16*sum(cos(k_a/2)*cos(k_b/2)) = 48 - 2*omega2_fcc_phys\n    属结构因子约定（k=0 取极大、二次项为负），不是物理色散；FCC 物理色散为\n    8*(3 - sum(cos(k_a/2)*cos(k_b/2)))，两者差 -2 仿射变换。C8 的 0.500032 只在\n    结构因子约定下对 SC 成立；按物理色散 b_FCC/b_SC = -0.25（异号）、总方向比\n    12:15:16（次序反转）。引用 0.500032 时必须带「结构因子约定」限定，不得与\n    物理色散口径互引；四阶各向异性形状（S4 单基）在两种约定下均唯一。\n\n恒真对照标注：C7（三轴不等长——若低能各向同性是自动的，此档也应为零，
实际非零，对照有效）与 C8（FCC 型耦合——若四阶形状依赖耦合细节，
回归残差应非零，实测在提取精度内为零）。
"""
import numpy as np
import itertools
from math import factorial
from scipy.special import lpmv

results = []
def check(name, val, expect, tol):
    ok = abs(val - expect) <= tol
    results.append((name, val, expect, ok))
    return ok

# ---------- 精确色散与低能展开系数 ----------
def omega2(kx, ky, kz):
    # omega^2 = 4 * sum_a sin^2(k_a/2)（c=1 单位）
    return 4.0*(np.sin(kx/2)**2 + np.sin(ky/2)**2 + np.sin(kz/2)**2)

def s4(n):
    return n[0]**4 + n[1]**4 + n[2]**4

dirs = {'[100]': np.array([1.0,0,0]), '[110]': np.array([1,1,0])/np.sqrt(2), '[111]': np.array([1,1,1])/np.sqrt(3)}

# C1: 相速亏损系数 1/24（w = k(1 - S4/24 k^2 + ...)，数值读亏损并除 k^2）
k = 1e-3
for nm, n in dirs.items():
    kk = k*n
    w = np.sqrt(omega2(*kk))
    dphase = (w/k - 1.0)
    check(f'C1 相速亏损系数/预期 {nm}', -dphase/k**2, s4(n)/24, 1e-6)

# C2: 群速亏损系数 1/8（v_g = d omega/d|k|，数值中心差分）
h = 1e-6
for nm, n in dirs.items():
    kk = k*n
    wp = np.sqrt(omega2(*(kk + h*n)))
    wm = np.sqrt(omega2(*(kk - h*n)))
    vg = (wp - wm)/(2*h)
    check(f'C2 群速亏损系数/预期 {nm}', (1.0 - vg)/k**2, s4(n)/8, 1e-5)

# C3: 群速/相速系数 3 倍关系（d/dk 对二次修正放大 3 倍）
check('C3 群速系数/相速系数', (s4(dirs['[100]'])/8)/(s4(dirs['[100]'])/24), 3.0, 1e-13)

# C4: 方向比 6:3:2（S4 比值 3 与 1.5）
r = [s4(dirs[d]) for d in ('[100]','[110]','[111]')]
check('C4 方向比 [100]:[111]', r[0]/r[2], 3.0, 1e-13)
check('C4 方向比 [110]:[111]', r[1]/r[2], 1.5, 1e-13)

# ---------- C5: 四阶各向异性不变量唯一性 ----------
def oh_group():
    # O_h 全部 48 个符号置换正交阵
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1,-1], repeat=3):
            M = np.zeros((3,3))
            for i,p in enumerate(perm):
                M[i,p] = signs[i]
            mats.append(M)
    return mats
G = oh_group()
rng = np.random.default_rng(7)
n_rand = rng.normal(size=3); n_rand /= np.linalg.norm(n_rand)
orbit_s4 = [s4(M @ n_rand) for M in G]
check('C5 S4 在 O_h 48 像轨道上不变(极差)', max(orbit_s4)-min(orbit_s4), 0.0, 1e-14)
# 恒等式 S4 + 2Q = (n_x^2+n_y^2+n_z^2)^2 = 1 => 四阶各向异性自由度恰 1
n2 = n_rand**2
Q = n2[0]*n2[1] + n2[1]*n2[2] + n2[2]*n2[0]
check('C5 恒等式 S4+2Q=1', s4(n_rand) + 2*Q, 1.0, 1e-14)

# ---------- C6: S4 球谐分解只含 j=0 与 j=4 ----------
xg, wg = np.polynomial.legendre.leggauss(64)
phi = np.linspace(0, 2*np.pi, 128, endpoint=False)
X, PH = np.meshgrid(xg, phi, indexing='ij')
W = (wg[:,None]*np.full_like(PH, 2*np.pi/128))
n_x = np.sqrt(1-X**2)*np.cos(PH); n_y = np.sqrt(1-X**2)*np.sin(PH); n_z = X
S4grid = n_x**4 + n_y**4 + n_z**4
def proj2(l, m):
    # 实球谐归一化含 sqrt((l-|m|)!/(l+|m|)!)；2027-01-02 二轮数学审查补全
    N = np.sqrt((2*l+1)/(4*np.pi)*factorial(l-abs(m))/factorial(l+abs(m)))
    if m == 0: Y = N*lpmv(0, l, X)
    elif m > 0: Y = np.sqrt(2)*N*np.cos(m*PH)*lpmv(m, l, X)
    else: Y = np.sqrt(2)*N*np.sin(-m*PH)*lpmv(-m, l, X)
    return np.sum(S4grid*Y*W)
j2 = [abs(proj2(2, m)) for m in range(-2, 3)]
check('C6 j=2 全部投影为零(最大)', max(j2), 0.0, 1e-12)
j4 = {m: proj2(4, m) for m in range(-4, 5)}
check('C6 j=4 仅 m=0,±4 非零(奇/±2 最大)', max(abs(j4[m]) for m in (-3,-2,-1,1,2,3)), 0.0, 1e-12)
# 球谐式 S4 = 3/5 + (8/35) sum_a P4(n_a) 逐点恒等
def P4(x): return (35*x**4 - 30*x**2 + 3)/8.0
recon = 0.6 + (8/35)*(P4(n_x)+P4(n_y)+P4(n_z))
check('C6 球谐式恒等(最大偏差)', np.max(np.abs(recon - S4grid)), 0.0, 1e-12)

# ---------- C7 对照: 三轴不等长(四方)时 k 阶即各向异性 ----------
def omega2_tet(kx, ky, kz, cx, cy, cz):
    return cx**2*np.sin(kx/2)**2 + cy**2*np.sin(ky/2)**2 + cz**2*np.sin(kz/2)**2
kx, ky, kz = k/np.sqrt(3), k/np.sqrt(3), k/np.sqrt(3)
w_111 = np.sqrt(omega2_tet(kx, ky, kz, 1.0, 1.0, 0.98))  # z 轴软 2%
w_100 = np.sqrt(omega2_tet(k, 0, 0, 1.0, 1.0, 0.98))
anis2 = (w_100 - w_111)/k
results.append(('C7 对照: 三轴不等长时 k 阶各向异性(相对差)', anis2, '非零(1e-3 量级)',
                anis2 > 1e-3))

# ---------- C8 对照: FCC 型 12 近邻耦合的四阶形状 ----------
def s4_shape_extract(f):
    # 从 f(k n) 在三 k 点提四阶系数，回归到 {1, S4} 基看残差
    ks = np.array([0.02, 0.03, 0.04])
    dirs8 = [np.array(v, float) for v in [(1,0,0),(1,1,0)/np.sqrt(2),(1,1,1)/np.sqrt(3),
             (1,2,0)/np.sqrt(5),(1,2,3)/np.sqrt(14),(0,1,1)/np.sqrt(2),(1,0,2)/np.sqrt(5),(2,3,6)/np.sqrt(49)]]
    coefs = []
    for n in dirs8:
        vals = np.array([f(kk*n) for kk in ks])
        A = np.vstack([np.ones(3), ks**2, ks**4]).T
        coefs.append(np.linalg.solve(A, vals)[2])
    coefs = np.array(coefs)
    s4v = np.array([s4(n) for n in dirs8])
    M = np.vstack([np.ones(8), s4v]).T
    sol2, *_ = np.linalg.lstsq(M, coefs, rcond=None)
    resid = np.max(np.abs(M @ sol2 - coefs))
    check('C8 四阶形状回归到 S4 单基(残差)', resid, 0.0, 1e-5)
    return sol2[1]
def disp_fcc(kn):
    kx_, ky_, kz_ = kn
    return 16*(np.cos(kx_/2)*np.cos(ky_/2) + np.cos(ky_/2)*np.cos(kz_/2) + np.cos(kz_/2)*np.cos(kx_/2))
def disp_sc(kn):
    kx_, ky_, kz_ = kn
    return 4*(np.sin(kx_/2)**2 + np.sin(ky_/2)**2 + np.sin(kz_/2)**2)
b_fcc = s4_shape_extract(disp_fcc)
b_sc = s4_shape_extract(disp_sc)
results.append(('C8 FCC 型四阶各向异性系数非零', b_fcc, '非零', abs(b_fcc) > 1e-6))
results.append(('C8 FCC/SC 四阶形状同(系数比有限正)', b_fcc/b_sc, '同号有限',
                (b_fcc*b_sc > 0) and np.isfinite(b_fcc/b_sc)))

# ---------- C9: 展开有效域读数 ----------
kk = 0.1*dirs['[100]']  # E/E_P^(t) = 0.1
w_ex = np.sqrt(omega2(*kk))
w_ap = kk[0]*(1 - s4(dirs['[100]'])/24*0.01)
results.append(('C9 展开 E/E_P=0.1 时相对误差', abs(w_ap/w_ex - 1), '深低于 5e-3',
                abs(w_ap/w_ex - 1) < 5e-3))

# ---------- 汇总 ----------
if __name__ == '__main__':
    print('='*76)
    n_fail = 0
    for nm, val, exp, ok in results:
        if not ok: n_fail += 1
        print(f"{'PASS' if ok else 'FAIL'}  {nm}: val={val!r} expect={exp!r}")
    print('='*76)
    print(f"总计 {len(results)} 项, FAIL {n_fail} 项")
    print(f"C8 系数: b_fcc={b_fcc:.6g}, b_sc={b_sc:.6g}")
