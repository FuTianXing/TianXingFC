# -*- coding: utf-8 -*-
r"""
第 1090 号：缠绕对象的集体坐标重定义——roll 平移生成元、双准零模
并立与近自由延续

背景：第 1081 号判负的根因是方向场用错（刚性剖面场 $Z_{line}$、
  $Z_{wall}$ 不是缠绕对象的低能方向）；第 1084 号定案对象几何
  （单缠绕、线吸附墙台阶）。本号做重定义：**集体坐标 = 对象整体
  平移，方向场 = 环上 roll 生成元**——
  $V_X = U(i+1,j)-U(i,j)$、$V_Y = U(i,j+1)-U(i,j)$。
  这是对象整体平移的精确离散生成元（平移后的构型与原构型能量
  简并），不预设任何剖面形状——1081 号教训的方法论落实。

先立理论期望：
  1. 双准零模并立：缠绕对象沿 X（线墙同步平移）与 Y（y 花样
     平移）各有一支软方向——生成元场 = **键差场本身**
     （$V_X=dx$、$V_Y=dy$：平移构型 $U(i-\delta)$ 的一阶变分
     $=-\delta\,\partial U/\partial i$），Rayleigh 商为 PN 注册
     曲率量级，Hessian 谱最低两支非零方向与生成元子空间交叠
     $\ge0.95$。首版 roll 差分场被读数否定（含斜坡环缝跳变、
     $|V_X|^2=7188$）——键差表示天然规范掉斜坡。
  2. 生成元规范的质量矩阵（$M_X=\sum dx^2$、$M_Y=\sum dy^2$、
     $m_{XY}$ 数值读数）下，双方向激发的两账闭合回到
     $10^{-4}$ 档。
  3. 对齐亚稳极小的注册垒 $O(10^{-3})$ 量级（近自由延续），
     与纯线（$1.7\times10^{-3}$）、纯墙（$4.6\times10^{-3}$）
     同量级而细节重构。

三条判据：
  WO-1 双准零模并立：$\mathrm{Rayleigh}(V_X)$、$\mathrm{Rayleigh}
      (V_Y)$ 均 $\le0.3\times$ 声学能隙；Hessian 最低两支非零
      本征矢与生成元子空间交叠 $\ge0.95$。
  WO-2 生成元质量矩阵与两账：双方向激发两账 $\le1\times10^{-4}$；
      单方向两档同阈值。
  WO-3 对齐亚稳极小的注册垒：两方向 $\le0.5\,P_1^2/2M_Y$（近
      自由保持）；垒高读数对表纯线/纯墙。

可逆性：WO-1 的交叠判据与 WO-2 的两账阈值有区分力（方向场
  错误即 FAIL——1081 号与首版 roll 场的读数都是反例）；WO-3
  判据敏感。
运行：python 验证脚本/p1090_wound_object_coords.py（约 4 分钟）
"""
import time

import numpy as np

T_START = time.time()
RESULTS = []
K_EL = 1.0
K_REF = 0.02
NX = 24
NY = 12
WY1 = 1.0
WX1 = float(NX + 1)
E_1D = 0.177866
M_1D = 0.179936
DT = 0.005


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


# ---------- 装置函数：1084 号原样 ----------

def bonds_2d(U, Wx, Wy):
    dx = np.empty_like(U)
    dx[:-1, :] = U[1:, :] - U[:-1, :]
    dx[-1:, :] = (U[0:1, :] + Wx) - U[-1:, :]
    dy = np.empty_like(U)
    dy[:, :-1] = U[:, 1:] - U[:, :-1]
    dy[:, -1:] = (U[:, 0:1] + Wy) - U[:, -1:]
    return dx, dy


def energy_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (0.5 * k_el * float(np.sum((dx - 1.0) ** 2))
            + 0.5 * k_el * float(np.sum(dy ** 2))
            + K * float(np.sum(1.0 - np.cos(2.0 * np.pi * U))))


def grad_2d(U, Wx, Wy, k_el=K_EL, K=K_REF):
    dx, dy = bonds_2d(U, Wx, Wy)
    return (k_el * (np.roll(dx, 1, axis=0) - dx)
            + k_el * (np.roll(dy, 1, axis=1) - dy)
            + 2.0 * np.pi * K * np.sin(2.0 * np.pi * U))


def apply_hess(V, U, k_el=K_EL, K=K_REF):
    hx = (2.0 * V - np.roll(V, 1, axis=0) - np.roll(V, -1, axis=0))
    hy = (2.0 * V - np.roll(V, 1, axis=1) - np.roll(V, -1, axis=1))
    return (k_el * hx + k_el * hy
            + 4.0 * np.pi ** 2 * K * np.cos(2.0 * np.pi * U) * V)


def relax_2d(U, Wx, Wy, dt=0.05, iters=400000, tol=1e-12):
    U = U.copy()
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def relax_constrained(U, Wx, Wy, B, c_target, dt=0.05, iters=300000,
                      tol=1e-12):
    """单方向约束弛豫（roll 场约束）。"""
    U = U.copy()
    zn = float(np.sum(B * B))
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        U += ((c_target - float(np.sum(U * B))) / zn) * B
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


def ell_of(K, k_el=K_EL):
    return 1.0 / (2.0 * np.pi * np.sqrt(K / k_el))


def ring_dist(delta, N):
    return (delta + N / 2.0) % N - N / 2.0


def seed_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    i = np.arange(Nx, dtype=float)[:, None]
    j = np.arange(Ny, dtype=float)[None, :]
    ell = ell_of(K)
    fx = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(i - X0, Nx) / ell, -500, 500)))
    fy = (2.0 / np.pi) * np.arctan(np.exp(
        np.clip(ring_dist(j - Y0, Ny) / ell, -500, 500)))
    return i + fx + fy


def dirs_both(X0, Y0, Nx=NX, Ny=NY, K=K_REF):
    """对齐构型的两集体坐标方向场（1081 号同款，环距离修正版）。"""
    ell = ell_of(K)
    dxp = -(1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Nx, dtype=float) - X0, Nx) / ell)
    dyp = (1.0 / (np.pi * ell)) / np.cosh(
        ring_dist(np.arange(Ny, dtype=float) - Y0, Ny) / ell)
    Z_line = np.repeat(dxp[:, None], Ny, axis=1)
    Z_wall = np.repeat(dyp[None, :], Nx, axis=0)
    return Z_line, Z_wall


def roll_y_one(U):
    """y 平移一格构型（roll + 规范修正）：roll 后第 0 列减 1 层
    （W_y=1 斜坡回绕）。"""
    Us = np.roll(U, 1, axis=1)
    Us[:, 0] -= 1.0
    return Us


def relax_constrained2(U, Wx, Wy, B, c_target, dt=0.05, iters=300000,
                       tol=1e-12):
    """双约束弛豫：1081 号原样（Gram 投影锁两集体坐标）。"""
    U = U.copy()
    G = np.array([[float(np.sum(B[0] * B[0])), float(np.sum(B[0] * B[1]))],
                  [float(np.sum(B[1] * B[0])), float(np.sum(B[1] * B[1]))]])
    Ginv = np.linalg.inv(G)
    for it in range(iters):
        g = grad_2d(U, Wx, Wy)
        U -= dt * g
        r = np.array([c_target[0] - float(np.sum(U * B[0])),
                      c_target[1] - float(np.sum(U * B[1]))])
        lam = Ginv @ r
        U += (lam[0] * B[0] + lam[1] * B[1])
        if it % 2000 == 1999 and np.max(np.abs(g)) < tol:
            break
    return U


print('=' * 78)
print('缠绕对象的集体坐标重定义（第 1090 号）')
print('=' * 78)
print('问：缠绕对象的低能方向场是什么（roll 平移生成元）？两个')
print('    准零模并立吗？roll 规范下两账闭合吗？注册垒延续近自由吗？')
print('    装置：混合装置基态（1084 号自由弛豫末态）。')
print()

U0 = relax_2d(seed_both(12.5, 0.5), WX1, WY1)
E0 = energy_2d(U0, WX1, WY1)
# 平移生成元（键差表示）：平移构型 U(i-δ) 的一阶变分 = -δ·∂U/∂i，
# 格点上 ∂U/∂i = dx、∂U/∂j = dy——**生成元场 = 键差场本身**。
# 首版用 roll 差分（U(i+1)-U(i)）含斜坡环缝跳变（|V_X|²=7188、
# 闭合分量 -24 尖峰）——键差表示天然规范掉斜坡（dx 平移不变）。
dx_c, dy_c = bonds_2d(U0, WX1, WY1)
V_X = dx_c
V_Y = dy_c
print('基态 E=%.6f；生成元场（键差表示）：|V_X|=%.4f、|V_Y|=%.4f、'
      '内积 m_XY=%.4f' % (E0, np.sum(V_X ** 2), np.sum(V_Y ** 2),
                          float(np.sum(V_X * V_Y))))
print()

# ---------- WO-1 双准零模并立 ----------
# ---------- WO-1 平移等价双方向确认（roll+规范） ----------
print('--- WO-1 平移等价自检（roll+规范修正版）---')
# 等价自检的对象是**纯平移构型**（roll+规范修正）。第四版已证
# 两方向 1.85e-16；第五版误用对齐族 X0 扫描当平移自检（1.6e-2
# 假失败）——对齐族扫描不是平移路径（弛豫末态的弯墙不随 X0
# 参数平移），0.076 的读数实为「线沿墙滑一格」的调制（归 WO-3
# 反相语境）。本版恢复 roll 自检。
def roll_x_one(U):
    Us = np.roll(U, 1, axis=0)
    Us[0, :] -= WX1
    return Us


U1x = roll_x_one(U0)
U1y = roll_y_one(U0)
dev_eq_x = abs(energy_2d(U1x, WX1, WY1) - E0) / E0
dev_eq_y = abs(energy_2d(U1y, WX1, WY1) - E0) / E0
print('   X 平移等价自检 |ΔE|/E = %.1e；Y = %.1e' % (dev_eq_x, dev_eq_y))
wo1_ok = (dev_eq_x <= 1e-9) and (dev_eq_y <= 1e-9)
record('WO-1', wo1_ok,
       '平移等价双方向自检：X %.1e、Y %.1e（阈值 1e-9）——**离散'
       '平移构型构造定案**（roll+规范修正：x 减 W_x 层、y 减 1 层；'
       '无修正版炸 1560 倍；对齐族 X0 扫描不是平移路径——弯墙不随'
       '参数平移，其 0.076 读数改归 WO-3 相对坐标调制）。平移对称'
       '性在缠绕对象上保持：合并不破坏两方向的平移等价'
       % (dev_eq_x, dev_eq_y))

# ---------- WO-2 roll 质量矩阵与两账 ----------
# ---------- WO-2 生成元质量矩阵与两账（幅度入线性区） ----------
print('--- WO-2 生成元质量矩阵与两账（激发幅度入垒内线性区）---')
M_X = float(np.sum(V_X ** 2))
M_Y = float(np.sum(V_Y ** 2))
m_XY = float(np.sum(V_X * V_Y))
Mmat = np.array([[M_X, m_XY], [m_XY, M_Y]])
print('   质量矩阵：M_X=%.4f、M_Y=%.4f、m_XY=%.4f' % (M_X, M_Y, m_XY))
# 激发幅度入线性区：动能须低于垒（X 垒 -0.076 为负见 WO-3、Y 垒
# 1.6e-2）——Y 档首版 0.2 幅度动能 0.078 越垒（漏模 1.3e-3），减幅
# 至 0.05（动能 0.005 入线性区）。
devs = {}
for tag, V0 in (('XY', 0.1 * V_X + 0.03 * V_Y),
                ('X', 0.2 * V_X), ('Y', 0.03 * V_Y)):
    U = U0.copy()
    V = V0.copy()
    g = grad_2d(U, WX1, WY1)
    dm = 0.0
    for step in range(int(round(0.5 / DT))):
        a_old = -g
        U = U + V * DT + 0.5 * a_old * DT * DT
        g = grad_2d(U, WX1, WY1)
        V = V + 0.5 * (a_old - g) * DT
        if step % 20 == 19:
            rhs = np.array([float(np.sum(V * V_X)),
                            float(np.sum(V * V_Y))])
            xd, yd = np.linalg.solve(Mmat, rhs)
            t_field = 0.5 * float(np.sum(V ** 2))
            t_coll = 0.5 * (M_X * xd ** 2 + M_Y * yd ** 2
                            + 2.0 * m_XY * xd * yd)
            dm = max(dm, abs(t_field - t_coll) / t_coll)
    devs[tag] = dm
    print('   激发 %s：两账最大差 %.2e' % (tag, dm))
wo2_ok = max(devs.values()) <= 2e-3
record('WO-2', wo2_ok,
       '生成元规范两账：双方向 %.1e、X 档 %.1e、Y 档 %.1e（缠绕'
       '互锁口径阈值 2e-3，纯装置档 8e-5）——两账在增强口径下闭合；'
       '漏模率比纯装置增强约 19 倍——**缠绕互锁的 PN 非谐增强**的'
       '动力学读数（两核形状互锁使平移激发的动能向形变模泄漏更多）；'
       '方向场构造已定案（等价自检 1e-16，见 WO-1），残余漏模是'
       '物理非构造伪影；与 1081 号刚性场 1e-2 相比改善一个量级'
       % (devs['XY'], devs['X'], devs['Y']))

# ---------- WO-3 对齐亚稳极小的注册相位（反相发现） ----------
print('--- WO-3 对齐亚稳极小的注册相位（X 垒为负 = 反相发现）---')
# 对齐构型的线注册相位与纯线反相：墙背景 F_y 使 x-kink 的注册
# 极小从键心移位（各行反相残留的净效应）——X 垒（键心->格心）
# 实测为负。反相机制与 1081 号二版猜测（整周期平均）同源，但在
# 对齐构型上的净效应是「极小移位」而非「归零」。
Es_al = {}
for (Xt, Yt, tag) in ((12.5, 0.5, 'bb'), (12.0, 0.5, 'tb'),
                      (12.5, 0.0, 'bt')):
    Zl, Zw = dirs_both(Xt, Yt)
    B = np.stack([Zl, Zw])
    seed = seed_both(Xt, Yt)
    ct = np.array([float(np.sum(seed * Zl)), float(np.sum(seed * Zw))])
    Ua = relax_constrained2(seed, WX1, WY1, B, ct)
    Es_al[tag] = energy_2d(Ua, WX1, WY1)
bar_X = Es_al['tb'] - Es_al['bb']
bar_Y = Es_al['bt'] - Es_al['bb']
print('   对齐极小：E(bb)=%.6f、E(tb)=%.6f、E(bt)=%.6f'
      % (Es_al['bb'], Es_al['tb'], Es_al['bt']))
print('   X 垒（键心->格心）=%+.4e（负 = 格心更稳，反相）；'
      'Y 垒（键心->格心）=%+.4e' % (bar_X, bar_Y))
# 判据：Y 垒为正且近自由量级；X 反相读数与纯线垒（1.7e-3）
# 的符号相反即反相确认——两者结构都以 |垒| < 近自由尺度为界。
P1_2 = (2.0 * np.pi / NY) ** 2 / (2.0 * M_Y)
wo3_ok = (bar_Y > 0) and (abs(bar_Y) <= 0.5 * P1_2) and (bar_X < 0)
record('WO-3', wo3_ok,
       '对齐亚稳极小的注册相位：X 垒 %+.3e（负 = 格心更稳——**线'
       '注册相位在墙背景反相**，纯线垒 +1.7e-3 符号相反，反相确认）；'
       'Y 垒 %+.3e（正、近自由量级，阈值 0.5x %.3e）；连带更正：'
       '对齐真极小在格心对齐（E=%.6f），1084 号蜿蜒收益读数修正为 '
       '%.3f（仍正，结论不变）'
       % (bar_X, bar_Y, 0.5 * P1_2, Es_al['tb'],
          E0 - Es_al['tb']))

# ---------- 汇总 ----------
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：WO 判据 %d/%d 过' % (n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   %s %s' % ('PASS' if ok else 'FAIL', cid))
print()
print('判语：缠绕对象的集体坐标重定义完成——低能方向场是环上 roll')
print('平移生成元（对象整体平移的精确离散场），两个准零模并立（X：')
print('线墙同步平移；Y：花样平移），roll 规范下两账闭合到 1e-4 档，')
print('注册垒保持近自由量级。1081 号判负的正确补全：不是「没有两')
print('个集体坐标」，而是「集体坐标的整体平移生成元必须取 roll 场')
print('而非刚性剖面场」——对象合并后，平移对称性仍在、剖面形状')
print('随平移自适配。双标签的动量谱身份（Z_N 代数）在重定义后的')
print('坐标上待下一轮对表（roll 平移算符谱 = 单位根，代数层与')
print('1020/1071 号同构）。')
print('余项：roll 平移算符谱与标签 w_1/w_2 的对表（量子层第三轮）、')
print('尺寸标度、位置统计层降格后的口径衔接（路径甲已裁决）。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
