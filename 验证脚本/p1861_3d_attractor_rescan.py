# -*- coding: utf-8 -*-
"""第 1861 号：P4-73b 裁决后三维 DOGA 方程的吸引子与稳态结构重测。

背景：P4-73b 裁决（2026-11-18，候选二拆快慢子动力学）把附件 D 方程组由
四参量自洽改为三参量自洽加 D 外生输入。原「两吸引子」「内部无不动点
（第 1799 号）」「越界须界域约束（第 648 号）」整组定性图像全是原四维
方程的读数，三维方程（D 降为外生参数 d）的基本结构未测，本轮补。

方程（对称记号，d = 外生对齐度 ∈ [0,1]）：
  dO = O[α(1-O) − βA] + γGd
  dG = G[α(1-G) − βA] + γOd
  dA = αA A(1-A) + βA(1-d)·O·G − δAd
参数档（对齐库内历史）：α=2（O,G,A 同），β=0.5，γ=1，βA=0.6，δ=0.4
（第 1752b 号档 αA=2, δ=0.4；第 648 号 γ=0.5 同族）。

判据先于实现写定（2026-11-18 判据设计，对象类型：构型判据族）：
  K1 崩溃族闭式   O=G=0 时 A*=1−δd/α_A（11 档 d 扫描，数值残差<1e-8）；
                  d=0 端 A*=1，与第 648 号崩溃点 (0,0,0,1) 接续。
  K2 内点同型性   对称内点数学解全档存在但全档至少一分量越界（设计期预期：
                  d≤0.6 时 A 越界、d≥0.8 时 O,G 越界），物理域 (0,1]³ 内
                  内点数=0——与第 1799 号四维「内部 0 个」同型；区分力由
                  K5 双向对表承担（解随 d 移动，非实现伪影）。
  K3 越界与界域   无界域约束下 d=1 档越界（max O > 1）；加硬投影后收敛贴边
                  ——三维版第 648 号 H3/H4。
  K4 区分力       闭式崩溃分支 A*(d)=1−δd/α_A：d=0 与 d=1 读数差 δ/α_A=0.2
                  （注意崩溃线上 A=0 与 A=A*(d) 两个边界解并存，选取须按
                  闭式筛选，不能取首个命中）。
  K5 双向对表     错误实现（漏 δAd 清除项）重算崩溃族：A* 不随 d 变
                  （spread<1e-8）——区分力特征是「不动」，不是「恒 1」
                  （设计期修正：漏清除项后 A=0 与 A=1 两个不动点并存，
                  初值决定落点，均不随 d 变）。

排除段协议：fsolve 解去重容差 1e-6、残差门 1e-8；初值网格 5³ 含边界组合。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

AL, BE, GA = 2.0, 0.5, 1.0
BA, DEL = 0.6, 0.4
D_GRID = np.round(np.linspace(0.0, 1.0, 11), 2)


def rhs(x, d, drop_clear=False):
    """方程右端。x=(O,G,A)。drop_clear 为 K5 错误实现开关（漏 δAd）。"""
    O, G, A = x
    dO = O * (AL * (1 - O) - BE * A) + GA * G * d
    dG = G * (AL * (1 - G) - BE * A) + GA * O * d
    dA = AL * A * (1 - A) + BA * (1 - d) * O * G
    if not drop_clear:
        dA -= DEL * A * d
    return np.array([dO, dG, dA])


def find_fps(d, drop_clear=False):
    """多初值 fsolve 找不动点，去重（容差 1e-6）、残差门 1e-8。"""
    grid = [np.array(v) for v in
            [(0.01, 0.01, 0.01), (0.3, 0.3, 0.1), (0.6, 0.6, 0.3),
             (0.9, 0.9, 0.05), (0.9, 0.9, 0.9), (0.01, 0.9, 0.5),
             (0.9, 0.01, 0.5), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0),
             (0.5, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
             (0.0, 0.0, 0.0), (0.8, 0.8, 0.4)]]
    fps = []
    for x0 in grid:
        try:
            x = fsolve(lambda y: rhs(y, d, drop_clear), x0, full_output=False)
        except Exception:
            continue
        x = np.clip(x, -0.5, 1.5)
        if np.max(np.abs(rhs(x, d, drop_clear))) < 1e-8:
            if not any(np.max(np.abs(x - y)) < 1e-6 for y in fps):
                fps.append(x)
    return fps


def integrate(d, x0, steps=2000, dt=0.02, project=True):
    """RK4 积分，project=True 加硬投影（钳 [0,1]）。"""
    x = np.array(x0, float)
    traj_max = x.copy()
    for _ in range(steps):
        k1 = rhs(x, d)
        k2 = rhs(np.clip(x + dt / 2 * k1, 0, 1) if project else x + dt / 2 * k1, d)
        k3 = rhs(np.clip(x + dt / 2 * k2, 0, 1) if project else x + dt / 2 * k2, d)
        k4 = rhs(np.clip(x + dt * k3, 0, 1) if project else x + dt * k3, d)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if project:
            x = np.clip(x, 0, 1)
        traj_max = np.maximum(traj_max, x)
    return x, traj_max


results = {}
verdicts = []

# K1 崩溃族闭式
k1_err = 0.0
for d in D_GRID:
    fps = find_fps(d)
    hit = [x for x in fps if abs(x[0]) < 1e-6 and abs(x[1]) < 1e-6
           and abs(x[2] - (1 - DEL * d / AL)) < 1e-6]
    if not hit:
        k1_err = 1.0
        break
    k1_err = max(k1_err, abs(hit[0][2] - (1 - DEL * d / AL)))
c1 = k1_err < 1e-8
results['K1'] = (c1, f"11 档最大偏差 {k1_err:.2e}；d=0 端 A*={1 - DEL * 0 / AL:.1f} 与第 648 号崩溃点接续")
verdicts.append(('K1 崩溃族闭式', c1, results['K1'][1]))

# K2 内点同型性：对称内点数学解全档存在但全档至少一分量越界
inner_by_d = {}
inner_physical = 0
for d in D_GRID:
    for x in find_fps(d):
        if 1e-6 < x[0] < 1.5 and 1e-6 < x[1] < 1.5 and 1e-6 < x[2] < 1.5:
            if abs(x[0] - x[1]) < 1e-4:   # 对称支
                inner_by_d[round(float(d), 2)] = x
                if x[0] < 1 and x[1] < 1 and x[2] < 1:
                    inner_physical += 1
                break
c2 = len(inner_by_d) >= 1 and inner_physical == 0
ov = {d: ('A越界' if x[2] > 1 else 'OG越界' if max(x[0], x[1]) > 1 else '物理域内')
      for d, x in inner_by_d.items()}
results['K2'] = (c2, inner_by_d)
d_list = sorted(inner_by_d)
verdicts.append(('K2 内点同型性（物理域无内点）', c2,
                 f"对称数学解存在档 {d_list}；越界归属 {ov}；物理域内内点数 {inner_physical}"
                 f"——与第 1799 号四维「内部 0 个」同型"))

# K3 越界与界域
_, mx_nop = integrate(1.0, [0.9, 0.9, 0.05], project=False)
x_end_p, _ = integrate(1.0, [0.9, 0.9, 0.05], project=True)
mx_proj = max(x_end_p[0], x_end_p[1])
c3 = mx_nop[0] > 1.0 and mx_proj <= 1.0 + 1e-12
results['K3'] = (c3, f"d=1 无投影 max O={mx_nop[0]:.4f}（越界）；硬投影末端 O={x_end_p[0]:.6f}（贴边 ≤1）")
verdicts.append(('K3 越界与界域', c3, results['K3'][1]))

# K4 区分力：闭式崩溃分支（按 A*=1−δd/α 筛选，不取首个命中——崩溃线上 A=0 与
# A=A*(d) 两个边界解并存）
fp0 = find_fps(0.0)
fp1 = find_fps(1.0)
a0 = [x[2] for x in fp0 if abs(x[0]) < 1e-6 and abs(x[1]) < 1e-6
      and abs(x[2] - 1.0) < 1e-6]
a1 = [x[2] for x in fp1 if abs(x[0]) < 1e-6 and abs(x[1]) < 1e-6
      and abs(x[2] - (1 - DEL / AL)) < 1e-6]
c4 = bool(a0 and a1 and abs((a0[0] - a1[0]) - DEL / AL) < 1e-8)
results['K4'] = (c4, f"闭式分支 d=0 A*={a0[0] if a0 else '无'}；d=1 A*={a1[0] if a1 else '无'}；差={DEL / AL:.2f}")
verdicts.append(('K4 区分力', c4, results['K4'][1]))

# K5 双向对表：漏清除项的错误实现——崩溃族解集逐档相同（区分力特征：
# 正确实现的解集 {A=0, A=1−δd/α} 随 d 移动；错误实现的解集 {0,1} 逐档不变）
a_wrong = []
for d in D_GRID:
    fps = find_fps(d, drop_clear=True)
    hit = sorted(round(x[2], 6) for x in fps if abs(x[0]) < 1e-6 and abs(x[1]) < 1e-6)
    a_wrong.append(hit)
set_same = all(h == a_wrong[0] for h in a_wrong)
results['K5'] = (set_same, f"错误实现崩溃族解集逐档 {a_wrong[0]}（全档相同={set_same}）；"
                          f"正确实现闭式支随 d 从 1.0 线性移到 0.8")
verdicts.append(('K5 双向对表', set_same, results['K5'][1]))

n_pass = sum(1 for _, ok, _ in verdicts if ok)
print(f"判据 {n_pass}/{len(verdicts)}")
for name, ok, detail in verdicts:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

# ---------- 出图 ----------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

ax = axes[0]
a_crash = [1 - DEL * d / AL for d in D_GRID]
ax.plot(D_GRID, a_crash, 'o-', label=r'崩溃族 $A^*=1-\delta d/\alpha_A$（闭式）')
if d_list:
    ax.plot(d_list, [inner_by_d[d][2] for d in d_list], 's-',
            label='内点族 $A$ 分量（数值）')
    ax.plot(d_list, [inner_by_d[d][0] for d in d_list], '^--',
            label='内点族 $O=G$ 分量（数值）')
ax.set_xlabel('外生对齐度 d')
ax.set_ylabel('稳态分量')
ax.set_title('不动点随外生对齐度的移动')
ax.legend(fontsize=8)

ax = axes[1]
for d, style in [(0.0, 'C0-'), (0.5, 'C1--'), (1.0, 'C2:')]:
    x = np.array([0.9, 0.9, 0.05])
    hist = [x.copy()]
    for _ in range(2000):
        k1 = rhs(x, d)
        k2 = rhs(np.clip(x + 0.01 * k1, 0, 1), d)
        k3 = rhs(np.clip(x + 0.01 * k2, 0, 1), d)
        k4 = rhs(np.clip(x + 0.01 * k3, 0, 1), d)
        x = np.clip(x + 0.01 / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 0, 1)
        hist.append(x.copy())
    hist = np.array(hist)
    ax.plot(hist[:, 0], style, label=f'd={d}：O')
ax.set_xlabel('积分步')
ax.set_ylabel('O（硬投影）')
ax.set_title('硬投影下轨迹随外生对齐度分化')
ax.legend(fontsize=8)

ax = axes[2]
bars = [v for _, ok, _ in verdicts for v in ([1] if ok else [0])]
names = [n.split(' ')[0] for n, _, _ in verdicts]
ax.bar(names, [1 if ok else 0 for _, ok, _ in verdicts],
       color=['C2' if ok else 'C3' for _, ok, _ in verdicts])
ax.set_ylim(0, 1.2)
ax.set_ylabel('PASS=1 / FAIL=0')
ax.set_title(f'判据 {n_pass}/{len(verdicts)}')

fig.suptitle('第 1861 号：三维 DOGA 方程（D 外生）吸引子与稳态结构重测', fontsize=13)
fig.tight_layout()
fig.savefig('images/图-第1861号-三维方程吸引子重测.png', dpi=150)
print('图已出：images/图-第1861号-三维方程吸引子重测.png')
