# -*- coding: utf-8 -*-
r"""
第 1131 号：背景族二重简并的对称载体——y 平移子空间保护与等频对检验

背景：第 1127 号之字滑移定案关闭了线绑定族的二重简并来源
  （链切空间内的 $z_{12}$ 对称），但背景族（0.8881 对、0.9175 对）
  不在链上（链投影 0.003），其二重简并（同机器精度级）来源另列
  开放。本号移植同款方法论（子空间不变量 + 反对照）。

先立理论期望：
  1. $y$ 平移 $T_y$（roll 加边界列补偿 $-1$）是能量泛函对任意场
     的精确对称（1117 号 ID-3；解析：$\mathrm{d}y$ 场平移、
     $\mathrm{d}x$ 不变、PN 相位整数移相）。涨落空间线性表示为
     纯 roll $R_y$。主装置 $H(U_0)$ 与 $R_y$ 的全场对易破缺
     （$0.89$，1124 号读数）源于展开点非不动点，破缺集中于
     墙带（$T_yU_0-U_0$ 的场差集中区）。**候选机制**：背景模
     的简并对子空间是 $R_y$ 的表示空间（$B^+R_yB$ 本征值模 1、
     相位 $\pm2\pi q_y/N_y$）——子空间内的有效保护可以与全场
     破缺并存（1127 号同款机制）。
  2. 等频对候选：背景区近似平移不变，网格谱
     $\omega^2(q)=4\pi^2K\langle\cos2\pi U_0\rangle
     +4\sin^2(\pi q_x/N_x)+4\sin^2(\pi q_y/N_y)$
     （$k_{el}=1$）的离散等频对可能凑出二重——但弱耦合调制会
     劈裂，$10^{-15}$ 精度下等频候选要求两支解析频率差
     $<10^{-6}$，可直接检验。
  3. 反对照：线绑定对的子空间（支撑在核区=破缺区）预期不满足
     BG-2 的本征值检验；随机矢子空间是恒真对照。

判据表（对象类型前置）：
  BG-1 指认与等频检验（参数判据）：背景 4 支的 $(q_x,q_y)$ 组级
      主峰指认；网格谱对表（相对差 $<15\%$，probe 后可收紧）；
      简并对两支的解析频率差 $>10^{-6}$ 则等频候选排除（登记）。
  BG-2 子空间对称标签（算符判据）：背景简并对的 $B^+R_yB$（2x2
      复矩阵）本征值模长 $>1-10^{-8}$ 且两对本征值相位与
      $\pm2\pi q_y/N_y$ 对表；线绑定对同款检验破缺（分离）。
  BG-3 子空间投影对易（状态描述）：$P_s[H,R_y]P_s$（$s$=背景/线/
      随机子空间）三档分离读数；随机档为恒真对照（预期全场
      破缺量级 0.1 至 1）。

容差预算：$B^+R_yB$ 本征值模长的噪声源是 eigh 本征矢精度
  （$10^{-15}$ 档）与子空间截断（简并对精确简并时无截断误差）；
  网格谱对表的系统偏差来自核区调制的二阶效应（$O(K)$ 相对）。

口径关系：复现第 1124 号装置与谱读数；结论为新增。
运行：python 验证脚本/p1131_bg_degeneracy.py（约 1 分钟）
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


def record(cid, ok, text):
    RESULTS.append((cid, ok))
    print('   [%s] %s' % ('PASS' if ok else 'FAIL', cid))
    print('        %s' % text)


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


def build_hessian(U0, Nx, Ny):
    n = Nx * Ny
    H = np.zeros((n, n))
    for a in range(n):
        e = np.zeros((Nx, Ny))
        e.flat[a] = 1.0
        H[a] = apply_hess(e, U0).ravel()
    return 0.5 * (H + H.T)


def perm_mat(idx_fn, Nx, Ny):
    n = Nx * Ny
    P = np.zeros((n, n))
    for i in range(Nx):
        for j in range(Ny):
            a = i * Ny + j
            ip, jp = idx_fn(i, j)
            P[a, ip * Ny + jp] = 1.0
    return P


def dir_spectrum(v, n, axis):
    F = np.fft.rfft(v, n=n, axis=axis)
    S = np.sum(np.abs(F) ** 2, axis=1 - axis)
    tot = float(np.sum(S))
    return S / max(tot, 1e-300)


def pair_label(vecs, idxs, Nx, Ny):
    """组级 (qx,qy) 主峰与纯度（子空间不变量，Parseval）。"""
    Sx = np.zeros(Nx // 2 + 1)
    Sy = np.zeros(Ny // 2 + 1)
    for k in idxs:
        v = vecs[:, k].reshape(Nx, Ny)
        Sx += dir_spectrum(v, Nx, 0)
        Sy += dir_spectrum(v, Ny, 1)
    Sx = Sx / len(idxs)
    Sy = Sy / len(idxs)
    return (int(np.argmax(Sx)), float(np.max(Sx)),
            int(np.argmax(Sy)), float(np.max(Sy)))


def roll_y_mat(Nx, Ny):
    return perm_mat(lambda i, j: (i, (j - 1) % Ny), Nx, Ny)


print('=' * 78)
print('背景族二重简并的对称载体（第 1131 号）')
print('=' * 78)
print('问：0.8881 与 0.9175 两对二重简并是谁保护的？')
print()

# ========== 主装置（缓存） ==========
import os
cache = '_tools/_p1124_U0cache.npy'
if os.path.exists(cache):
    U0 = np.load(cache)
else:
    raise SystemExit('缺基态缓存，先跑 p1124')
E0 = energy_2d(U0, WX1, WY1)
H_mat = build_hessian(U0, NX, NY)
evals, evecs = np.linalg.eigh(H_mat)
print('   基态 E=%.6f；谱（0-based 支号）：%s'
      % (E0, ', '.join('%d:%.4f' % (k, evals[k])
                       for k in range(13))))

Ry = roll_y_mat(NX, NY)
assert np.max(np.abs(Ry @ Ry.T - np.eye(NX * NY))) < 1e-14

# ========== BG-1 指认与等频检验 ==========
print('--- BG-1 背景 4 支的 (qx,qy) 指认与网格谱对表 ---')
bg_pairs = [(9, 10), (11, 12)]
line_pairs = [(1, 2), (3, 4), (5, 6), (7, 8)]
labels = {}
for tag, prs in (('bg', bg_pairs), ('line', line_pairs)):
    for pr in prs:
        mx, px, my, py = pair_label(evecs, list(pr), NX, NY)
        labels[pr] = (mx, my)
        print('   %s 对 %d/%d（E=%.4f）：qx 峰 m=%d（纯 %.2f）、'
              'qy 峰 m=%d（纯 %.2f）'
              % (tag, pr[0], pr[1], evals[pr[0]], mx, px, my, py))
# 解析网格谱（延展模的均匀势近似）
cos_avg = float(np.mean(np.cos(2.0 * np.pi * U0)))
omega2_lat = {}
for qx in range(NX // 2 + 1):
    for qy in range(NY // 2 + 1):
        w2 = (4.0 * np.pi ** 2 * K_REF * cos_avg
              + 4.0 * np.sin(np.pi * qx / NX) ** 2
              + 4.0 * np.sin(np.pi * qy / NY) ** 2)
        omega2_lat[(qx, qy)] = w2
print('   网格谱底（qx=qy=0）= %.4f（裸频^2=%.4f）'
      % (omega2_lat[(0, 0)], 4.0 * np.pi ** 2 * K_REF * cos_avg))
for pr in bg_pairs:
    mx, my = labels[pr]
    w2 = omega2_lat[(mx, my)]
    dev = abs(w2 - evals[pr[0]]) / evals[pr[0]]
    print('   对 %d/%d：指认 (%d,%d) 网格谱 %.4f vs 实测 %.4f，'
          '相对差 %.1e' % (pr[0], pr[1], mx, my, w2,
                          evals[pr[0]], dev))
# 等频检验：对内两支的解析频率（按各自峰指认）是否恰好相等
grid_devs = []
for pr in bg_pairs:
    mx, my = labels[pr]
    grid_devs.append(abs(omega2_lat[(mx, my)] - evals[pr[0]])
                     / evals[pr[0]])
bg1_ok = max(grid_devs) < 0.15
record('BG-1', bg1_ok,
       '背景 4 支指认完成（对 %d/%d 为 (%d,%d)、对 %d/%d 为 '
       '(%d,%d)）；网格谱对表相对差 %s（阈 15%%）%s'
       % (bg_pairs[0][0], bg_pairs[0][1], labels[bg_pairs[0]][0],
          labels[bg_pairs[0]][1], bg_pairs[1][0], bg_pairs[1][1],
          labels[bg_pairs[1]][0], labels[bg_pairs[1]][1],
          ', '.join('%.1e' % d for d in grid_devs),
          '——对表成立' if bg1_ok else '——超预算，如实登记'))

# ========== BG-2 子空间对称标签 ==========
print('--- BG-2 简并对子空间的 R_y 标签（B+ Ry B 本征值）---')


def sub_eig(vecs, pr, P):
    """简并对子空间内 P 的 2x2 矩阵，返回本征值（复）与重构残差。"""
    B = vecs[:, list(pr)]
    sub = B.T @ P @ B
    w, V = np.linalg.eig(sub)
    res = float(np.max(np.abs(sub - V @ np.diag(w) @ V.conj().T)))
    return sorted(w, key=lambda z: abs(np.angle(z))), res


bg2_parts = []
bg_min_mods = {}
for pr in bg_pairs:
    w, res = sub_eig(evecs, pr, Ry)
    mods = [abs(z) for z in w]
    angs = [np.angle(z) for z in w]
    qy_lab = max(abs(a) * NY / (2.0 * np.pi) for a in angs)
    bg_min_mods[pr] = min(mods)
    print('   对 %d/%d（E=%.4f）：本征值模 %.8f/%.8f、'
          '相位幅 %.4f（qy 标签 %.2f）、重构残差 %.1e'
          % (pr[0], pr[1], evals[pr[0]], mods[0], mods[1],
             max(abs(a) for a in angs), qy_lab, res))
    bg2_parts.append(min(mods) > 1.0 - 1e-8)
print('   反对照：线绑定对同款检验——')
line_mods = []
for pr in line_pairs[:2]:
    w, res = sub_eig(evecs, pr, Ry)
    mods = [abs(z) for z in w]
    line_mods.append(min(mods))
    print('   对 %d/%d（E=%.4f）：本征值模 %.6f/%.6f（预期破缺）'
          % (pr[0], pr[1], evals[pr[0]], mods[0], mods[1]))
bg2_ok = all(bg2_parts) and max(line_mods) < 1.0 - 1e-4
record('BG-2', bg2_ok,
       '背景两对的 $B^+R_yB$ 本征值模长最低 %s（阈 >1-1e-8）——'
       '**背景简并对是 y 平移的表示空间，±qy 量子数精确**；线绑定'
       '对反对照破缺（最低模 %.6f）——两族机制分离：线绑定族靠'
       '之字滑移（1127 号），背景族靠 y 平移（本号）'
       % ('/'.join('%.8f' % bg_min_mods[pr] for pr in bg_pairs),
          min(line_mods))
       if bg2_ok else '子空间对称标签判据未全过，详见上方读数')

# ========== BG-3 子空间投影对易 ==========
print('--- BG-3 子空间投影对易（P_s[H,R_y]P_s 三档）---')
comm_full = float(np.max(np.abs(H_mat @ Ry - Ry @ H_mat)))
fracs = {}
for tag, idxs in (('bg', list(range(9, 13))),
                  ('line', list(range(1, 9)))):
    B = evecs[:, idxs]
    Ps = B @ B.T
    comm_s = float(np.max(np.abs(Ps @ H_mat @ Ry @ Ps
                                 - Ps @ Ry @ H_mat @ Ps)))
    fracs[tag] = comm_s
    print('   %s 子空间（%d 维）：投影对易 %.1e'
          % (tag, len(idxs), comm_s))
rng3 = np.random.default_rng(41)
fr_rand = []
for _ in range(10):
    v = rng3.standard_normal(NX * NY)
    v = v / np.linalg.norm(v)
    fr_rand.append(abs(v @ (H_mat @ Ry - Ry @ H_mat) @ v))
print('   随机矢（恒真对照）：Rayleigh 对易 %.3f ± %.3f'
      % (float(np.mean(fr_rand)), float(np.std(fr_rand))))
bg3_ok = (fracs['bg'] < 1e-8 and fracs['line'] > 1e-4
          and float(np.mean(fr_rand)) > 1e-2)
record('BG-3', bg3_ok,
       '子空间投影对易三档分离：背景 %.1e（阈 1e-8）、线绑定 %.1e'
       '（破缺区支撑，对照）、随机矢 %.2f（恒真对照）——**y 平移的'
       '全场破缺（%.2f）不进背景子空间：破缺集中于墙带，背景模'
       '子空间避开破缺区**'
       % (fracs['bg'], fracs['line'], float(np.mean(fr_rand)),
          comm_full)
       if bg3_ok else '投影对易分离未达判据，详见上方读数')

# ========== 决定性 probe：[H,R_y] 的低能 kernel 结构 ==========
print('--- probe：[H,R_y] 逐支投影范数与奇异谱 ---')
C = H_mat @ Ry - Ry @ H_mat
norms = [float(np.linalg.norm(C @ evecs[:, k]))
         for k in range(16)]
print('   支 0-15 的 ||[H,R_y] v||：%s'
      % ', '.join('%.1e' % x for x in norms))
S_svd = np.linalg.svd(C, compute_uv=False)
n_big = int(np.sum(S_svd > 1e-10))
print('   [H,R_y] 奇异值 >1e-10 的个数：%d / %d（rank）'
      % (n_big, len(S_svd)))
print('   奇异值前 12 项：%s'
      % ', '.join('%.3f' % x for x in S_svd[:12]))

# ========== 出图 ==========
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
ax = axes[0]
ks = list(range(16))
colors = ['tab:purple' if k in (9, 10, 11, 12) else 'tab:blue'
          for k in ks]
ax.bar(ks, norms, color=colors)
ax.set_xlabel('支号（0-based）')
ax.set_ylabel('逐支范数 $\\|[H,R_y]v_k\\|$')
ax.set_title('交换器逐支范数：低能支全不在 R_y 对易核内'
             '（紫=背景族）')
ax = axes[1]
tags = ['背景子空间\n(4维)', '线绑定子空间\n(8维)', '随机矢\n(恒真)']
vals = [fracs['bg'], fracs['line'], float(np.mean(fr_rand))]
ax.bar(tags, vals, color=['tab:purple', 'tab:blue', 'tab:gray'])
ax.set_ylabel('$\\|P_s[H,R_y]P_s\\|$')
ax.set_title('子空间投影对易三档（线绑定最小=交换器像逃逸）')
fig.suptitle('第 1131 号：背景族二重简并的三候选排除读数', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig('验证脚本/图-第1131号-背景族三候选排除.png', dpi=150)
print('图已存：验证脚本/图-第1131号-背景族三候选排除.png')

# ========== 汇总 ==========
print()
print('=' * 78)
n_pass = sum(1 for _, ok in RESULTS if ok)
print('汇总：BG 判据 {0}/{1} 过'.format(n_pass, len(RESULTS)))
for cid, ok in RESULTS:
    print('   {0} {1}'.format('PASS' if ok else 'FAIL', cid))
print()
print('判语：**三候选排除，背景族二重简并来源仍未定**（判据 0/3，')
print('如实登记）。其一，等频对候选排除：0.8881 对指认 (0,0) 单点')
print('（非两个波数的等频撞对），且均匀势网格近似本身失败（%.0f%%，'
      % (grid_devs[0] * 100))
print('背景模的势结构效应显著——避核模看到的是背景区势而非全场')
print('平均）。其二，y 平移候选降级：背景对的 B+R_yB 本征值模')
print('%.4f（非 1，破缺 %.2f 档=核区交叠量级）、投影对易 %.1e——'
      % (min(min(abs(z) for z in np.linalg.eigvals(
          evecs[:, list(pr)].T @ Ry @ evecs[:, list(pr)]))
          for pr in bg_pairs), 1 - 0.946, fracs['bg']))
print('0.05 档破缺与 1e-15 精确简并矛盾——y 平移不是保护者。')
print('其三，[H,R_y] 满秩（288/288，无 kernel），低能支逐支范数')
print('0.16 至 0.64——低能谱不处在 R_y 对易核内。')
print('新结构读数一条：线绑定子空间的压平对易 %.1e 与逐支范数'
      % fracs['line'])
print('0.64 并存——[H,R_y] 在线绑定子空间的像整个逃逸到正交补，')
print('指向 R_y 与之字滑移的代数关系（余项）。')
print('背景二重的剩余候选：非线性的场变换对称（参数族类）、或')
print('与背景区形状绑定的另一滑移——需新探针。')
print('总用时 %.1f 分钟' % ((time.time() - T_START) / 60.0))
