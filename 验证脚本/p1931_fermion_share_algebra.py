# -*- coding: utf-8 -*-
"""第 1931 号：费米分支份额代数判据（F1 至 F5）。

判据先于实现：
F1 费米谱与截断：a†a 本征值 {0,1}；a|1>=|0>，a|0>=0，a†|0>=|1>，a†|1>=0。
F2 费米代数：{a,a†}=I，aa†=I-N，[a,a†]=I-2N。
F3 玻色对照：子空间 n<M 上 [a,a†]=1、aa†=N+1。
F4 恒真检验：错误分支（把玻色式 aa†=N+1 套到费米 2×2）在 |1> 上的读数应为 2，
   与正确值 0 相差 2，故 F2 的等零判据有区分力。
F5 跨模式反对易：两模费米 Fock 上 {a1,a2†}=0，[a1,a2†] 的谱范数为 2。

可逆性等级：判据稳健（代数恒等式，换表示/换基不翻）。
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

TOL = 1e-15
results = []


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(('PASS ' if ok else 'FAIL ') + name + '：' + detail)


# ---------- 构造 ----------
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

# 费米：a = |0><1|（消灭 1 得 0），a† = |1><0|
a_f = np.array([[0, 1], [0, 0]], dtype=complex)
ad_f = a_f.conj().T
N_f = ad_f @ a_f

# 玻色：截断 M=9（n=0..8），a|n>=sqrt(n)|n-1>, a†|n>=sqrt(n+1)|n+1>（末态截断）
M = 9
a_b = np.zeros((M, M), dtype=complex)
for n in range(1, M):
    a_b[n - 1, n] = np.sqrt(n)
ad_b = a_b.conj().T
N_b = ad_b @ a_b

print('=' * 68)
print('冒烟：维度 2x2 / 9x9；厄米性；基正交')

smoke = np.allclose(a_f + ad_f, (a_f + ad_f).conj().T, atol=TOL)
check('S1 厄米组合', smoke, 'a+a† 厄米偏差 %.2e' % np.max(np.abs((a_f + ad_f) - (a_f + ad_f).conj().T)))

# ---------- F1 ----------
ev = np.linalg.eigvalsh(N_f)
check('F1a 费米谱 {0,1}', np.allclose(ev, [0, 1], atol=TOL), 'a†a 本征值 = %s' % np.round(ev, 15))
v0 = np.array([1, 0], dtype=complex)
v1 = np.array([0, 1], dtype=complex)
check('F1b a|1>=|0>', np.allclose(a_f @ v1, v0, atol=TOL), '残差 %.2e' % np.max(np.abs(a_f @ v1 - v0)))
check('F1c a|0>=0', np.allclose(a_f @ v0, 0, atol=TOL), '残差 %.2e' % np.max(np.abs(a_f @ v0)))
check('F1d a†|0>=|1>', np.allclose(ad_f @ v0, v1, atol=TOL), '残差 %.2e' % np.max(np.abs(ad_f @ v0 - v1)))
check('F1e a†|1>=0（截断）', np.allclose(ad_f @ v1, 0, atol=TOL), '残差 %.2e' % np.max(np.abs(ad_f @ v1)))

# ---------- F2 ----------
anti = a_f @ ad_f + ad_f @ a_f
res_anti = np.max(np.abs(anti - I2))
check('F2a {a,a†}=I', res_anti < TOL, '残差 %.2e' % res_anti)
res_aa = np.max(np.abs(a_f @ ad_f - (I2 - N_f)))
check('F2b aa†=I-N', res_aa < TOL, '残差 %.2e' % res_aa)
res_com = np.max(np.abs((a_f @ ad_f - ad_f @ a_f) - (I2 - 2 * N_f)))
check('F2c [a,a†]=I-2N', res_com < TOL, '残差 %.2e' % res_com)

# ---------- F3 玻色对照（排除末态截断：n<M-1） ----------
P = np.eye(M - 1, M)  # 投影到 n=0..M-2
res_b1 = np.max(np.abs(P @ (a_b @ ad_b - ad_b @ a_b - np.eye(M)) @ P.T))
check('F3a 玻色 [a,a†]=1（n<M-1）', res_b1 < 1e-12, '残差 %.2e' % res_b1)
res_b2 = np.max(np.abs(P @ (a_b @ ad_b - (N_b + np.eye(M))) @ P.T))
check('F3b 玻色 aa†=N+1（n<M-1）', res_b2 < 1e-12, '残差 %.2e' % res_b2)

# ---------- F4 恒真检验：错误分支 ----------
wrong_aa = N_f + I2  # 把玻色式套到费米
val_wrong = (v1.conj() @ (wrong_aa @ v1)).real
val_right = (v1.conj() @ ((a_f @ ad_f) @ v1)).real
check('F4 错误分支可区分', abs(val_wrong - val_right - 2) < TOL,
      '错误式在 |1> 给 %.6f，正确式给 %.6f，差 %.6f' % (val_wrong, val_right, val_wrong - val_right))

# ---------- F5 跨模式反对易 ----------
# a1 = a ⊗ I，a2 = (-1)^N ⊗ a（Jordan-Wigner 符号）
a1 = np.kron(a_f, I2)
a2 = np.kron(sz, a_f)
ad1 = a1.conj().T
ad2 = a2.conj().T
anti12 = a1 @ ad2 + ad2 @ a1
res_a12 = np.max(np.abs(anti12))
sv = np.linalg.svd(a1 @ ad2 - ad2 @ a1, compute_uv=False)
check('F5a {a1,a2†}=0', res_a12 < TOL, '残差 %.2e' % res_a12)
check('F5b [a1,a2†] 谱范数=2', abs(sv[0] - 2) < TOL, '谱范数 %.15f' % sv[0])

# ---------- 汇总 ----------
n_pass = sum(1 for _, ok, _ in results if ok)
print('=' * 68)
print('判据 %d/%d 通过' % (n_pass, len(results)))
print('可逆性等级：判据稳健（代数恒等式）')

# ---------- 图 ----------
names = [r[0] for r in results]
vals = []
for name, ok, detail in results:
    import re
    m = re.search(r'([0-9.]+(?:e[-+]?[0-9]+)?)\s*$', detail)
    vals.append(float(m.group(1)) if m else (0.0 if ok else 1.0))
fig, ax = plt.subplots(figsize=(9, 4.2))
colors = ['#5cb85c' if ok else '#d9534f' for _, ok, _ in results]
ax.barh(range(len(results)), [max(v, 1e-18) for v in vals], color=colors)
ax.set_yticks(range(len(results)))
ax.set_yticklabels(names, fontsize=8)
ax.set_xscale('log')
ax.set_xlabel('末项读数（对数；恒真检验为 2 的差额）')
ax.set_title('第 1931 号 费米分支份额代数：判据残差')
ax.grid(axis='x', alpha=0.25)
fig.tight_layout()
out = 'images/p1931_fermion_share_algebra.png'
fig.savefig(out, dpi=150)
print('图已保存：' + out)
