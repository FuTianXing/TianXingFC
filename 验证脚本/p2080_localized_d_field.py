"""第 2080 号：局域 D 场的粗粒化判据——D(x) 温度场化的统计结构与场分辨（L1 至 L4）

判据（先行登记，2026-12-07，纸笔定稿后实现）：
L1 统计结构：均匀场（von Mises κ=2）下，固定中心子块的局域 D 在独立场实现间的散布
   std 随子块点数 N_R 按 -1/2 幂律下降：三档 R=3,5,9 的散布比 r1=std49/std121 ∈ [1.3,2.0]、
   r2=std121/std361 ∈ [1.3,2.2]，且单调递减（-1/2 幂律给 1.57 与 1.73）。
L2 场分辨：双区场（左 κ=2、右 κ=0），R=9 时左区局域 D 均值 ∈ [0.25, 0.36]
   （理论 1-I1/I0(2)=0.302）、右区均值 > 0.88、两区差 > 0.4。
L4 恒真检验：全随机场（κ=0 全场），左右区局域 D 均值均 > 0.93 且差 < 0.03
   （0.93 门按 κ=0 有限样本偏置 E|g|≈0.8/sqrt(N_R)≈0.04 从 1 扣除预算：0.95 理论门在 N_R=361 会卡边）
   ——判据不得把无结构场误读为温度场。
L3 退化边界（声明不立判据）：R=0（单格点）D≡0，局域化定义在亚关联尺度退化。

模型：z_i = e^{iΦ_i}，Φ_i ~ von Mises(κ)，理论 |g| = I1(κ)/I0(κ)，D = 1-|g|。
局域 D_R(x)：以 x 为中心边长 2R+1 的方形子块内取 D = 1-|⟨z⟩|/sqrt(⟨|z|²⟩)。
容差：全局冒烟 N=4096 时 |g| 标准误 1.6%，5% 门；L1 斜率门由三档估计误差定。
可逆性等级：判据稳健（换种子、换中心网格不翻）。
"""
import numpy as np
from scipy.special import i0e, i1e

RNG = np.random.default_rng(20261207)
L = 64
GRID_STEP = 8


def von_mises_field(kappa, left_kappa=None, L=L):
    """生成相位场；left_kappa 给定时左半用 left_kappa、右半用 kappa（双区场）。"""
    shape = (L, L)
    if left_kappa is None:
        phi = RNG.vonmises(0.0, kappa, shape)
    else:
        phi = np.empty(shape)
        phi[:, : L // 2] = RNG.vonmises(0.0, left_kappa, (L, L // 2))
        phi[:, L // 2:] = RNG.vonmises(0.0, kappa, (L, L // 2))
    return np.exp(1j * phi)


def local_D(z, cx, cy, R):
    """周期 wrap 的方形子块局域 D。"""
    idx = np.arange(-R, R + 1)
    xs = (cx + idx) % L
    ys = (cy + idx) % L
    block = z[np.ix_(ys, xs)]
    g = np.abs(block.mean()) / np.sqrt(np.mean(np.abs(block) ** 2))
    return 1.0 - g


def theory_D(kappa):
    return 1.0 - i1e(kappa) / i0e(kappa)


def centers(xlo, xhi, ylo=8, yhi=L - 8, step=GRID_STEP):
    return [(x, y) for x in range(xlo, xhi, step) for y in range(ylo, yhi, step)]


def main():
    print("第 2080 号 局域 D 场的粗粒化判据")
    results = []

    # 冒烟：全局 |g| 对 von Mises 理论值
    z = von_mises_field(2.0)
    g = np.abs(z.mean()) / np.sqrt(np.mean(np.abs(z) ** 2))
    d_meas, d_th = 1 - g, theory_D(2.0)
    print(f"[冒烟] 全局 D {d_meas:.4f}（理论 {d_th:.4f}，相对偏差 {abs(d_meas-d_th)/d_th*100:.1f}%）")
    assert abs(d_meas - d_th) / d_th < 0.05, "全局 D 偏离 von Mises 理论值"

    # L1 统计结构：独立场实现间散布的幂律（重叠子块相关会污染散布估计，见过程记录）
    stds = []
    for R in (3, 5, 9):
        vals = np.array([local_D(von_mises_field(2.0), L // 2, L // 2, R) for _ in range(300)])
        N_R = (2 * R + 1) ** 2
        stds.append(vals.std())
        print(f"L1 R={R}: N_R={N_R}, 局域 D 均值 {vals.mean():.4f}, 独立实现散布 std {vals.std():.4f}")
    r1, r2 = stds[0] / stds[1], stds[1] / stds[2]
    l1 = 1.3 <= r1 <= 2.0 and 1.3 <= r2 <= 2.2 and stds[0] > stds[1] > stds[2]
    print(f"L1 散布比 r1 {r1:.3f}（门 [1.3,2.0]，幂律 1.57）、r2 {r2:.3f}（门 [1.3,2.2]，幂律 1.73）"
          f" → {'PASS' if l1 else 'FAIL'}")
    results.append(("L1", l1))

    # L2 场分辨：双区场
    z = von_mises_field(0.0, left_kappa=2.0)
    R = 9
    left = np.array([local_D(z, cx, cy, R) for cx, cy in centers(8, L // 2 - 8)])
    right = np.array([local_D(z, cx, cy, R) for cx, cy in centers(L // 2 + 8, L - 8)])
    l2 = (0.25 <= left.mean() <= 0.36) and right.mean() > 0.88 and (right.mean() - left.mean()) > 0.4
    print(f"L2 双区场：左区 {left.mean():.4f}（理论 {theory_D(2.0):.4f}），右区 {right.mean():.4f}，"
          f"差 {right.mean()-left.mean():.3f} → {'PASS' if l2 else 'FAIL'}")
    results.append(("L2", l2))

    # L4 恒真检验：全随机场
    z = von_mises_field(0.0)
    left = np.array([local_D(z, cx, cy, R) for cx, cy in centers(8, L // 2 - 8)])
    right = np.array([local_D(z, cx, cy, R) for cx, cy in centers(L // 2 + 8, L - 8)])
    l4 = left.mean() > 0.93 and right.mean() > 0.93 and abs(right.mean() - left.mean()) < 0.03
    print(f"L4 全随机场：左 {left.mean():.4f}，右 {right.mean():.4f}，差 {abs(right.mean()-left.mean()):.4f}"
          f" → {'PASS' if l4 else 'FAIL'}")
    results.append(("L4", l4))

    n_pass = sum(1 for _, ok in results if ok)
    print(f"判据 {n_pass}/3 通过（L3 为退化边界声明，不占判据计数）")
    return 0 if n_pass == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
