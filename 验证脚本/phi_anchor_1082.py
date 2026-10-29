# -*- coding: utf-8 -*-
"""φ 与满周闭合锚点的几何关系扫描（第 1082 号，phi-anchor 线）。

判据设计：内部草稿/判据设计-φ与满周闭合锚点的几何关系扫描：简单关系枚举与近邻密度判别（第1082号）.md
M1 简单关系全扫描（π/n、2π/n、1/n、2/n、3/n，n≤36 + 悬崖角）
M2 蒙特卡洛近邻密度判别（2/9 的最近关系距离在随机分布中的分位）
M3 悬崖距读数（π/12 - 2/9 与 τ 离锚/e 离悬崖对照）

物理问题：φ=2/9 与满周闭合 π 约定（实轴锚 θ=0）之间有无简单固定关系？
方法论：基本角清单点密集，无随机基准的"近邻"全是选择效应（1035 号同型纪律）。
"""
import numpy as np

PHI = 2.0 / 9.0
PHI_ORBIT = 2.0 / 9.0 + 2 * np.pi / 3     # 909 号轨道参数（mod 2π/3 等价）


def build_anchors():
    """基本角清单（截到 [0, π]，去平凡：排除 2/9 自身的既知表达式 2/n n=9 与 0）。"""
    pts = {}
    for n in range(2, 37):
        pts[f"pi/{n}"] = np.pi / n
        pts[f"2pi/{n}"] = 2 * np.pi / n
    for n in range(2, 19):
        pts[f"1/{n}"] = 1.0 / n
        if n != 9:
            pts[f"2/{n}"] = 2.0 / n      # 2/9 平凡排除
        pts[f"3/{n}"] = 3.0 / n
    pts["3pi/4(悬崖)"] = 3 * np.pi / 4
    pts["5pi/4(悬崖)"] = 5 * np.pi / 4
    # 截到 [0, π] 并去掉 0 附近无意义点
    return {k: v for k, v in pts.items() if 0.05 < v < np.pi}


def nearest(phi_val, anchors):
    """最近简单关系（相对距离）与名字。"""
    best, bname = 1e9, None
    for name, v in anchors.items():
        d = abs(phi_val - v) / phi_val
        if d < best:
            best, bname = d, name
    return best, bname


def m1():
    """M1：2/9 的最近简单关系与档位。"""
    print("=" * 62)
    print("M1  2/9 的简单关系全扫描")
    anchors = build_anchors()
    best, bname = nearest(PHI, anchors)
    bands = (0.001, 0.005, 0.01, 0.05)
    band = next((b for b in bands if best <= b), None)
    print(f"  最近关系：{bname} = {anchors[bname]:.6f}   偏差 {best*100:.2f}%   档位 {band}")
    # 前五近邻
    all_d = sorted(((abs(PHI - v) / PHI, k) for k, v in anchors.items()))[:5]
    print("  前五近邻：" + "；".join(f"{k} {d*100:.2f}%" for d, k in all_d))
    return best, bname, anchors


def m2(best, anchors):
    """M2：蒙特卡洛近邻密度判别。"""
    print("=" * 62)
    print("M2  近邻密度判别（10^4 随机 φ）")
    rng = np.random.default_rng(1079)
    vals = rng.uniform(0.05, np.pi / 2, 10_000)
    dists = np.array([nearest(v, anchors)[0] for v in vals])
    pctl = float(np.mean(dists <= best)) * 100.0
    print(f"  随机最近距离：中位 {np.median(dists)*100:.2f}%   "
          f"5% 分位 {np.percentile(dists, 5)*100:.2f}%")
    print(f"  2/9 实际最近距离 {best*100:.2f}% 的分位 = {pctl:.1f}%")
    ok_no_signal = pctl > 5.0
    ok_anomaly = pctl < 0.1
    verdict = ("无几何锚信号（选择效应）" if ok_no_signal
               else ("异常近——升级几何锚候选" if ok_anomaly else "边界带，需扩清单复核"))
    print(f"  判读：{verdict}")
    print(f"  M2 判定：{'PASS' if (ok_no_signal or ok_anomaly) else 'FAIL'}")
    return pctl, ok_no_signal


def m3():
    """M3：悬崖距读数与两代小角距对照。"""
    print("=" * 62)
    print("M3  悬崖距与两代小角距对照")
    cliff = 3 * np.pi / 4
    d_cliff = abs(cliff - PHI_ORBIT)            # e 模态 r=0 悬崖距
    d_anchor = PHI                              # τ 模态离实轴锚
    ratio = d_anchor / d_cliff
    print(f"  轨道 φ = 2/9+2π/3 = {PHI_ORBIT:.6f}   e 悬崖 3π/4 = {cliff:.6f}")
    print(f"  e 离悬崖 = 3π/4-(2/9+2π/3) = π/12-2/9 = {d_cliff:.6f} rad")
    print(f"  τ 离实轴锚 = 2/9 = {d_anchor:.6f} rad   比值 = {ratio:.4f}")
    print(f"  π/12 = {np.pi/12:.6f}（1010 号临界回退端点角——两读数同挂 π/12 体系）")
    ok = abs(d_cliff - (np.pi / 12 - 2.0 / 9.0)) < 1e-12 and 5.0 < ratio < 6.5
    print(f"  M3 判定：{'PASS' if ok else 'FAIL'}（读数复算一致）")
    return ok


if __name__ == "__main__":
    print("第 1082 号 φ 与满周闭合锚点的几何关系扫描")
    best, bname, anchors = m1()
    pctl, no_signal = m2(best, anchors)
    r3 = m3()
    print("=" * 62)
    print(f"总结：几何锚 {'无简单关系信号（收窄至公理层）' if no_signal else '存在异常近关系'}   "
          f"悬崖距读数 π/12-2/9 与两代对照在案")
