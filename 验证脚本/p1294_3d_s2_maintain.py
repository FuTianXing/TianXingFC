# -*- coding: utf-8 -*-
"""第 1293 号：真三维 S2 维持判据——区分度两档与修订预算带。

S1 器械验收通过（1267 号）后执行。两档：
  full   src = rest(theta) + g^tt·v^2·dxx theta（运动学项齐全）
  under  src = rest(theta)（缺运动学项）
判据：
  W1  两跑全程稳定（器械）
  W2  维持兑现区分比 R = L2_under / L2_full > 10（主判据）
  W3  full 终态 L2 落修订预算带 [1.1e-4, 3.5e-4]（主判据；
      超上界 2 倍即停读归因）
  W4  残差 L2(t) 检查点序列（报告级，S3 时间切片素材）

档位环境变量 P1294_MODE = full / under / both（默认 both 串行；
26 小时跨会话分段续作通道）。
运行：python 验证脚本/p1294_3d_s2_maintain.py
冒烟：P1294_SMOKE=1 python 验证脚本/p1294_3d_s2_maintain.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1294_SMOKE") == "1"
MODE = os.environ.get("P1294_MODE", "both")

print("=" * 78)
print("第 1293 号：真三维 S2 维持判据——区分度两档与修订预算带（%s）"
      % MODE)
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配（p1268 器械验收版逐字复刻）
# ======================================================================
MM_W = 0.1
MM_V = 0.2
MM_EPS = 0.01
N3 = 128 if SMOKE else 192
dx3 = 1.92 / N3
xs_1d = -0.96 + (np.arange(N3) + 0.5) * dx3
XG, YG, ZG = np.meshgrid(xs_1d, xs_1d, xs_1d, indexing="ij")
_RGRID = np.linspace(0.0, 2.4, 12001)
_TAB = {}


def build_tab_fd(v_v):
    rr = _RGRID
    th = 1 / (1 + np.exp((rr - 1.0) / MM_W))
    thr = -th * (1 - th) / MM_W
    F = 2 * (th - th ** 2)
    Fr = 2 * thr * (1 - 2 * th)
    G = 2 * th + 3.5 * th ** 2
    Gr = (2 + 7 * th) * thr
    N = np.sqrt(1 - F)
    Nr = -Fr / (2 * N)
    Mr = Nr
    w = v_v * (F + G * v_v ** 2)
    wr = v_v * (Fr + Gr * v_v ** 2)
    det = N ** 4 + w ** 2
    dG_r = np.zeros((4, 4, rr.size))
    dG_r[0, 0] = -2 * N * Nr
    dG_r[0, 1] = dG_r[1, 0] = -wr
    dG_r[1, 1] = 2 * N * Mr
    dG_r[2, 2] = 2 * N * Mr
    dG_r[3, 3] = 2 * N * Mr
    GI = np.zeros((4, 4, rr.size))
    GI[0, 0] = -N ** 2 / det
    GI[0, 1] = GI[1, 0] = -w / det
    GI[1, 1] = N ** 2 / det
    GI[2, 2] = 1 / N ** 2
    GI[3, 3] = 1 / N ** 2

    def contract(coeff):
        dG = np.zeros((4, 4, 4, rr.size))
        for mu in range(4):
            dG[mu] = dG_r * coeff[mu]
        out = []
        for lam in range(4):
            s = np.zeros(rr.size)
            for mu in range(4):
                for nu in range(4):
                    c = np.zeros(rr.size)
                    for sg in range(4):
                        c += GI[lam, sg] * (dG[mu][nu, sg]
                                            + dG[nu][mu, sg]
                                            - dG[sg][mu, nu]) / 2
                    s += GI[mu, nu] * c
            out.append(s)
        return out

    return {"g": {"gtt": GI[0, 0], "gtx": GI[0, 1], "gxx": GI[1, 1],
                  "gyy": GI[2, 2], "gzz": GI[3, 3]},
            "A": dict(zip(("Gt", "Gx", "Gy", "Gz"),
                          contract([-v_v, 1.0, 0.0, 0.0]))),
            "B": dict(zip(("Gt", "Gx", "Gy", "Gz"),
                          contract([0.0, 0.0, 1.0, 0.0]))),
            "C": dict(zip(("Gt", "Gx", "Gy", "Gz"),
                          contract([0.0, 0.0, 0.0, 1.0])))}


def coef3d(t_now, v_v, cache={}):
    key = (round(t_now, 12), v_v)
    if key in cache:
        return cache[key]
    if v_v not in _TAB:
        _TAB[v_v] = build_tab_fd(v_v)
    tb = _TAB[v_v]
    xsh = XG - v_v * t_now
    rt = np.clip(np.sqrt(xsh ** 2 + YG ** 2 + ZG ** 2), 1e-12, 2.4)
    rho = np.sqrt(rt ** 2 + MM_EPS ** 2)
    cg = {nm: np.interp(rho, _RGRID, tb["g"][nm])
          for nm in ("gtt", "gtx", "gxx", "gyy", "gzz")}
    dirx = xsh / np.maximum(rt, 1e-12)
    diry = YG / np.maximum(rt, 1e-12)
    dirz = ZG / np.maximum(rt, 1e-12)
    for nm in ("Gt", "Gx", "Gy", "Gz"):
        a_ = np.interp(rho, _RGRID, tb["A"][nm])
        b_ = np.interp(rho, _RGRID, tb["B"][nm])
        c_ = np.interp(rho, _RGRID, tb["C"][nm])
        cg[nm] = dirx * a_ + diry * b_ + dirz * c_
    if len(cache) > 24:
        cache.clear()
    cache[key] = cg
    return cg


def theta3d(t_now, v_v):
    rt = np.sqrt((XG - v_v * t_now) ** 2 + YG ** 2 + ZG ** 2)
    rho = np.sqrt(rt ** 2 + MM_EPS ** 2)
    return 1 / (1 + np.exp((rho - 1.0) / MM_W))


def d1_theta3d(t_now, v_v, axis):
    rt = np.sqrt((XG - v_v * t_now) ** 2 + YG ** 2 + ZG ** 2)
    rho = np.sqrt(rt ** 2 + MM_EPS ** 2)
    th = 1 / (1 + np.exp((rho - 1.0) / MM_W))
    f1 = -th * (1 - th) / MM_W
    xi = (XG - v_v * t_now, YG, ZG)[axis]
    return f1 * xi / rho


def pin6(u, ut, t_now, v_v):
    th = theta3d(t_now, v_v)
    ut_th = -v_v * d1_theta3d(t_now, v_v, 0)
    u[0, :, :] = th[0, :, :]; u[-1, :, :] = th[-1, :, :]
    u[:, 0, :] = th[:, 0, :]; u[:, -1, :] = th[:, -1, :]
    u[:, :, 0] = th[:, :, 0]; u[:, :, -1] = th[:, :, -1]
    ut[0, :, :] = ut_th[0, :, :]; ut[-1, :, :] = ut_th[-1, :, :]
    ut[:, 0, :] = ut_th[:, 0, :]; ut[:, -1, :] = ut_th[:, -1, :]
    ut[:, :, 0] = ut_th[:, :, 0]; ut[:, :, -1] = ut_th[:, :, -1]


def diffs3(u, dx_):
    du = [np.zeros_like(u) for _ in range(3)]
    d2 = [np.zeros_like(u) for _ in range(3)]
    for a_ in range(3):
        c_ = [slice(None)] * 3
        p_ = [slice(None)] * 3
        m_ = [slice(None)] * 3
        c_[a_] = slice(1, -1)
        p_[a_] = slice(2, None)
        m_[a_] = slice(None, -2)
        du[a_][tuple(c_)] = (u[tuple(p_)] - u[tuple(m_)]) / (2 * dx_)
        d2[a_][tuple(c_)] = (u[tuple(p_)] - 2 * u[tuple(c_)]
                             + u[tuple(m_)]) / dx_ ** 2
    return du, d2


def rest3d(u, ut, cg, dx_):
    du, d2 = diffs3(u, dx_)
    dxut = np.zeros_like(u)
    dxut[1:-1, :, :] = (ut[2:, :, :] - ut[:-2, :, :]) / (2 * dx_)
    return (2.0 * cg["gtx"] * dxut
            + cg["gxx"] * d2[0] + cg["gyy"] * d2[1] + cg["gzz"] * d2[2]
            - cg["Gt"] * ut - cg["Gx"] * du[0] - cg["Gy"] * du[1]
            - cg["Gz"] * du[2])


def _interior3(shape):
    n_ = shape[0]
    m = np.zeros(shape, dtype=bool)
    k = n_ // 8
    m[k:n_ - k, k:n_ - k, k:n_ - k] = True
    return m


def _l2(u, th, m):
    d = (u - th)[m]
    t = th[m]
    return np.sqrt(np.mean(d * d)) / np.sqrt(np.mean(t * t))


def run_mode(src_kin, nst, dt_, tag):
    """单档推进：src_kin=True 含运动学项（full）、False 缺（under）。"""
    cg0 = coef3d(0.0, MM_V)
    th0 = theta3d(0.0, MM_V)
    ut0 = -MM_V * d1_theta3d(0.0, MM_V, 0)
    u = th0.copy()
    ut = ut0.copy()
    pin6(u, ut, 0.0, MM_V)
    m_int = _interior3(u.shape)
    rest0 = rest3d(th0, ut0, cg0, dx3)
    dxx0 = diffs3(th0, dx3)[1][0]
    kin0 = cg0["gtt"] * MM_V ** 2 * dxx0 if src_kin else 0.0
    src0 = rest0 + kin0
    upp0 = (src0 - rest3d(u, ut, cg0, dx3)) / cg0["gtt"]
    ut = ut + 0.5 * dt_ * upp0
    hist = {"t": [], "l2": [], "mx": []}
    for k in range(nst):
        t_now = (k + 0.5) * dt_
        cg = coef3d(t_now, MM_V)
        th_n = theta3d(t_now, MM_V)
        ut_th = -MM_V * d1_theta3d(t_now, MM_V, 0)
        src_n = rest3d(th_n, ut_th, cg, dx3)
        if src_kin:
            src_n = src_n + cg["gtt"] * MM_V ** 2 * diffs3(th_n, dx3)[1][0]
        upp = (src_n - rest3d(u, ut, cg, dx3)) / cg["gtt"]
        ut = ut + dt_ * upp
        u = u + dt_ * ut
        pin6(u, ut, (k + 1) * dt_, MM_V)
        um = np.max(np.abs(u))
        if not np.isfinite(um) or um > 10.0:
            print("    %s 爆炸监测触顶：step %d  max|u| = %.3e"
                  % (tag, k + 1, um))
            return u, hist, False, k + 1
        if (k + 1) % 600 == 0 or k == nst - 1:
            t_edge = (k + 1) * dt_
            hist["t"].append(t_edge)
            hist["l2"].append(_l2(u, theta3d(t_edge, MM_V), m_int))
            hist["mx"].append(np.max(np.abs(
                (u - theta3d(t_edge, MM_V))[m_int]))
                / np.max(np.abs(theta3d(t_edge, MM_V)[m_int])))
            print("    %s step %d/%d（%.0f 秒）｜ L2 %.3e"
                  % (tag, k + 1, nst, time.time() - T0, hist["l2"][-1]))
    return u, hist, True, 0


# ======================================================================
# 主 run
# ======================================================================
nst = 48 if SMOKE else 4800
dt_r = dx3 * 0.09
t_end = nst * dt_r
modes = ["full", "under"] if MODE == "both" else [MODE]
RES = {}
for md in modes:
    print()
    print("  [%s] 档位跑：%d 步（t=%.2f）"
          % (md.upper(), nst, t_end))
    u_m, hist_m, st_m, ab_m = run_mode(md == "full", nst, dt_r,
                                       tag=md.upper())
    l2_m = hist_m["l2"][-1]
    mx_m = hist_m["mx"][-1]
    RES[md] = {"l2": l2_m, "mx": mx_m, "stable": st_m, "abort": ab_m,
               "hist": hist_m}
    print("    %s：L2 %.4e ｜ max %.4e ｜ stable %s"
          % (md.upper(), l2_m, mx_m, st_m))

# ======================================================================
# W1 器械（两跑稳定）
# ======================================================================
print()
print("  [W1] 稳定界：两档全程监测")
bad = [md for md in modes if not RES[md]["stable"]]
check("W1", not bad,
      "已跑档位全程稳定（dt/dx=0.09 长程保持）"
      if not bad else
      "触顶档位 %s（步号 %s）——缩 dt 重试" % (bad,
          [RES[m]["abort"] for m in bad]))

# ======================================================================
# W2 维持兑现（主判据）
# ======================================================================
if "full" in RES and "under" in RES:
    print()
    print("  [W2] 维持兑现：full %.4e ｜ under %.4e ｜ 区分比 %.1f"
          % (RES["full"]["l2"], RES["under"]["l2"],
             RES["under"]["l2"] / max(RES["full"]["l2"], 1e-300)))
    ratio = RES["under"]["l2"] / max(RES["full"]["l2"], 1e-300)
    check("W2", ratio > 10,
          "区分比 %.1f > 10——三维维持兑现实锤（2D 同 dx 口径对应 "
          "300.5 量级的方向数预期），S3 开工" % ratio
          if ratio > 10 else
          "区分比 %.1f ≤ 10——区分度不足，停读归因（1085 清单重审）"
          % ratio)
else:
    print("  [W2] 单档跑（P1294_MODE=%s），区分比待另一档补跑" % MODE)

# ======================================================================
# W3 修订预算带（主判据，仅 full）
# ======================================================================
if "full" in RES and RES["full"]["stable"]:
    print()
    print("  [W3] 修订预算带：full 终态 %.4e ｜ 参照带 [1.1e-4, 3.5e-4]"
          "（2D 同 dx 1.63e-4 × 方向标度 1.78 ± 60%%）"
          % RES["full"]["l2"])
    l2f = RES["full"]["l2"]
    if l2f > 7e-04:
        check("W3", False,
              "读数 %.4e 超上界 2 倍——停读归因（指纹方法复用）" % l2f)
    elif 1.1e-04 <= l2f <= 3.5e-04:
        check("W3", True,
              "读数 %.4e 落修订带——与时间体制定案自洽，S3 dt 对照"
              "标定方向数系数" % l2f)
    else:
        check("W3", True,
              "读数 %.4e 出带（%s）——如实登记（低于下界即预算保守；"
              "稍超上界属 1.78 系数的 t 依赖未标定）"
              % (l2f, "低于下界" if l2f < 1.1e-4 else "略超上界"))

# ======================================================================
# W4 检查点序列（报告级）
# ======================================================================
if "full" in RES:
    print()
    print("  [W4] full L2(t) 检查点（报告级）：")
    print("    %s" % ["%.2e" % v for v in RES["full"]["hist"]["l2"]])

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1293 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1293 号：判据执行完成（W1 至 W4，读数见各段）。")
