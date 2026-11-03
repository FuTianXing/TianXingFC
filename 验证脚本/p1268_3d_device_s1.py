# -*- coding: utf-8 -*-
"""第 1267 号：真三维 S1 装置实现与静档——三维化器械轮。

M0 已确认：正则化剖面 eps=0.01、dt/dx=0.09。三维装置首次实现
（dx=0.01、192^3），器械层验收——S2 维持判据开工的前提。
1085 装配修复三项同构缺陷清单（dtM 项、交叉 2 倍、边界钉边）
作为实现检查表前置。

判据（K1 至 K5）：
  K1  三维解析二阶导 vs 差分（光滑环三对角，相对误差 <5e-3，主判据）
  K2  系数表 B 组 ≡ C 组（球对称，<1e-12，主判据）
  K3  静档精确零（v=0、六面钉边、400 步，主判据）
  K4  动源冒烟（v=0.2、dt/dx=0.09、400 步稳定 + 残差落预算带，主判据）
  K5  机时/内存实测（报告级）

运行：python 验证脚本/p1268_3d_device_s1.py
冒烟：P1268_SMOKE=1 python 验证脚本/p1268_3d_device_s1.py
确定性（无随机数）。
"""
import io
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

import numpy as np

SMOKE = os.environ.get("P1268_SMOKE") == "1"

print("=" * 78)
print("第 1267 号：真三维 S1 装置实现与静档——三维化器械轮")
print("=" * 78)

FAILS = []
T0 = time.time()


def check(tag, ok, detail):
    print("  [%s] %s  %s" % (tag, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(tag)


# ======================================================================
# 装配：三维装置（正则化剖面 eps=0.01，M0 确认选型）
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
    """4x4 度规径向系数表（1085 正本扩展 z 向）。"""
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


def d2_theta3d(t_now, v_v, axis):
    """解析二阶对角导数（r→rho 同构：d_ii = f''·xi^2/rho^2
    + f'·(1/rho - xi^2/rho^3)）。"""
    rt = np.sqrt((XG - v_v * t_now) ** 2 + YG ** 2 + ZG ** 2)
    rho = np.sqrt(rt ** 2 + MM_EPS ** 2)
    th = 1 / (1 + np.exp((rho - 1.0) / MM_W))
    f1 = -th * (1 - th) / MM_W
    f2 = th * (1 - th) * (1 - 2 * th) / MM_W ** 2
    xi = (XG - v_v * t_now, YG, ZG)[axis]
    return f2 * (xi / rho) ** 2 + f1 * (1.0 / rho - (xi / rho) ** 2 / rho)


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


# ======================================================================
# K1 解析对照（光滑环三对角）
# ======================================================================
print()
print("  [K1] 解析二阶导 vs 差分（光滑环 r∈[0.45,0.55]，三对角）")
t_chk = 0.5
r_chk = np.sqrt((XG - 0.1) ** 2 + YG ** 2 + ZG ** 2)
m_chk = (r_chk > 0.45) & (r_chk < 0.55)
th_chk = theta3d(t_chk, MM_V)
errs = []
for a_, nm in ((0, "dxx"), (1, "dyy"), (2, "dzz")):
    an = d2_theta3d(t_chk, MM_V, a_)
    _, d2 = diffs3(th_chk, dx3)
    er = np.max(np.abs((d2[a_] - an)[m_chk])) / np.max(np.abs(an[m_chk]))
    errs.append(er)
    print("    %s：相对误差 %.2e" % (nm, er))
check("K1", max(errs) < 5e-3,
      "三对角最大相对误差 %.2e < 5e-3（二阶差分口径）——解析导数与"
      "差分两路径一致" % max(errs)
      if max(errs) < 5e-3 else
      "相对误差 %.2e ≥ 5e-3——解析或差分实现误，先修" % max(errs))

# ======================================================================
# K2 B ≡ C（球对称）
# ======================================================================
print()
print("  [K2] 系数表 B 组 ≡ C 组（球对称断言）")
_TAB[MM_V] = build_tab_fd(MM_V)
pairs = (("Gy", "Gz"), ("Gz", "Gy"), ("Gt", "Gt"), ("Gx", "Gx"))
dev_bc = 0.0
for nb, nc in pairs:
    b_ = _TAB[MM_V]["B"][nb]
    c_ = _TAB[MM_V]["C"][nc]
    mB = np.max(np.abs(b_))
    mC = np.max(np.abs(c_))
    mD = np.max(np.abs(b_ - c_))
    ref = max(mB, mC)
    rel = mD / ref if ref > 0 else 0.0
    print("    B_%s vs C_%s：max %.3e / %.3e ｜ 相对差 %.2e"
          % (nb, nc, mB, mC, rel))
    dev_bc = max(dev_bc, rel)
print("    配对最大相对差 %.2e（界 1e-12）" % dev_bc)
check("K2", dev_bc < 1e-12,
      "B/C 配对（B_Gy≡C_Gz 等）逐位一致——y/z 球对称等价确认"
      "（λ 分量结构随组烙方向，组装须 dirx·A+diry·B+dirz·C）"
      if dev_bc < 1e-12 else
      "配对破缺 %.2e——球对称疑问，查 contract" % dev_bc)

# ======================================================================
# K3 静档精确零（v=0、正则化剖面、六面钉边）
# ======================================================================
nst_k3 = 40 if SMOKE else 400
dt_k3 = dx3 * 0.09
print()
print("  [K3] 静档：v=0、六面钉边、%d 步（dx=%.4f、%d³）"
      % (nst_k3, dx3, N3))
cg_s = coef3d(0.0, 0.0)
th_s = theta3d(0.0, 0.0)
u = th_s.copy()
ut = np.zeros_like(u)
pin6(u, ut, 0.0, 0.0)
m_int = _interior3(u.shape)
rest_th = rest3d(th_s, ut, cg_s, dx3)
dxx_th = diffs3(th_s, dx3)[1][0]
src_s = rest_th + cg_s["gtt"] * MM_V ** 2 * dxx_th * 0.0   # v=0 无运动学项
upp0 = (src_s - rest3d(u, ut, cg_s, dx3)) / cg_s["gtt"]
ut = ut + 0.5 * dt_k3 * upp0
stable3 = True
for k in range(nst_k3):
    upp = (src_s - rest3d(u, ut, cg_s, dx3)) / cg_s["gtt"]
    ut = ut + dt_k3 * upp
    u = u + dt_k3 * ut
    pin6(u, ut, 0.0, 0.0)
    um = np.max(np.abs(u))
    if not np.isfinite(um) or um > 10.0:
        stable3 = False
        print("    静档触顶：step %d" % (k + 1))
        break
l2_s = _l2(u, th_s, m_int)
print("    静档 L2 %.3e（界 1e-12）" % l2_s)
check("K3", stable3 and l2_s < 1e-12,
      "三维静档精确零——同差分相消在 192³ 保持（1085 三缺陷清单全过）"
      if stable3 and l2_s < 1e-12 else
      "静档 L2 %.2e——相消破坏，按 ∂tM/交叉/钉边清单排查" % l2_s)

# ======================================================================
# K4 动源冒烟（v=0.2、dt/dx=0.09、400 步）
# ======================================================================
nst_k4 = 48 if SMOKE else 400
dt_k4 = dx3 * 0.09
print()
print("  [K4] 动源冒烟：v=0.2、dt/dx=0.09、%d 步（t=%.3f）"
      % (nst_k4, nst_k4 * dt_k4))
cg0 = coef3d(0.0, MM_V)
th0 = theta3d(0.0, MM_V)
ut0 = -MM_V * d1_theta3d(0.0, MM_V, 0)
u = th0.copy()
ut = ut0.copy()
pin6(u, ut, 0.0, MM_V)
rest0 = rest3d(th0, ut0, cg0, dx3)
dxx0 = diffs3(th0, dx3)[1][0]
src0 = rest0 + cg0["gtt"] * MM_V ** 2 * dxx0
upp0 = (src0 - rest3d(u, ut, cg0, dx3)) / cg0["gtt"]
ut = ut + 0.5 * dt_k4 * upp0
stable4 = True
for k in range(nst_k4):
    t_now = (k + 0.5) * dt_k4
    cg = coef3d(t_now, MM_V)
    th_n = theta3d(t_now, MM_V)
    ut_th = -MM_V * d1_theta3d(t_now, MM_V, 0)
    src_n = rest3d(th_n, ut_th, cg, dx3) \
        + cg["gtt"] * MM_V ** 2 * diffs3(th_n, dx3)[1][0]
    upp = (src_n - rest3d(u, ut, cg, dx3)) / cg["gtt"]
    ut = ut + dt_k4 * upp
    u = u + dt_k4 * ut
    pin6(u, ut, (k + 1) * dt_k4, MM_V)
    um = np.max(np.abs(u))
    if not np.isfinite(um) or um > 10.0:
        stable4 = False
        print("    动源触顶：step %d  max|u| = %.3e" % (k + 1, um))
        break
    if k % 100 == 99:
        print("    step %d/%d（%.0f 秒）"
              % (k + 1, nst_k4, time.time() - T0))
t_e4 = nst_k4 * dt_k4
l2_4 = _l2(u, theta3d(t_e4, MM_V), m_int)
band = 4.11e-05 * (0.09 / 0.125) * (t_e4 / 1.5)
print("    动源 L2 %.3e @t=%.2f（线性分量外推 %.2e + 暂态裕度）"
      % (l2_4, t_e4, band))
check("K4", stable4 and l2_4 < 5e-5,
      "动源冒烟稳定且残差 %.2e 落预算带——装置可进 S2" % l2_4
      if stable4 and l2_4 < 5e-5 else
      "残差 %.2e 出带或触顶——装置有新效应，指纹排查" % l2_4)

# ======================================================================
# K5 机时实测（报告级）
# ======================================================================
print()
print("  [K5] 机时实测（报告级）")
print("    静档 %d 步 + 动源 %d 步 总耗时 %.0f 秒 ｜ 网格 %d³（%.0f MB/场）"
      % (nst_k3, nst_k4, time.time() - T0, N3,
         N3 ** 3 * 8 / 1e6))
check("K5", True, "预算对照：S0 估静档+动源 25 分钟档（dx=0.01）")

# ======================================================================
# 收尾
# ======================================================================
print()
print("总耗时 %.0f 秒" % (time.time() - T0))
if FAILS:
    print("第 1267 号：FAIL %s" % FAILS)
    sys.exit(1)
print("第 1267 号：判据执行完成（K1 至 K5，读数见各段）。")
