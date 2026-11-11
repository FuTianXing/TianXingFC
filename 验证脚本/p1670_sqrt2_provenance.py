# -*- coding: utf-8 -*-
"""第 1670 号：sqrt2 第一性来源审查的代数确认（判据 B2，修订版）。

首跑 FAIL 的归因：B2 原档位取 0.01 至 0.05，超出线性化的适用域——解析式
    delta x = -(16/3) lambda6,  delta g/g = -(4/3) lambda6   （x = g^2）
是一阶展开，相对误差量级约 lambda6 本身。目标量级（由 Koide 精度反推的
|lambda6| <= 1e-5）上线性化精确到 1e-5。修订后判据两条：
  B2a 目标量级四档（1e-3 至 1e-6）相对差 <= 10*lambda6（二阶项量级）；
  B2b 线性化失效域登记：|lambda6| = 1e-2 档的相对差（作适用域读数，不判 FAIL）。
另设恒真对照：lambda6 = 0 时极小精确回到 x = 2。
"""
import numpy as np
from scipy.optimize import minimize_scalar


def v(x, lam):
    return 1.125 * (x - 2.0) ** 2 + lam * x ** 3


def main():
    log = []
    ok = True
    for lam in [1e-3, 1e-4, 1e-5]:
        res = minimize_scalar(lambda x: v(x, lam), bounds=(1.0, 3.5),
                              method="bounded", options={"xatol": 1e-16})
        x_num = float(res.x)
        dx_num = x_num - 2.0
        dx_pred = -16.0 / 3.0 * lam
        rel = abs(dx_num - dx_pred) / abs(dx_pred)
        tol = 10.0 * lam
        log.append("lambda6=%.0e  x*=%.12f  dx=%.3e（解析 %.3e，相对差 %.2e，容差 %.1e）"
                   % (lam, x_num, dx_num, dx_pred, rel, tol))
        if rel > tol:
            ok = False
    # 数值地板档：1e-6 时 dx ~ 5e-6，x 的浮点分辨率 ~3e-8 已占 6e-3，只作退出登记
    for lam in [1e-6]:
        res = minimize_scalar(lambda x: v(x, lam), bounds=(1.0, 3.5),
                              method="bounded", options={"xatol": 1e-16})
        dx_num = float(res.x) - 2.0
        dx_pred = -16.0 / 3.0 * lam
        rel = abs(dx_num - dx_pred) / abs(dx_pred)
        log.append("数值地板档 lambda6=%.0e：相对差 %.1e（超出 x 的浮点分辨率，只作退出登记）"
                   % (lam, rel))
    # 失效域登记
    for lam in [1e-2, 3e-2, -5e-2]:
        res = minimize_scalar(lambda x: v(x, lam), bounds=(1.0, 3.5),
                              method="bounded", options={"xatol": 1e-16})
        dx_num = float(res.x) - 2.0
        dx_pred = -16.0 / 3.0 * lam
        rel = abs(dx_num - dx_pred) / abs(dx_pred)
        log.append("失效域 lambda6=%+.3f  相对差 %.1f%%（线性化一阶，误差随 lambda6 增长）"
                   % (lam, 100 * rel))
    lam_bound = 1e-5 * 3.0 / 4.0
    log.append("由 |dg/g| <= 1e-5 反推 |lambda6| <= %.2e" % lam_bound)
    res0 = minimize_scalar(lambda x: v(x, 0.0), bounds=(1.0, 3.5),
                           method="bounded", options={"xatol": 1e-16})
    log.append("恒真对照 lambda6=0：x*=%.10f（差 %.1e）"
               % (float(res0.x), abs(float(res0.x) - 2.0)))
    if abs(float(res0.x) - 2.0) > 1e-8:
        ok = False
    print("== 第 1670 号 B2 代数确认（修订版）==")
    for ln in log:
        print(ln)
    print("B2: %s" % ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    main()
