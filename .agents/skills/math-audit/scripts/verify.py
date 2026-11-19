# -*- coding: utf-8 -*-
"""独立复算辅助：把草稿式的核对固化成可打印证据的调用。

本脚本是 helper 库，不是自动判错器——代数值须人工填入，输出用于核对与留痕。
用法（在工作区根，非包，直接 sys.path 插入）：
    import sys; sys.path.insert(0, '.agents/skills/math-audit/scripts')
    import verify, math
    verify.close('群速上限', 0.618034, (math.sqrt(5)-1)/2)
    verify.close('核子数量级', 1e51, 6e24/1.67e-27, order=True)  # "约 10^N" 声明
    verify.dims('Gm/hbar 量纲', {'G':'L^3 M^-1 T^-2','m':'M',
                                'hbar':('M L^2 T^-1', -1)})       # hbar 在分母用 -1

复算留痕：每个审查脚本开头调一次 verify.set_log('_tools/_math_audit_verify.md')，
之后所有 close/dims/num 的输出既打印也追加到该文件（首行自动写文件头）。
close 的 order=True 按数量级（floor(log10)）比对，避免 3.6e51 对"10^51"被误判。
"""
import math, os

_LOG = None  # set_log() 后所有核对行同步追加，实现复算留痕

def set_log(path, header=True):
    """开启复算留痕：后续 close/dims/num 的输出同步追加到 path。

    path 相对工作区根解析。用 Write/Edit 落脚本调用本函数，避免命令通道转义。
    例：verify.set_log('_tools/_math_audit_verify.md')
    """
    global _LOG
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    _LOG = path if os.path.isabs(path) else os.path.join(root, path)
    if header and not os.path.exists(_LOG):
        with open(_LOG, 'w', encoding='utf-8') as f:
            f.write('# 数学审查复算记录\n\n日期：2026-11-19\n\n'
                    '格式：篇号｜原文声明｜复算式｜复算值｜吻合/不符\n\n')

def _emit(line):
    print(line)
    if _LOG:
        with open(_LOG, 'a', encoding='utf-8') as f:
            f.write('- ' + line + chr(10))

def num(label, fn):
    """打印一个数值及其表达式，供人工比对原文声明。"""
    try:
        _emit('[%s] %s = %.12g' % (label, getattr(fn, '__doc__', '') or '值', fn()))
    except Exception as e:
        _emit('[%s] 计算失败：%s' % (label, e))

def close(label, reported, recomputed, reltol=1e-3, order=False):
    """比对原文声明值与复算值，打印是否吻合。

    order=False（默认）按相对误差，适用于精确数值声明；
    order=True 按数量级（log10 取整）比对，适用于"约 10^N"式声明——
    否则 3.6e51 对"10^51 量级"会被相对误差误判为不符。
    """
    if order:
        import math as _m
        # 零值 log10 会抛 domain error；零只能按绝对误差比对
        if recomputed == 0 or reported == 0:
            ok = abs(recomputed - reported) < reltol
            detail = '含零值，按绝对误差比对'
        else:
            # 数量级定义 10^N <= x < 10^(N+1)，取 floor 而非 round：
            # 3.6e51 属 10^51 量级（floor=51），round 会错判为 52。
            ok = int(_m.floor(_m.log10(abs(recomputed)))) == int(_m.floor(_m.log10(abs(reported))))
            detail = '数量级 %d vs %d' % (int(_m.floor(_m.log10(abs(recomputed)))),
                                         int(_m.floor(_m.log10(abs(reported)))))
    elif reported == 0:
        ok = abs(recomputed) < reltol
        detail = ''
    else:
        ok = abs(recomputed - reported) / abs(reported) < reltol
        detail = ''
    _emit('[%s] 声明 %.12g ｜ 复算 %.12g ｜ %s%s' % (
        label, reported, recomputed, '吻合' if ok else '不符——须升级核对',
        ('（' + detail + '）') if detail else ''))

def dims(label, factors):
    """打印各因子的量纲与其乘积。

    factors: {名称: 'L^3 M^-1 T^-2'} 或 {名称: ('L^3 M^-1 T^-2', 指数倍率)}；
    分母因子用倍率 -1（如 hbar 在分母写 ('M L^2 T^-1', -1)），避免手写负指数出错。
    仅做指数相加展示，量纲结论须人工核对。
    """
    import re
    L = M = T = 0
    for name, spec in factors.items():
        if isinstance(spec, tuple):
            d, mult = spec
        else:
            d, mult = spec, 1
        for sym, exp in re.findall(r'([LMT])\^?(-?\d*)', d):
            exp = int(exp) if exp not in ('', '-') else (-1 if exp == '-' else 1)
            exp *= mult
            if sym == 'L': L += exp
            elif sym == 'M': M += exp
            else: T += exp
        _emit('  %s: %s (×%d)' % (name, d, mult))
    _emit('[%s] 合成量纲 L^%d M^%d T^%d（人工核对指数）' % (label, L, M, T))
