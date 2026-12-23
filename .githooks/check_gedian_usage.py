#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""格点词形核查：住户计数句、地址—事件混用句与体积义误用的机械检查。

依据：[[辨析-晶格、格点、普朗克立方体、元相子与复平面圆心：五个概念的分层与对应
（2026-11-21）]] §十（2026-12-06 作者裁定；2026-12-23 格胞统一改称晶胞）：保留「格点」，
默认义为「一个普朗克立方体的场值地址，指向晶胞几何中心」；体积义归晶胞，事件义归碰撞点。

五类命中：
  1. 住户计数：每个格点住/坐/含有……元相子（应写「每个晶胞」）。
  2. 地址—事件混用：格点与碰撞点在同一分句共现（否定句与分工句豁免）。
  3. 体积义：格点体积、格点边长、格点的边长。
  4. 容器义：格点内、格点里、格点中（「格点内差锁定」文件名与「格点中心」坐标义豁免；
     应写「晶胞内」；历史目录内部草稿、验证脚本、冲突诊断等不追溯）。
  5. 晶胞对象化：四个晶胞拼面元、晶胞与旧称格胞是两个对象、晶胞三维对旧称格胞四维、
     晶胞被拉宽、晶胞的表面／墙面（否定邻近 8 字内豁免；2026-12-07 同义裁定）。
  6. 面元几何：面元顶点是格点中心、四个晶胞围成面元、面元是晶胞表面／墙面、
     面元有厚度、面元贴在晶胞上（否定邻近 8 字内豁免；甲案四角即四个格点）。
  7. 站点误指：站点（碰撞处）、格点碰撞处（站点是单类方向链地址，采样在碰撞点进行、
     读数归站点；2026-12-07 口径统一）。

豁免（整行含任一即跳过）：应写、应改、改法、错在、机检、禁用句式、旧判、旧口径、
不成立、作废、不得、禁止、不是格点、非格点、区别于、与格点分。
排除目录：归档、images、tools、_tools、外部理论参考、修订记录、点开头目录。

模式同 check_field_role.py：
  （无参数）  pre-commit：查暂存区改动的新增行，untracked 已暂存文件整份查
  --files F1 F2 ...   safe_commit 调用：对指定文件查相对 HEAD 的新增行
  --all      全库 tracked .md 巡检（人工用）
  --selftest 自测：四个断言

退出码：0 通过；1 命中或自测失败。
"""
import os
import re
import subprocess
import sys
import tempfile

EXCLUDED_PARTS = {'归档', 'images', 'tools', '_tools', '外部理论参考', '修订记录',
                  '评审报告', '科普润色报告'}
HISTORICAL_PARTS = {'内部草稿', '验证脚本', '冲突诊断', '理论攻坚', '理论辩论', '评审报告',
                    '会话交接'}
EXEMPT_WORDS = (
    '应写', '应改', '改法', '错在', '机检', '禁用句式', '旧判', '旧口径',
    '不成立', '作废', '不得', '禁止', '不是格点', '非格点', '区别于', '与格点分',
    '不是碰撞点', '碰撞点独立', '格点／格胞／碰撞点', '格点、格胞、碰撞点',
    '格点／晶胞／碰撞点', '格点、晶胞、碰撞点',
    '正确的计数句', '残留形态', '硬伤清理',
)
SEPARATORS = '。；;'


def is_excluded(path):
    parts = path.replace('\\', '/').split('/')
    if any(p in EXCLUDED_PARTS for p in parts):
        return True
    return any(p.startswith('.') for p in parts if p)


def is_historical(path):
    parts = path.replace('\\', '/').split('/')
    return any(p in HISTORICAL_PARTS for p in parts)


def find_hits(line, current=True):
    """返回 [(规则名, 片段)]。"""
    if any(w in line for w in EXEMPT_WORDS):
        return []
    hits = []

    m = re.search(r'每个?格点(住|坐|含有|装着|里住)[^。；;]{0,16}(元相子|三元组)', line)
    if m:
        hits.append(('住户计数', m.group(0)))

    m = re.search(r'格点体积|格点边长|格点的边长|格点有体积', line)
    if m:
        hits.append(('体积义', m.group(0)))

    m = re.search(r'格点[^。；;]{0,6}碰撞点|碰撞点[^。；;]{0,6}格点', line)
    if m:
        hits.append(('地址事件混用', m.group(0)))

    if current:
        stripped = re.sub(r'\[\[[^\]\n]*\]\]', '', line)
        m = re.search(r'格点内(?!差锁定)|格点里|格点中(?!心)', stripped)
        if m:
            hits.append(('容器义', m.group(0)))

        neg = ('不是', '并非', '不得', '不成立', '误读', '旧读')
        for pat in (
            r'四个晶胞[^。；;]{0,8}(?:拼|组成|构成|合成|围成)[^。；;]{0,4}面',
            r'晶胞(?:与|和)(?:旧称)?格胞[^。；;]{0,12}(?:两个|两层|不同对象)',
            r'晶胞(?:是|为)三维[^。；;]{0,14}(?:旧称)?格胞(?:是|为)四维',
            r'晶胞[^。；;]{0,6}(?:被)?拉(?:宽|长|扁)',
            r'晶胞的(?:表面|墙面)',
        ):
            m = re.search(pat, line)
            if m and not any(w in line[max(0, m.start() - 8):m.end() + 8] for w in neg):
                hits.append(('晶胞对象化', m.group(0)))

        for pat in (
            r'面元(?:的)?(?:四角|顶点)(?:是|为|即)[^。；;]{0,10}(?:格点)?中心',
            r'四个晶胞[^。；;]{0,8}(?:围成|拼成|组成|构成)[^。；;]{0,4}面元',
            r'面元[^。；;]{0,10}晶胞的(?:表面|墙面)',
            r'面元[^。；;]{0,6}(?:有|带)(?:厚度|薄片|厚)',
            r'面元[^。；;]{0,6}(?:贴在|铺在|盖在)[^。；;]{0,10}晶胞',
            r'面元中心(?:是|为|即)[^。；;]{0,10}格点',
        ):
            m = re.search(pat, line)
            if m and not any(w in line[max(0, m.start() - 8):m.end() + 8] for w in neg):
                hits.append(('面元几何', m.group(0)))

        m = re.search(r'站点[（(]碰撞|格点碰撞处', line)
        if m:
            hits.append(('站点误指', m.group(0)))

    return hits


def new_lines_vs_head(path):
    """返回该文件相对 HEAD 的新增行 [(行号, 文本)]；untracked 返回整份。"""
    r = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        try:
            with open(path, encoding='utf-8', errors='ignore') as f:
                return [(i, l.rstrip('\n')) for i, l in enumerate(f, 1)]
        except OSError:
            return []
    diff = subprocess.run(
        ['git', '-c', 'core.quotepath=false', 'diff', '--unified=0', 'HEAD', '--', path],
        capture_output=True, text=True)
    out = []
    cur = 0
    for l in diff.stdout.splitlines():
        m = re.match(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@', l)
        if m:
            cur = int(m.group(1))
            continue
        if l.startswith('+') and not l.startswith('+++'):
            out.append((cur, l[1:]))
            cur += 1
        elif l.startswith(' '):
            cur += 1
    return out


def staged_files():
    r = subprocess.run(['git', '-c', 'core.quotepath=false', 'diff', '--cached',
                        '--name-only', '--diff-filter=ACM'], capture_output=True, text=True)
    return [p for p in r.stdout.splitlines() if p.endswith('.md')]


def all_tracked():
    r = subprocess.run(['git', '-c', 'core.quotepath=false', 'ls-files', '*.md'],
                       capture_output=True, text=True)
    return [p for p in r.stdout.splitlines() if p.endswith('.md')]


def scan(paths, whole=False):
    bad = 0
    for path in paths:
        if is_excluded(path):
            continue
        if whole:
            try:
                with open(path, encoding='utf-8', errors='ignore') as f:
                    rows = [(i, l.rstrip('\n')) for i, l in enumerate(f, 1)]
            except OSError:
                continue
        else:
            rows = new_lines_vs_head(path)
        for lineno, text in rows:
            if not whole and text.startswith('+'):
                text = text[1:]
            for rule, frag in find_hits(text, current=not is_historical(path)):
                bad += 1
                print(f'[格点词形] {path}:{lineno} {rule}：{frag}')
    return bad


def selftest():
    cases = [
        ('每个格点住三个元相子', True),
        ('每个晶胞住三个元相子', False),
        ('每个格胞住三个元相子', False),
        ('新格点在碰撞点落位', True),
        ('碰撞点不是格点，格点在晶胞中心', False),
        ('锚核锁格点内三摆的差', True),
        ('锚核锁晶胞内三摆的差', False),
        ('详见 [[注记-某篇：格点内差锁定与梯度]]', False),
        ('判据读格点中心值', False),
        ('格点里住了三个元相子', True),
        ('四个晶胞拼成一个面元', True),
        ('四个晶胞的体积拼成一个面元，不成立', False),
        ('晶胞与旧称格胞是两个对象', True),
        ('晶胞与旧称格胞同义，不是两层对象', False),
        ('位错不是晶胞被拉宽', False),
        ('面元是晶胞的表面', True),
        ('面元顶点是格点中心', True),
        ('面元四角是四个格点', False),
        ('面元不是晶胞的墙面', False),
        ('四个晶胞围成一个面元', True),
        ('采样在站点（碰撞处）进行', True),
        ('采样在碰撞点进行、读数归站点', False),
    ]
    ok = True
    for text, expect in cases:
        got = bool(find_hits(text))
        mark = 'PASS' if got == expect else 'FAIL'
        if got != expect:
            ok = False
        print(f'  [{mark}] {text}  期望命中={expect} 实际={got}')
    if not is_historical('验证脚本/注记/x.md'):
        ok = False
        print('  [FAIL] 历史目录判定')
    if is_historical('wiki/质量.md'):
        ok = False
        print('  [FAIL] 现行目录误判为历史')
    return 0 if ok else 1


def main():
    args = sys.argv[1:]
    if '--selftest' in args:
        return selftest()
    if '--all' in args:
        bad = scan(all_tracked(), whole=True)
    elif '--files' in args:
        i = args.index('--files')
        bad = scan(args[i + 1:])
    else:
        bad = scan(staged_files())
    if bad:
        print(f'[格点词形] 命中 {bad} 处；改法：住户计数写「晶胞」，地址—事件分开写（见辨析 §十）。')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
