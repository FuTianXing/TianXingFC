#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""格点词形核查：住户计数句、地址—事件混用句与体积义误用的机械检查。

依据：[[辨析-晶格、格点、普朗克立方体、元相子与复平面圆心：五个概念的分层与对应
（2026-11-21）]] §十（2026-12-06 作者裁定）：保留「格点」，默认义为「一个普朗克
立方体的场值地址，指向格胞几何中心」；体积义归格胞，事件义归碰撞点。

三类命中：
  1. 住户计数：每个格点住/坐/含有……元相子（应写「每个格胞」）。
  2. 地址—事件混用：格点与碰撞点在同一分句共现（否定句与分工句豁免）。
  3. 体积义：格点体积、格点边长、格点的边长。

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

EXCLUDED_PARTS = {'归档', 'images', 'tools', '_tools', '外部理论参考', '修订记录'}
EXEMPT_WORDS = (
    '应写', '应改', '改法', '错在', '机检', '禁用句式', '旧判', '旧口径',
    '不成立', '作废', '不得', '禁止', '不是格点', '非格点', '区别于', '与格点分',
    '不是碰撞点', '碰撞点独立', '格点／格胞／碰撞点', '格点、格胞、碰撞点',
)
SEPARATORS = '。；;'


def is_excluded(path):
    parts = path.replace('\\', '/').split('/')
    if any(p in EXCLUDED_PARTS for p in parts):
        return True
    return any(p.startswith('.') for p in parts if p)


def find_hits(line):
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
            for rule, frag in find_hits(text):
                bad += 1
                print(f'[格点词形] {path}:{lineno} {rule}：{frag}')
    return bad


def selftest():
    cases = [
        ('每个格点住三个元相子', True),
        ('每个格胞住三个元相子', False),
        ('新格点在碰撞点落位', True),
        ('碰撞点不是格点，格点在格胞中心', False),
    ]
    ok = True
    for text, expect in cases:
        got = bool(find_hits(text))
        mark = 'PASS' if got == expect else 'FAIL'
        if got != expect:
            ok = False
        print(f'  [{mark}] {text}  期望命中={expect} 实际={got}')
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
        print(f'[格点词形] 命中 {bad} 处；改法：住户计数写「格胞」，地址—事件分开写（见辨析 §十）。')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
