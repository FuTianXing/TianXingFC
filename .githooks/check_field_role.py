#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E8 场角色分工核查（机械检索型）：把曲率或扭转的载体写成实轴方向场的禁用写法检查。

依据：AGENTS.md 场角色分工节、[[内部草稿/提案-E1至E8体系专属附加检查的落盘定义
（已审定采纳，2026-11-11）]] E8 条目（2026-11-11 审定采纳，本脚本即「可挂检查链
自动执行」的落地）。

禁用写法（AGENTS.md 范例形态）：把联络/电磁场的曲率或扭转归属到实轴方向场，如
「电磁场 = 实轴方向场曲率」；正确写法：「联络的曲率」「基准方向场的空间扭转」。

判定规则（从库内实际形态归纳，2026-11-11 全库实测定）：
  1. 正向窄窗模式：『实轴方向场』与其后 ≤4 个字符内的『曲率』或『扭转』共现
     （覆盖「实轴方向场曲率」「实轴方向场的曲率」「实轴方向场的空间扭转」）。
  2. 引号豁免：命中片段任一部分处于「」『』“”引号对内即豁免——2026-11-11 全库
     实测：所有现存形态均为引号内的规则引用、禁用说明或更正记录，引号内形态合法。
  3. 反向模式（曲率/扭转在前）不查：库内反向共现全部为「不归实轴方向场」类合法
     否定归属，查了全是误报。
  4. 扫描范围排除：. 开头目录、归档/、images/、tools/、_tools/、外部理论参考/
     （与 check_md_control 同口径，另排除 _tools 下 agent 临时物）。

模式：
  （无参数）  pre-commit：查暂存区改动的新增行，untracked 已暂存文件整份查
  --files F1 F2 ...   safe_commit 调用：对指定文件查相对 HEAD 的新增行，untracked 整份查
  --all      全库 tracked .md 巡检（人工用）
  --selftest 自测：临时目录构造裸禁用（须 FAIL）与引号豁免（须 PASS）样本，四断言

退出码：0 通过；1 命中禁用写法或自测失败。
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

EXCLUDED_PARTS = {'归档', 'images', 'tools', '_tools', '外部理论参考'}
KEY = '实轴方向场'
TARGETS = ('曲率', '扭转')
WINDOW = 4
QUOTE_PAIRS = [('「', '」'), ('『', '』'), ('“', '”'), ('"', '"')]
SEPARATORS = '；、，;,'


def in_quote_map(line):
    """返回行内每个字符位置是否处于任一对引号内的布尔列表。"""
    flags = [False] * len(line)
    for op, cl in QUOTE_PAIRS:
        depth = 0
        for i, ch in enumerate(line):
            if ch == op:
                depth += 1
            elif ch == cl:
                depth = max(0, depth - 1)
            flags[i] = flags[i] or depth > 0
    return flags


def find_hits(line):
    """单行内找裸禁用写法，返回 [(col_start, col_end, 片段)]。"""
    hits = []
    for m in re.finditer(re.escape(KEY), line):
        window = line[m.end():m.end() + WINDOW + 1]
        seg_end = None
        for t in TARGETS:
            pos = window.find(t)
            if pos >= 0 and pos <= WINDOW:
                if any(c in SEPARATORS for c in window[:pos]):
                    break  # 分隔符断窗：关键词列表等非归属短语（如「实轴方向场；曲率」）
                seg_end = m.end() + pos + len(t)
                break
        if seg_end is None:
            continue
        flags = in_quote_map(line)
        span = flags[m.start():seg_end]
        if any(span):
            continue  # 引号豁免：规则引用、禁用说明或更正记录
        hits.append((m.start(), seg_end, line[m.start():seg_end]))
    return hits


def scan_text(text, label, out):
    n = 0
    for i, line in enumerate(text.splitlines(), 1):
        for cs, ce, frag in find_hits(line):
            n += 1
            out.append('[E8] %s 第 %d 行禁用写法（片段 %d-%d）：%s'
                       % (label, i, cs + 1, ce, frag))
    return n


def excluded(path):
    parts = path.replace('\\', '/').split('/')
    return any(p in EXCLUDED_PARTS for p in parts[:-1])


def tracked_files():
    r = subprocess.run(['git', '-c', 'core.quotepath=false', 'ls-files', '-z', '*.md'],
                       capture_output=True)
    return [f.decode('utf-8') for f in r.stdout.split(b'\0') if f]


def head_has(path):
    return subprocess.run(['git', 'ls-files', '--error-unmatch', '--', path],
                          capture_output=True).returncode == 0


def changed_lines_vs_head(path):
    r = subprocess.run(['git', '-c', 'core.quotepath=false', 'diff', '--ignore-cr-at-eol',
                        '-U0', '--', path], capture_output=True)
    out = r.stdout.decode('utf-8', 'replace')
    lines = set()
    for m in re.finditer(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', out, re.M):
        start = int(m.group(1))
        n = int(m.group(2) or 1)
        lines.update(range(start, start + max(n, 1)))
    return lines


def staged_lines(path):
    r = subprocess.run(['git', '-c', 'core.quotepath=false', 'diff', '--cached',
                        '--ignore-cr-at-eol', '-U0', '--', path], capture_output=True)
    out = r.stdout.decode('utf-8', 'replace')
    lines = set()
    for m in re.finditer(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', out, re.M):
        start = int(m.group(1))
        n = int(m.group(2) or 1)
        lines.update(range(start, start + max(n, 1)))
    return lines


def scan_file(path, mode, out):
    """mode: 'new'（新增行）或 'whole'（整份）。返回命中数。"""
    if excluded(path):
        return 0
    try:
        with open(path, encoding='utf-8') as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError):
        return 0
    all_lines = text.splitlines()
    n = 0
    if mode == 'whole':
        n = scan_text(text, path, out)
    else:
        lines = staged_lines(path) if mode == 'staged' else changed_lines_vs_head(path)
        if not lines and not head_has(path):
            n = scan_text(text, path, out)  # untracked 整份查
        else:
            buf = []
            for ln in sorted(lines):
                if 1 <= ln <= len(all_lines):
                    n += scan_text(all_lines[ln - 1], '%s 第 %d 行' % (path, ln), buf)
            out.extend(buf)
    return n


def run_default(out):
    """pre-commit：暂存区改动的 .md（新增行）；已暂存的 untracked 整份查。"""
    n = 0
    r = subprocess.run(['git', '-c', 'core.quotepath=false', 'diff', '--cached',
                        '--name-only', '-z'], capture_output=True)
    files = [f.decode('utf-8') for f in r.stdout.split(b'\0') if f.endswith(b'.md')]
    for f in files:
        n += scan_file(f, 'whole' if not head_has(f) else 'staged', out)
    return n


def run_all(out):
    n = 0
    for f in tracked_files():
        n += scan_file(f, 'whole', out)
    return n


def run_files(files, out):
    n = 0
    for f in files:
        n += scan_file(f, 'new', out)
    return n


def selftest():
    """四断言：裸禁用 FAIL、引号豁免 PASS、正向窄窗外 PASS、合法分工句 PASS。"""
    cases = [
        ('电磁场 = 实轴方向场曲率，由展开给出。', True, '裸禁用（AGENTS.md 范例形态）'),
        ('此处曲率即实轴方向场的空间扭转。', True, '裸禁用带「的」'),
        ('禁用「电磁场 = 实轴方向场曲率」一类写法。', False, '引号内规则引用（豁免）'),
        ('光的传播由实轴方向场的波动模式承载，联络与曲率由基准方向场承载。', False,
         '窄窗外合法分工句'),
        ('联络的曲率归基准方向场，实轴方向场承载波矢、光与静电。', False, '合法分工句'),
        ('**关键词**：麦克斯韦方程组；实轴方向场；曲率；元相子', False, '关键词分隔符断窗'),
        ('旧稿的"实轴方向场（的）曲率"族统一为"联络的曲率"（修订记录形态）。', False,
         '半角引号引用（豁免）'),
    ]
    ok = True
    for text, expect_hit, note in cases:
        buf = []
        got = scan_text(text, 'selftest', buf) > 0
        mark = 'PASS' if got == expect_hit else 'FAIL'
        if got != expect_hit:
            ok = False
        print('[%s] %s：%s' % (mark, note, text[:30]))
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, 'sample.md')
        with open(p, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('试探：电磁场是实轴方向场的曲率。\n')
        buf = []
        n = scan_file.__wrapped__ if False else None
        # 直接走 scan_file 的 whole 路径（排除规则不拦临时目录）
        n = scan_text(open(p, encoding='utf-8').read(), p, buf)
        if n != 1:
            ok = False
            print('[FAIL] 临时文件整份扫描应命中 1 处，实得 %d' % n)
        else:
            print('[PASS] 临时文件整份扫描命中禁用写法')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('==== 自测：%s ====' % ('全部通过' if ok else '存在失败'))
    return 0 if ok else 1


def main():
    out = []
    args = sys.argv[1:]
    if '--selftest' in args:
        sys.exit(selftest())
    if '--all' in args:
        n = run_all(out)
    elif '--files' in args:
        idx = args.index('--files')
        n = run_files(args[idx + 1:], out)
    else:
        n = run_default(out)
    for line in out:
        print(line)
    if n:
        print('[E8] 命中禁用写法 %d 处：把曲率/扭转的载体写成实轴方向场（引号外裸形态）。'
              '正确写法「联络的曲率」「基准方向场的空间扭转」；引号内的规则引用已豁免，'
              '若本处属合法语境请改写句式（如加引号或改为否定归属）后再提交。' % n)
        sys.exit(1)
    sys.exit(0)


if __name__ == '__main__':
    main()
