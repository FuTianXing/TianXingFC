#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""术语表纪律守卫：防「裁决日志累加器」复发（第九道，2026-12-30 立）。

规范依据：AGENTS.md「改判处置分层」与 [[术语表]] 头部纪律句——
基准文档只陈述现行口径，裁决日期、判据读数、旧读沿革入 [[术语表-修订记录]]
与对应注记，不在表内累加历史。2026-12-30 瘦身前的实测病灶：
549 行 / 236 KB、头部 75 条更新流水、9 条表格行超 1000 字符（最长 3427）。

三道检查（只查改动新增行，存量不追溯；--all 可全文巡检）：
  一、单条目行 ≤500 字符：超限者外置为专题辨析档，正文留现行口径摘要 + 指针；
  二、表格行不得出现历史沿革标记（旧读、已作废、已被…取代、历史条目、更新（N）、
      二更、三更、口径更正、口径改判）：沿革入修订记录；
  三、头部（首个 ## 之前）不得新增日期更新流水（^> 20dd-dd-dd 形态）。

用法：
  python .githooks/check_glossary_discipline.py                 查暂存新增行（pre-commit）
  python .githooks/check_glossary_discipline.py --files F...    查指定文件全文
  python .githooks/check_glossary_discipline.py --all           全库术语表巡检
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOSSARY = '理论总纲/术语表.md'
MAX_ROW = 500
HUNK_RE = re.compile(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@')

# 历史沿革标记：只拦「整段沿革/日志」回流，不拦现行口径里的一句依据或订正说明
HISTORY_RE = re.compile(
    r'更新（(?:[一二三四五六七八九十]+|[0-9]+)）|'
    r'[一二三四五六七八九十]+更：|本段保留作沿革|'
    r'旧读见修订记录|已被.{0,20}取代，原样保留')


def _hunk_lines(diff_text):
    result, cur = {}, None
    for ln in diff_text.split('\n'):
        if ln.startswith('+++ b/'):
            cur = ln[6:].strip()
            if cur.startswith('"') and cur.endswith('"'):
                cur = cur[1:-1]
            continue
        if ln.startswith('+++ ') or ln.startswith('--- '):
            continue
        m = HUNK_RE.match(ln)
        if m and cur and cur.endswith('.md'):
            start, count = int(m.group(1)), int(m.group(2) or 1)
            bucket = result.setdefault(cur, set())
            for k in range(count):
                bucket.add(start + k)
    return result


def staged_lines():
    out = subprocess.run(
        ['git', '-C', ROOT, '-c', 'core.quotepath=false', 'diff', '--cached',
         '--unified=0', '--no-color'],
        capture_output=True,
    ).stdout.decode('utf-8', 'replace')
    return {
        os.path.join(ROOT, rel.replace('/', os.sep)): lines
        for rel, lines in _hunk_lines(out).items()
    }


def changed_lines(path):
    rc = subprocess.run(
        ['git', '-C', ROOT, 'ls-files', '--error-unmatch', '--', path],
        capture_output=True,
    )
    if rc.returncode != 0:
        return None
    out = subprocess.run(
        ['git', '-C', ROOT, '-c', 'core.quotepath=false', 'diff', 'HEAD',
         '--unified=0', '--no-color', '--', path],
        capture_output=True,
    ).stdout.decode('utf-8', 'replace')
    lines = set()
    for bucket in _hunk_lines(out).values():
        lines |= bucket
    return lines


def scan(text):
    """返回 [(行号, 错误说明)]。"""
    hits = []
    lines = text.split('\n')
    first_sec = next((i for i, l in enumerate(lines) if l.startswith('## ')), len(lines))
    in_fence = False
    for no, line in enumerate(lines, 1):
        if line.lstrip().startswith('```'):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if no <= first_sec and re.match(r'^> 20\d\d-\d\d-\d\d', line):
            hits.append((no, '头部新增日期更新流水；沿革入 [[术语表-修订记录]]'))
        if not line.lstrip().startswith('|'):
            continue
        if re.match(r'^\|[\s:\-|]+\|$', line) or line.startswith('| 术语'):
            continue
        if '\t' in line or not line.rstrip().endswith('|'):
            hits.append((no, '表格行含 TAB 或缺尾竖线（行被撕裂），按原文并回并检查 LaTeX 反斜杠'))
            continue
        if len(line) > MAX_ROW:
            hits.append((no, '条目行 %d 字符超 %d：外置专题辨析档，正文留摘要 + 指针'
                         % (len(line), MAX_ROW)))
        m = HISTORY_RE.search(line)
        if m:
            hits.append((no, '条目行含历史沿革标记「%s」：移入 [[术语表-修订记录]]'
                         % m.group(0)))
    return hits


def main(argv):
    path = os.path.join(ROOT, GLOSSARY.replace('/', os.sep))
    if not os.path.exists(path):
        return 0
    if '--all' in argv:
        allowed = None
    elif '--files' in argv:
        idx = argv.index('--files') + 1
        targets = argv[idx:]
        if GLOSSARY not in targets and not any(t.endswith('术语表.md') for t in targets):
            return 0
        allowed = None
    else:
        staged = staged_lines()
        if not any(k.endswith('术语表.md') for k in staged):
            return 0
        allowed = staged.get(path, set())

    text = open(path, encoding='utf-8').read()
    hits = [(no, msg) for no, msg in scan(text)
            if allowed is None or no in allowed]
    if hits:
        print('[glossary] 命中 %d 处（%s）：' % (len(hits), GLOSSARY))
        for no, msg in hits:
            print('  %s:%d  %s' % (GLOSSARY, no, msg))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
