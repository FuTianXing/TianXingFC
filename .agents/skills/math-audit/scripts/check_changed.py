# -*- coding: utf-8 -*-
"""只报本次改动新增行的自查命中，过滤存量问题（工作区纪律：死链/段落只查改动行）。

用法：
  python check_changed.py <文件> [--tool discipline] [--root <工作区根>]
  python check_changed.py --files a.md b.md

原理：取该文件相对 HEAD 的新增行号集合，单独跑检查器（逐文件，归属明确），
只保留命中行号落在新增集合里的条目；全文级命中（如缺必备节）保留。
这样存量超长段、存量 Unicode 符不再干扰判断。
"""
import os, re, sys, argparse, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def changed_lines(rel):
    ab = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
    # 未跟踪文件（新建修订记录档案等）git diff 无输出，须视为全新增，
    # 否则 check_changed 会把新档案的所有行级命中误当存量过滤掉。
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', ab],
                             cwd=ROOT, capture_output=True).returncode == 0
    if not tracked:
        if not os.path.exists(ab):
            return set()
        return set(range(1, len(open(ab, encoding='utf-8', errors='replace').read().splitlines()) + 1))
    out = subprocess.run(['git', 'diff', '--unified=0', 'HEAD', '--', ab],
                         cwd=ROOT, capture_output=True, text=True).stdout
    lines, cur = set(), None
    for line in out.splitlines():
        m = re.match(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@', line)
        if m:
            cur = int(m.group(1)); continue
        if line.startswith('+') and not line.startswith('+++'):
            if cur is not None:
                lines.add(cur); cur += 1
        elif line.startswith('-') and not line.startswith('---'):
            pass
        elif cur is not None and not line.startswith(' '):
            cur = None
    return lines


def tool_cmd(rel, tool, root):
    if tool == 'discipline':
        cmd = ['python', '.agents/skills/paper-review/scripts/check_discipline.py']
        if root:
            cmd += ['--root', root]
    elif tool == 'control':
        # check_md_control 只认 --files/--all/--dirty，位置参数被忽略后会退扫暂存区
        cmd = ['python', '.githooks/check_md_control.py', '--files']
    else:
        sys.exit('未知工具：' + tool)
    return cmd + [rel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*')
    ap.add_argument('--files', nargs='*', dest='files2', default=[])
    ap.add_argument('--tool', default='discipline', choices=['discipline', 'control'])
    ap.add_argument('--root', default=None)
    args = ap.parse_args()
    files = args.files + args.files2
    if not files:
        ap.error('须给至少一个文件')

    total_drop = 0
    for f in files:
        ch = changed_lines(f)
        out = subprocess.run(tool_cmd(f, args.tool, args.root), cwd=ROOT,
                             capture_output=True, text=True).stdout
        kept, drop = [], 0
        for line in out.splitlines():
            m = re.search(r'(?:^|\s)行\s*(\d+)', line)
            if m and int(m.group(1)) not in ch:
                drop += 1
            else:
                kept.append(line)
        total_drop += drop
        print('===== %s（新增行 %d，过滤存量 %d）=====' % (f, len(ch), drop))
        print(chr(10).join(kept))
    print('--- 共过滤存量命中 %d 条 ---' % total_drop)


if __name__ == '__main__':
    main()
