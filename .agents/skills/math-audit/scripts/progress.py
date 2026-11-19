# -*- coding: utf-8 -*-
"""数学审查进度表：初始化、更新、统计。

用法：
  python progress.py init   --list <清单> [--progress <表路径>]
  python progress.py update --progress <表路径> --num 007 --status 已审-有错-已修正 --finding '2条：系数/量纲'
  python progress.py stat   --progress <表路径>
"""
import os, sys, argparse, re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
DEF_PROG = os.path.join('_tools', '_math_audit_progress.md')
STATUSES = ('待审', '已审-无错', '已审-有错-已修正', '已审-有错-待核')


def abspath(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def read_rows(path):
    lines = open(path, encoding='utf-8', newline='').read().split(chr(10))
    rows, idx = [], {}
    for i, l in enumerate(lines):
        if l.startswith('| '):
            parts = [x.strip() for x in l.split('|')]
            if len(parts) >= 6 and parts[1].isdigit():
                if parts[1] in idx:
                    sys.exit('错误：进度表编号重复 %s（第 %d 行），拒绝继续以免 update 改错篇' % (parts[1], i+1))
                rows.append((i, parts)); idx[parts[1]] = i
    return lines, rows, idx


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_init = sub.add_parser('init')
    p_init.add_argument('--list', required=True)
    p_init.add_argument('--progress', default=DEF_PROG)

    p_up = sub.add_parser('update')
    p_up.add_argument('--progress', default=DEF_PROG)
    p_up.add_argument('--num', required=True)
    p_up.add_argument('--status', required=True, choices=STATUSES)
    p_up.add_argument('--finding', default='')

    p_stat = sub.add_parser('stat')
    p_stat.add_argument('--progress', default=DEF_PROG)

    args = ap.parse_args()
    pp = abspath(args.progress)

    if args.cmd == 'init':
        rows, seen = [], set()
        for line in open(abspath(args.list), encoding='utf-8'):
            seg = line.rstrip(chr(10)).split(chr(9))
            if len(seg) >= 3:
                if seg[0] in seen:
                    sys.exit('错误：清单编号重复 %s（%s），拒绝生成进度表' % (seg[0], seg[2]))
                seen.add(seg[0])
                rows.append('| %s | %s | %s | 待审 |  |' % (seg[0], seg[1], seg[2]))
        head = ['# 数学审查进度表', '', '状态：' + ' / '.join(STATUSES), '',
                '| 编号 | 字数 | 论文 | 状态 | 发现 |', '|---|---|---|---|---|']
        os.makedirs(os.path.dirname(pp), exist_ok=True)
        open(pp, 'w', encoding='utf-8', newline='').write(chr(10).join(head + rows) + chr(10))
        print('初始化 %d 行 -> %s' % (len(rows), args.progress))

    elif args.cmd == 'update':
        lines, _, idx = read_rows(pp)
        if args.num not in idx:
            sys.exit('编号不存在：' + args.num)
        i = idx[args.num]
        parts = [x.strip() for x in lines[i].split('|')]
        # parts = ['', 编号, 字数, 论文, 状态, 发现, '']，只取中间 5 列重建
        # 发现栏含半角 |（范数 ||x||）须转义，否则表格列错位
        finding = args.finding.replace('\\|', '|').replace('|', '\\|')
        fields = [parts[1], parts[2], parts[3], args.status, finding]
        lines[i] = '| ' + ' | '.join(fields) + ' |'
        open(pp, 'w', encoding='utf-8', newline='').write(chr(10).join(lines))
        print('更新', args.num, args.status, args.finding)

    else:  # stat
        _, rows, _ = read_rows(pp)
        cnt, err, doubt = {}, 0, 0
        for _, p in rows:
            cnt[p[4]] = cnt.get(p[4], 0) + 1
            m = re.match(r'(\d+)条', p[5])
            if m: err += int(m.group(1))
            m = re.search(r'(\d+)存疑', p[5])
            if m: doubt += int(m.group(1))
        print('总篇数', len(rows))
        for k in STATUSES:
            if k in cnt: print(' ', k, cnt[k])
        print('修正错误总数', err, '| 存疑登记总数', doubt)


if __name__ == '__main__':
    main()
