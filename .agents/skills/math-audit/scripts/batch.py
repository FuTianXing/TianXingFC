# -*- coding: utf-8 -*-
"""按字数自动分批，避免审查代理因长文被截断（本工作区实测：单篇超 1.5 万字须一篇一组）。

注：默认 --max-chars 15000 与派单阈值一致（超此值代理易读不完被截断）；
本工作区有 7 篇超 3 万字，均已独占一组。

用法：
  python batch.py --list _tools/_math_audit_papers.txt --max-chars 30000
  python batch.py --list <清单> --per-group 3 --max-chars 30000   # 篇数与字数双限
  python batch.py --list <清单> --max-chars 30000 --out <批次计划.md>

规则：按清单顺序装箱；单篇字数 > --max-chars 则独占一组并在计划里标注警告；
否则按 --per-group 篇数上限分组。输出每组的论文列表，供派单提示词直接填入。
"""
import os, sys, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True, help='清单路径（相对工作区根）')
    ap.add_argument('--max-chars', type=int, default=15000,
                    help='单组字数软上限（默认 15000，与派单阈值一致；超此值拆组，单篇超限则独占并警告）')
    ap.add_argument('--per-group', type=int, default=3, help='单组最多篇数（默认 3）')
    ap.add_argument('--out', default=None, help='输出批次计划路径（相对工作区根）')
    args = ap.parse_args()
    if args.max_chars <= 0:
        ap.error('--max-chars 须为正整数')
    if args.per_group <= 0:
        ap.error('--per-group 须为正整数')

    lp = args.list if os.path.isabs(args.list) else os.path.join(ROOT, args.list)
    rows = []
    for line in open(lp, encoding='utf-8'):
        seg = line.rstrip(chr(10)).split(chr(9))
        if len(seg) >= 3:
            try:
                rows.append((seg[0], int(seg[1]), seg[2]))
            except ValueError:
                pass

    groups, cur, total = [], [], 0
    warnings = []
    for num, n, name in rows:
        if n > args.max_chars:
            if cur:
                groups.append(cur); cur, total = [], 0
            groups.append([(num, n, name)])
            warnings.append('第 %s 篇 %d 字 > 单组上限 %d，独占一组（建议单篇派单）' % (num, n, args.max_chars))
            continue
        if cur and (total + n > args.max_chars or len(cur) >= args.per_group):
            groups.append(cur); cur, total = [], 0
        cur.append((num, n, name)); total += n
    if cur:
        groups.append(cur)

    L = ['# 数学审查分批计划', '']
    L.append('清单：%s ｜ 共 %d 篇 ｜ %d 组 ｜ 单组上限 %d 字 / %d 篇' % (
        args.list, len(rows), len(groups), args.max_chars, args.per_group))
    L.append('')
    if warnings:
        L.append('## 警告')
        L += ['- ' + w for w in warnings]
        L.append('')
    L.append('## 批次')
    L.append('')
    for i, g in enumerate(groups, 1):
        L.append('### 第 %d 组（%d 篇 / %d 字）' % (i, len(g), sum(x[1] for x in g)))
        L.append('')
        for num, n, name in g:
            L.append('- %s（%d 字）%s' % (num, n, name))
        L.append('')
    text = chr(10).join(L)

    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, 'w', encoding='utf-8', newline='').write(text)
        print('写入', args.out)
    else:
        print(text)
    print('共 %d 组' % len(groups))


if __name__ == '__main__':
    main()
