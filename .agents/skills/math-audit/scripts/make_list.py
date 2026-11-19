# -*- coding: utf-8 -*-
"""生成数学审查清单：编号\t字数\t文件名。

用法：
  python make_list.py --all                          # 全库 论文初稿/*.md
  python make_list.py --all --dir wiki --out <清单>   # wiki 词条（自动跳过 README.md 索引）
  python make_list.py --all --dir wiki --skip README.md 另索引.md  # 自定义跳过
  python make_list.py --files "论文初稿/A.md" "B.md" # 指定多篇/单篇（路径或文件名）

索引文件 README.md 默认跳过（wiki/README.md 是 5 万字词条索引，不是可审词条）；
用 --no-skip-readme 可强制纳入。
"""
import os, sys, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def collect(args):
    skip = set(args.skip or [])
    if not args.no_skip_readme:
        skip.add('README.md')
    if args.files:
        paths = []
        for f in args.files:
            p = f if os.path.isabs(f) else os.path.join(ROOT, f)
            if not os.path.exists(p):
                # 允许只给文件名，在论文目录下找
                p2 = os.path.join(ROOT, args.dir, f)
                if os.path.exists(p2):
                    p = p2
                else:
                    print('WARN 找不到', f, file=sys.stderr); continue
            if os.path.isdir(p):
                paths += [os.path.join(p, x) for x in os.listdir(p)
                          if x.endswith('.md') and x not in skip]
            else:
                paths.append(p)
        # 去重并按 (文件名, 全路径) 排序：同名时全路径兜底，避免 set 迭代序导致编号漂移
        paths = sorted(set(os.path.abspath(p) for p in paths),
                       key=lambda x: (os.path.basename(x), x))
    else:
        d = os.path.join(ROOT, args.dir)
        paths = sorted(os.path.join(d, x) for x in os.listdir(d)
                       if x.endswith('.md') and x not in skip)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true', help='扫描论文目录全部 .md')
    ap.add_argument('--files', nargs='+', help='指定文件（路径或文件名）')
    ap.add_argument('--dir', default='论文初稿', help='论文目录（相对工作区根）；审 wiki 传 wiki')
    ap.add_argument('--out', default=None, help='输出清单路径（相对工作区根）')
    ap.add_argument('--skip', nargs='*', default=[], help='额外跳过的文件名（索引类等）')
    ap.add_argument('--no-skip-readme', action='store_true', help='强制纳入 README.md')
    args = ap.parse_args()
    if not args.all and not args.files:
        ap.error('须给 --all 或 --files')

    paths = collect(args)
    out = args.out or os.path.join('_tools', '_math_audit_papers.txt' if args.all else '_math_audit_selected.txt')
    outp = out if os.path.isabs(out) else os.path.join(ROOT, out)
    os.makedirs(os.path.dirname(outp), exist_ok=True)

    rows = []
    for i, p in enumerate(paths, 1):
        name = os.path.basename(p)
        try:
            # 默认 newline 转换 CRLF->LF，字数不含 \r；newline='' 会让每行多算 1 字符
            n = len(open(p, encoding='utf-8').read())
        except Exception as e:
            n = 0
            print('WARN 读取失败', p, repr(e), file=sys.stderr)
        rows.append('%03d\t%d\t%s' % (i, n, name))
    open(outp, 'w', encoding='utf-8', newline='').write(chr(10).join(rows) + chr(10))
    print('写入 %d 篇 -> %s' % (len(rows), out))


if __name__ == '__main__':
    main()
