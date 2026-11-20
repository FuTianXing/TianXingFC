# -*- coding: utf-8 -*-
"""verify_zhihu_md.py —— 校验知乎转写结果的完整性。

用法: python verify_zhihu_md.py <article.html> <out.md>

五项检查：公式逐条对齐、$ 配对、格式残留、段落数对照、YAML 头部完整性
（头部字段与 article.html 同目录的 meta.json 交叉核对；meta 不存在时只查缺项）。
退出码 0 表示全部通过，1 表示有未通过项。
"""
import os
import json
import html as htmllib
import re
import sys

from bs4 import BeautifulSoup


def norm(t):
    return re.sub(r'\s+', ' ', htmllib.unescape(t or '')).strip()


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    src, md_path = sys.argv[1], sys.argv[2]

    soup = BeautifulSoup(open(src, encoding='utf-8').read(), 'lxml')
    art = soup.find('article') or soup.body
    body = art.select_one('div.RichText') or art.select_one('span.RichText') or art

    html_tex = [norm(sp.get('data-tex')) for sp in body.select('.ztext-math')]
    html_tex = [t for t in html_tex if t]
    md = open(md_path, encoding='utf-8').read()
    flat = re.sub(r'\s+', ' ', md)

    ok = True

    # 1. 公式逐条对齐
    display_tex = [norm(m.group(1)) for m in re.finditer(r'\$\$(.+?)\$\$', md, re.S)]
    inline_src = re.sub(r'\$\$.+?\$\$', '', md, flags=re.S)
    inline_tex = [norm(m.group(1)) for m in re.finditer(r'\$([^$\n]+?)\$', inline_src)]
    md_tex = display_tex + inline_tex
    missing = [t for t in html_tex if t not in flat]
    print('公式: HTML %d 条 | MD %d 条（独立 %d / 行内 %d）' %
          (len(html_tex), len(md_tex), len(display_tex), len(inline_tex)))
    if missing:
        ok = False
        print('  [FAIL] 缺失 %d 条：' % len(missing))
        for t in missing[:5]:
            print('    ', t[:90])
    if len(html_tex) != len(md_tex):
        ok = False
        print('  [FAIL] 条数不等')

    # 2. $ 配对
    dollars = md.count('$')
    if dollars % 2:
        ok = False
        print('[FAIL] $ 计数为奇：%d' % dollars)
    else:
        print('定界符: $ 共 %d 个，配对正常' % dollars)

    # 3. 残留
    checks = [
        (r'<[a-zA-Z/][^>]*>', 'HTML 标签'),
        (r'&[a-z]+;', 'HTML 实体'),
        (r'[\u200b\u200c\u200d\ufeff]', '零宽字符'),
        (r'\n{3,}', '连续空行'),
        (r'\t', '制表符'),
        (r'zhida\.zhihu\.com', '知乎站内搜索链接'),
    ]
    residue = []
    for pat, label in checks:
        hits = re.findall(pat, md)
        if hits:
            ok = False
            residue.append('%s %d 处' % (label, len(hits)))
    print('残留: ' + ('无' if not residue else '；'.join(residue)))

    # 4. 段落数对照（独立公式块在 HTML 里独占 p，MD 侧计入后再比）
    html_p = len([p for p in body.find_all('p') if p.get_text(strip=True)])
    parts = md.split('\n\n')
    md_display = [p for p in parts if p.strip().startswith('$$')]
    md_paras = [p for p in parts
                if p.strip() and not p.startswith('$$') and not p.startswith('#')
                and not p.startswith('>') and not p.startswith('|')
                and not p.startswith('---') and p.strip() != '---']
    md_total = len(md_paras) + len(md_display)
    print('段落: HTML 非空 p %d | MD %d（文本 %d + 独立公式 %d）' %
          (html_p, md_total, len(md_paras), len(md_display)))
    if html_p and md_total < html_p * 0.9:
        print('  [WARN] MD 段落数明显偏少，逐段核对是否合并或丢失')

    # 5. YAML 头部完整性与 meta.json 交叉核对
    def head_field(name):
        m = re.search(r'^' + re.escape(name) + r': *(.*)$', md, re.M)
        if not m:
            return ''
        v = m.group(1).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in (chr(34), chr(39)):
            v = v[1:-1]
        return v

    # 转换器会清零宽字符、把「发布于…・地点」拆成时间/发布地，比对前先同规则规范化
    def norm_val(v):
        s = str(v or '')
        for ch in (chr(8203), chr(8204), chr(8205), chr(65279)):
            s = s.replace(ch, '')
        return s.strip()

    def norm_time(v):
        return norm_val(v).replace('发布于', '').strip().split('・')[0].strip()

    h_title, h_author = head_field('标题'), head_field('作者')
    h_url, h_source = head_field('原文'), head_field('来源')
    issues = []
    if not h_title or h_title == '未命名':
        issues.append('标题缺失或为未命名')
    if not h_author:
        issues.append('作者为空')
    if not h_url.startswith('http'):
        issues.append('原文链接无效')
    meta_path = os.path.join(os.path.dirname(os.path.abspath(src)), 'meta.json')
    has_meta = os.path.isfile(meta_path)
    if has_meta:
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        want_source = '知乎回答' if meta.get('type') == 'answer' else '知乎专栏'
        if meta.get('title') and norm_val(h_title) != norm_val(meta['title']):
            issues.append('标题与 meta 不一致')
        if meta.get('author') and norm_val(h_author) != norm_val(meta['author']):
            issues.append('作者与 meta 不一致')
        if h_source != want_source:
            issues.append('来源与 meta 类型不一致')
        if meta.get('time') and norm_val(head_field('发布时间')) != norm_time(meta['time']):
            issues.append('发布时间与 meta 不一致')
    if issues:
        ok = False
        print('[FAIL] 元信息: ' + '；'.join(issues))
    else:
        print('元信息: 头部完整' + ('且与 meta 一致' if has_meta else ''))

    print('结论: ' + ('通过' if ok else '未通过'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
