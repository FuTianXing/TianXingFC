# -*- coding: utf-8 -*-
"""zhihu2md.py —— 把抓到的知乎文章 HTML 转成 Markdown，公式还原为 LaTeX。

用法:
    python zhihu2md.py <article.html> <out.md> [--images] [--keep-headings]

--images         下载正文图片到 <out>.assets/，md 用相对路径引用
--keep-headings  保持原文标题层级，不把「一、二、三」章节从 h3 提到 h2

依赖: beautifulsoup4, lxml；--images 用标准库 urllib，不依赖 requests。
"""
import os
import re
import sys
import html as htmllib
import urllib.request

from bs4 import BeautifulSoup, NavigableString, Tag

ZERO = '\u200b\u200c\u200d\ufeff'
CN_NUM = '一二三四五六七八九十'
IMG_SKIP_ALT = {'用户头像', ''}
IMG_SKIP_CLASS = ('Avatar', 'AdvertImg', 'badge')
REFERER = 'https://www.zhihu.com/'


def clean_text(s):
    for ch in ZERO:
        s = s.replace(ch, '')
    return s.replace('\xa0', ' ')


def tex_of(span):
    t = span.get('data-tex')
    if t is None:
        sc = span.find('script')
        t = sc.string if sc and sc.string else ''
    t = htmllib.unescape(t or '')
    return re.sub(r'\s+', ' ', t).strip()


def is_display(span):
    for sc in span.find_all('script'):
        if 'display' in (sc.get('type') or ''):
            return True
    return False


class Converter:
    def __init__(self, promote=True, download_images=False, img_dir=None, md_dir='.'):
        self.promote = promote
        self.download_images = download_images
        self.img_dir = img_dir
        self.md_dir = md_dir
        self.images = []          # [(原始 url, 文件名)]
        self._img_seq = 0

    # ---------- 行内 ----------
    def inline(self, node):
        out = []
        for child in node.children:
            if isinstance(child, NavigableString):
                out.append(clean_text(str(child)))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            cls = child.get('class') or []
            if 'ztext-math' in cls:
                tex = tex_of(child)
                if not tex:
                    continue
                if is_display(child):
                    out.append('\n\n$$\n' + tex + '\n$$\n\n')
                else:
                    out.append('$' + tex + '$')
            elif name == 'script':
                continue
            elif name in ('b', 'strong'):
                out.append('**' + self.inline(child) + '**')
            elif name in ('i', 'em'):
                out.append('*' + self.inline(child) + '*')
            elif name == 'code':
                out.append('`' + child.get_text() + '`')
            elif name == 'a':
                href = (child.get('href') or '').strip()
                txt = self.inline(child).strip()
                if 'zhida.zhihu.com' in href:
                    out.append(txt)          # 知乎站内术语搜索链接，还原为纯文本
                elif href.startswith('http') or href.startswith('/'):
                    out.append('[' + (txt or href) + '](' + href + ')')
                else:
                    out.append(txt)
            elif name == 'img':
                out.append(self.image(child))
            elif name == 'br':
                out.append('  \n')
            else:
                out.append(self.inline(child))
        return ''.join(out)

    # ---------- 图片 ----------
    def image(self, img):
        alt = (img.get('alt') or '').strip()
        src = img.get('data-original') or img.get('data-actualsrc') or img.get('src') or ''
        cls = ' '.join(img.get('class') or [])
        w = img.get('width') or ''
        if not src or alt in IMG_SKIP_ALT or any(k in cls for k in IMG_SKIP_CLASS):
            return ''
        if w.isdigit() and int(w) < 40:
            return ''
        if not self.download_images:
            return '![' + alt + '](' + src + ')'
        if src not in [u for u, _ in self.images]:
            self._img_seq += 1
            ext = os.path.splitext(src.split('?')[0])[1] or '.jpg'
            if ext.lower() not in ('.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg'):
                ext = '.jpg'
            self.images.append((src, 'img-%02d%s' % (self._img_seq, ext)))
        fn = dict(self.images)[src]
        return '![' + alt + '](' + os.path.join(os.path.basename(self.img_dir), fn).replace('\\', '/') + ')'

    def fetch_images(self):
        for url, fn in self.images:
            path = os.path.join(self.img_dir, fn)
            if os.path.exists(path):
                continue
            req = urllib.request.Request(url, headers={'Referer': REFERER, 'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=30) as r, open(path, 'wb') as f:
                f.write(r.read())
            print('  下载', fn)

    # ---------- 块级 ----------
    def heading(self, el):
        lvl = int(el.name[1])
        txt = self.inline(el).strip()
        if not txt:
            return ''
        if self.promote and lvl == 3 and re.match(r'^[%s]+、' % CN_NUM, txt):
            lvl = 2
        return '#' * lvl + ' ' + txt

    def block(self, el):
        name = el.name
        if name in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            return self.heading(el)
        if name == 'p':
            txt = re.sub(r'\n{3,}', '\n\n', self.inline(el)).strip()
            return txt
        if name in ('ul', 'ol'):
            return self.lst(el)
        if name == 'blockquote':
            body = '\n'.join(self.block(c) for c in el.children if isinstance(c, Tag))
            return '\n'.join('> ' + ln if ln.strip() else '>' for ln in body.split('\n'))
        if name == 'pre':
            return '```\n' + el.get_text().rstrip('\n') + '\n```'
        if name == 'table':
            return self.table(el)
        if name == 'figure':
            return self.inline(el).strip()
        if name == 'hr':
            return '---'
        if name in ('div', 'section'):
            return '\n\n'.join(self.block(c) for c in el.children if isinstance(c, Tag))
        return self.inline(el).strip()

    def lst(self, el, depth=0):
        ordered = el.name == 'ol'
        lines = []
        idx = 1
        for li in el.find_all('li', recursive=False):
            subs = li.find_all(['ul', 'ol'], recursive=False)
            inline = self.inline(li).strip()
            for sub in subs:
                inline = inline.replace(self.inline(sub).strip(), '').strip()
            bullet = '%d.' % idx if ordered else '-'
            lines.append('  ' * depth + bullet + ' ' + re.sub(r'\n+', ' ', inline))
            for sub in subs:
                lines.append(self.lst(sub, depth + 1))
            idx += 1
        return '\n'.join(lines)

    def table(self, tbl):
        rows = []
        for tr in tbl.find_all('tr'):
            cells = []
            for c in tr.find_all(['th', 'td']):
                txt = self.inline(c).strip().replace('\n', ' ').replace('|', r'\vert ')
                cells.append(txt)
            if cells:
                rows.append(cells)
        if not rows:
            return ''
        w = max(len(r) for r in rows)
        rows = [r + [''] * (w - len(r)) for r in rows]
        out = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '|'.join([' --- '] * w) + '|']
        for r in rows[1:]:
            out.append('| ' + ' | '.join(r) + ' |')
        return '\n'.join(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = {a for a in sys.argv[1:] if a.startswith('--')}
    if len(args) < 2:
        print(__doc__)
        sys.exit(2)
    src, dst = args[0], args[1]

    soup = BeautifulSoup(open(src, encoding='utf-8').read(), 'lxml')
    art = soup.find('article') or soup.body
    body = art.select_one('div.RichText') or art

    title_el = art.select_one('h1.Post-Title')
    title = clean_text(title_el.get_text(strip=True)) if title_el else '未命名'
    author_el = art.select_one('.AuthorInfo-name')
    author = clean_text(author_el.get_text(strip=True)) if author_el else ''
    time_el = art.select_one('.ContentItem-time')
    pubtime = clean_text(time_el.get_text(strip=True)) if time_el else ''
    pubtime = pubtime.replace('发布于', '').strip()
    pub_place = ''
    if '・' in pubtime:
        pubtime, pub_place = [x.strip() for x in pubtime.split('・', 1)]

    src_url = ''
    meta_el = art.select_one('meta[itemprop=url]')
    if meta_el:
        src_url = meta_el.get('content') or ''

    md_dir = os.path.dirname(os.path.abspath(dst))
    img_dir = os.path.splitext(os.path.abspath(dst))[0] + '.assets'
    dl = '--images' in flags
    if dl:
        os.makedirs(img_dir, exist_ok=True)

    conv = Converter(promote='--keep-headings' not in flags,
                     download_images=dl, img_dir=img_dir, md_dir=md_dir)

    blocks = []
    for el in body.children:
        if isinstance(el, Tag):
            b = conv.block(el)
            if b:
                blocks.append(b)
    md_body = re.sub(r'\n{3,}', '\n\n', '\n\n'.join(blocks)).strip()

    if dl and conv.images:
        conv.fetch_images()

    header = [
        '---',
        '标题: %s' % title,
        '作者: %s' % author,
        '发布时间: %s' % pubtime,
        '发布地: %s' % pub_place,
        '原文: %s' % src_url,
        '来源: 知乎专栏',
        '抓取日期: %s' % __import__('datetime').date.today().isoformat(),
        '---',
        '',
        '# %s' % title,
        '',
        '> 作者：%s　｜　发布时间：%s　｜　[原文链接](%s)' % (author, pubtime, src_url),
        '',
        '',
    ]
    with open(dst, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(header) + md_body + '\n')
    print('已写出:', dst)
    print('正文 %d 字符 | 块 %d | 图片 %d' % (len(md_body), len(blocks), len(conv.images)))


if __name__ == '__main__':
    main()
