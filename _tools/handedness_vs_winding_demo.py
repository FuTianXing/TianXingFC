# -*- coding: utf-8 -*-
"""示范图 v2：拧的方向（绕数 w，反号=反物质）与弹簧绕向（手性 ε，反号=镜像）的区别。

每个粒子两个正交视图：侧视螺纹（斜线方向 = ε）+ 俯视转向（周向弧箭头 = w）。
全部 2D，绕向与转向都可直读。解释性图示：脚本 _tools/，图 images/。
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

C_L = '#e8890c'   # 左旋螺纹 ε=+1
C_R = '#0e9aa7'   # 右旋螺纹 ε=-1
C_P = '#d62728'   # 正转 w=+1
C_N = '#1f77b4'   # 反转 w=-1

fig = plt.figure(figsize=(11.5, 12.0))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.72], hspace=0.34, wspace=0.18)

def side_view(ax, x0, y0, w, h, handed, color):
    """圆柱侧视 + 螺纹斜线：右旋斜线朝右上，左旋朝左上。"""
    rise = 0.9
    n = 5
    step = (h - rise) / n
    for k in range(n + 1):
        y = y0 + k * step
        if handed == 'right':
            ax.plot([x0, x0 + w], [y, y + rise], color=color, lw=2.6,
                    solid_capstyle='round')
        else:
            ax.plot([x0, x0 + w], [y + rise, y], color=color, lw=2.6,
                    solid_capstyle='round')
    ax.plot([x0, x0], [y0 + 0.35, y0 + h - 0.35], color='#aaaaaa', lw=1.4)
    ax.plot([x0 + w, x0 + w], [y0 + 0.35, y0 + h - 0.35], color='#aaaaaa', lw=1.4)
    ax.text(x0 + w / 2, y0 + h + 0.55,
            '侧视：' + ('右旋 ε=-1' if handed == 'right' else '左旋 ε=+1'),
            ha='center', fontsize=10.5, color=color)

def top_view(ax, cx, cy, r, ccw, color):
    """俯视圆 + 周向弧箭头（带三角箭头头）：逆时针 = w=+1，顺时针 = w=-1。"""
    sgn = 1.0 if ccw else -1.0
    ax.add_patch(Circle((cx, cy), r, fill=False, color='#cccccc', lw=1.2))
    a0 = np.pi / 2
    a1 = a0 + sgn * 1.92 * np.pi
    th = np.linspace(a0, a1, 140)
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=color, lw=3.4,
            solid_capstyle='round')
    te = a1
    tx, ty = -np.sin(te) * sgn, np.cos(te) * sgn
    nx, ny = np.cos(te), np.sin(te)
    tip = np.array([cx + (r + 0.30) * np.cos(te) + 0.13 * tx,
                    cy + (r + 0.30) * np.sin(te) + 0.13 * ty])
    b1 = np.array([cx + (r - 0.05) * np.cos(te) + 0.40 * nx,
                   cy + (r - 0.05) * np.sin(te) + 0.40 * ny])
    b2 = np.array([cx + (r - 0.05) * np.cos(te) - 0.40 * nx,
                   cy + (r - 0.05) * np.sin(te) - 0.40 * ny])
    ax.add_patch(plt.Polygon([tip, b1, b2], color=color, closed=True))
    ax.text(cx, cy - r - 0.75, '俯视：' + ('正转 w=+1' if ccw else '反转 w=-1'),
            ha='center', fontsize=10.5, color=color)

def panel(ax, handed, ccw, title):
    ec = C_L if handed == 'left' else C_R
    wc = C_P if ccw else C_N
    side_view(ax, 0.7, 1.4, 2.9, 5.2, handed, ec)
    top_view(ax, 7.4, 4.0, 2.35, ccw, wc)
    ax.set_title(title, fontsize=11.5, pad=6)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 9)
    ax.set_aspect('equal')
    ax.set_axis_off()

panel(fig.add_subplot(gs[0, 0]), 'left', True,
      '粒子 A：左旋 + 正转\n（普通粒子，作参照）')
panel(fig.add_subplot(gs[0, 1]), 'left', False,
      '粒子 B：左旋 + 反转\n= A 的反物质（转向反了，螺纹没变）')
panel(fig.add_subplot(gs[1, 0]), 'right', True,
      '粒子 C：右旋 + 正转\n= A 的镜像（螺纹反了，转向没变）')
panel(fig.add_subplot(gs[1, 1]), 'right', False,
      '粒子 D：右旋 + 反转\n（B 的镜像 = C 的反物质）')

# ---- 第三行：两对「反向」的不同命运 ----
ax5 = fig.add_subplot(gs[2, :])
ax5.set_xlim(0, 2)
ax5.set_ylim(0, 1)
ax5.set_aspect('equal')
ax5.set_axis_off()

def particle2d(ax, x, y, ec, rot_color, ccw, tag):
    ax.add_patch(Circle((x, y), 0.075, fc='white', ec=ec, lw=2.8))
    rad = 1.15 if ccw else -1.15
    ax.annotate('', xy=(x + 0.060, y + 0.008), xytext=(x - 0.060, y + 0.008),
                arrowprops=dict(arrowstyle='-|>', color=rot_color, lw=2.6,
                                connectionstyle='arc3,rad=%s' % rad))
    ax.text(x, y - 0.145, tag, ha='center', va='top', fontsize=9, color=ec)

ax5.text(0.42, 0.90, 'A + B（转向反了：绕数反号）', ha='center',
         fontsize=11, fontweight='bold')
particle2d(ax5, 0.19, 0.52, C_L, C_P, True, 'A')
particle2d(ax5, 0.65, 0.52, C_L, C_N, False, 'B')
for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
    x0 = 0.42 + 0.045 * np.cos(ang)
    y0 = 0.52 + 0.045 * np.sin(ang)
    x1 = 0.42 + 0.100 * np.cos(ang)
    y1 = 0.52 + 0.100 * np.sin(ang)
    ax5.plot([x0, x1], [y0, y1], color='gray', lw=1.3, alpha=0.75)
ax5.text(0.42, 0.10, '转向对消 → 可湮灭\n（位错对通道，判据第 1014 号）',
         ha='center', va='top', fontsize=10, color='#333333')

ax5.text(1.58, 0.90, 'A + C（螺纹反了：手性反号）', ha='center',
         fontsize=11, fontweight='bold')
particle2d(ax5, 1.36, 0.52, C_R, C_P, True, 'A')
particle2d(ax5, 1.80, 0.52, C_R, C_P, True, 'C')
ax5.plot([1.19, 1.315], [0.82, 0.645], color='#888888', lw=1.4)
ax5.plot([1.97, 1.845], [0.82, 0.645], color='#888888', lw=1.4)
ax5.plot([1.325, 1.26, 1.19], [0.44, 0.32, 0.21], color='#888888', lw=1.4)
ax5.plot([1.835, 1.90, 1.97], [0.44, 0.32, 0.21], color='#888888', lw=1.4)
ax5.text(1.58, 0.10, '动力学全同 → 普通散射\n（手性不入哈密顿，判据第 1297 号）',
         ha='center', va='top', fontsize=10, color='#333333')

ax5.set_title('两对「反向」的不同命运', fontsize=12.5, pad=10)

# ---- 图例与总标题 ----
handles = [
    Line2D([0], [0], color=C_L, lw=2.8, label='左旋螺纹 ε=+1（侧视斜线朝左上）'),
    Line2D([0], [0], color=C_R, lw=2.8, label='右旋螺纹 ε=-1（侧视斜线朝右上）'),
    Line2D([0], [0], color=C_P, lw=2.8, label='正转 w=+1（俯视逆时针）'),
    Line2D([0], [0], color=C_N, lw=2.8, label='反转 w=-1（俯视顺时针）'),
]
fig.legend(handles=handles, loc='upper center', ncol=2, fontsize=10,
           frameon=False, bbox_to_anchor=(0.5, 0.988))
fig.suptitle('两个独立的「方向」：转向（绕数 w）与螺纹绕向（手性 ε）', y=0.999, fontsize=14)
fig.text(0.5, 0.006,
         '反物质由转向定义（绕数反号＝电荷反号，可湮灭）；螺纹绕向（ε）是 C 偶——镜像不是反物质',
         ha='center', fontsize=11, color='dimgray')

os.makedirs('images', exist_ok=True)
out = 'images/handedness_vs_winding.png'
fig.savefig(out, dpi=150, bbox_inches='tight')
print('saved:', out)
