"""ノードと矢印の図を描く関数と，それらの図に共通の定数．"""

import matplotlib.pyplot as plt

# 入力とノードの円の半径
INPUT_RADIUS = 0.3
NODE_RADIUS = 0.45

# 縦に並べる3つの円の高さと，省略を表す点の高さ
HEIGHTS = (2.4, 1.2, -0.9)
DOTS_HEIGHT = 0.15


def create_axes(size, x_limits, y_limits):
    """軸を表示しない，縦横の縮尺が同じ図を作る．"""
    figure, axes = plt.subplots(figsize=size)
    axes.set_aspect("equal")
    axes.set_xlim(*x_limits)
    axes.set_ylim(*y_limits)
    axes.axis("off")
    return figure, axes


def draw_circle(axes, center, radius, label, color):
    """中にラベルを書いた円を描く．"""
    axes.add_patch(plt.Circle(center, radius, facecolor="white", edgecolor=color, linewidth=1.5, zorder=3))
    axes.text(*center, label, ha="center", va="center", fontsize=12, zorder=4)


def draw_arrow(axes, start, end, *, color="gray", linewidth=1.0, zorder=3):
    """始点から終点への矢印を描く．"""
    style = {"arrowstyle": "-|>", "color": color, "linewidth": linewidth, "shrinkA": 0, "shrinkB": 0}
    axes.annotate("", xy=end, xytext=start, arrowprops=style, zorder=zorder)


def draw_connection(axes, start, start_radius, end, end_radius, *, color="gray", linewidth=1.0, zorder=3):
    """2つの円の中心を結ぶ直線のうち，円の外側の部分を矢印で描く．"""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = (dx**2 + dy**2) ** 0.5
    ux, uy = dx / length, dy / length
    draw_arrow(
        axes,
        (start[0] + ux * start_radius, start[1] + uy * start_radius),
        (end[0] - ux * end_radius, end[1] - uy * end_radius),
        color=color,
        linewidth=linewidth,
        zorder=zorder,
    )
