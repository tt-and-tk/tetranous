"""docs/concepts/math/partial-derivative.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save

# 偏微分係数と勾配を示す点
POINT_X, POINT_Y = 1.0, 2.0

# 等高線を描く値と，値を書く位置のx座標
CONTOUR_LABEL_X = {2: 0.3, 4: 0.3, 6: 0.3, 8: 0.3, 10: 1.7, 12: 1.7, 14: 1.7, 16: 1.7}

# 勾配の向きと逆の向きの矢印の長さ
ARROW_LENGTH = 0.6


def f(x, y):
    """例の関数の値を返す．"""
    return x**2 * y + y**2


def partial_derivatives(x, y):
    """例の関数の，xとyについての偏微分係数を返す．"""
    return 2 * x * y, x**2 + 2 * y


def contour_y(value, x):
    """例の関数の値がvalueになる正のyを，指定したxについて返す．"""
    return (-(x**2) + np.sqrt(x**4 + 4 * value)) / 2


def draw_slice(axes, function, point, slope, variable, title):
    """1つの変数だけの関数のグラフと，指定した点での接線を描く．"""
    x = np.linspace(point - 1.5, point + 1.5, 301)
    value = function(point)
    axes.plot(x, function(x), color="tab:blue", label=title)
    axes.plot(x, value + slope * (x - point), color="tab:orange", linestyle="--", label=f"tangent (slope {slope:g})")
    axes.scatter(point, value, color="tab:orange", zorder=3)
    axes.set_xlim(point - 1.5, point + 1.5)
    axes.set_ylim(-2.0, 18.0)
    axes.set_xlabel(f"${variable}$")
    axes.legend(loc="upper left", fontsize=9)
    axes.grid(True, linewidth=0.3)


def draw_slices():
    """yを固定した断面と，xを固定した断面を，左右に並べて描いて書き出す．"""
    figure, (left, right) = plt.subplots(1, 2, figsize=(8.0, 3.5))

    slope_x, slope_y = partial_derivatives(POINT_X, POINT_Y)
    draw_slice(left, lambda x: f(x, POINT_Y), POINT_X, slope_x, "x", f"$f(x, {POINT_Y:g})$")
    draw_slice(right, lambda y: f(POINT_X, y), POINT_Y, slope_y, "y", f"$f({POINT_X:g}, y)$")
    left.set_title(f"$y = {POINT_Y:g}$ (fixed)")
    right.set_title(f"$x = {POINT_X:g}$ (fixed)")
    save(figure, "partial-derivative-slices.png")


def draw_gradient():
    """例の関数の等高線と，点から出る勾配の向きと逆の向きの矢印を描いて書き出す．"""
    figure, axes = plt.subplots(figsize=(5.0, 5.0))

    # 等高線．線の上に関数の値を書く
    x, y = np.meshgrid(np.linspace(0.0, 2.0, 201), np.linspace(1.0, 3.0, 201))
    contours = axes.contour(x, y, f(x, y), levels=list(CONTOUR_LABEL_X), colors="tab:blue", linewidths=1.0)
    label_points = [(label_x, contour_y(value, label_x)) for value, label_x in CONTOUR_LABEL_X.items()]
    axes.clabel(contours, fontsize=9, manual=label_points)

    # 点と，点から出る長さをそろえた矢印
    slope_x, slope_y = partial_derivatives(POINT_X, POINT_Y)
    scale = ARROW_LENGTH / np.hypot(slope_x, slope_y)
    dx, dy = slope_x * scale, slope_y * scale
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
    for sign, color, label, align in (
        (1, "tab:red", "gradient direction\n($f$ increases)", "bottom"),
        (-1, "tab:green", "opposite direction\n($f$ decreases)", "top"),
    ):
        end = (POINT_X + sign * dx, POINT_Y + sign * dy)
        arrow = {"arrowstyle": "-|>", "color": color, "linewidth": 2.0, "shrinkA": 0, "shrinkB": 0}
        axes.annotate("", xy=end, xytext=(POINT_X, POINT_Y), arrowprops=arrow, zorder=4)
        axes.text(end[0], end[1] + sign * 0.04, label, color=color, ha="center", va=align, fontsize=10, bbox=box)
    axes.scatter(POINT_X, POINT_Y, color="black", zorder=5)
    axes.annotate("(1, 2)", (POINT_X, POINT_Y), xytext=(8, -12), textcoords="offset points", fontsize=10, bbox=box)

    # 縦横の縮尺をそろえ，軸の名前と題を付けて書き出す
    axes.set_aspect("equal")
    axes.set_xlabel("$x$")
    axes.set_ylabel("$y$")
    axes.set_title("Contours of $f(x, y) = x^2 y + y^2$")
    save(figure, "partial-derivative-gradient.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_slices()
    draw_gradient()


if __name__ == "__main__":
    main()
