"""docs/concepts/math/partial-derivative.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save

# 偏微分係数を示す点
POINT_X, POINT_Y = 1.0, 2.0


def f(x, y):
    """例の関数の値を返す．"""
    return x**2 * y + y**2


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

    # 点での，xについての偏微分係数2xyと，yについての偏微分係数x^2 + 2y
    slope_x = 2 * POINT_X * POINT_Y
    slope_y = POINT_X**2 + 2 * POINT_Y

    draw_slice(left, lambda x: f(x, POINT_Y), POINT_X, slope_x, "x", f"$f(x, {POINT_Y:g})$")
    draw_slice(right, lambda y: f(POINT_X, y), POINT_Y, slope_y, "y", f"$f({POINT_X:g}, y)$")
    left.set_title(f"$y = {POINT_Y:g}$ (fixed)")
    right.set_title(f"$x = {POINT_X:g}$ (fixed)")
    save(figure, "partial-derivative-slices.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_slices()


if __name__ == "__main__":
    main()
