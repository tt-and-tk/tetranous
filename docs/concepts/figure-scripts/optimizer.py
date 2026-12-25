"""docs/concepts/neural-network/optimizer.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save

# 学習率を比べる図の始点
QUADRATIC_START = (4.0, 2.0)

# 学習率を比べる図の学習率と更新の回数
QUADRATIC_LEARNING_RATES = (0.01, 0.1, 0.26)
QUADRATIC_UPDATE_COUNT = 10

# 学習率を比べる図で等高線を描く値
QUADRATIC_CONTOUR_LEVELS = (2, 8, 18, 32, 50, 72)

# 行き着く点の図の始点・学習率・更新の回数
CUBIC_START = 2.0
CUBIC_LEARNING_RATE = 0.01
CUBIC_UPDATE_COUNT = 50


def quadratic(x, y):
    """学習率を比べる図の関数の値を返す．"""
    return x**2 + 4 * y**2


def quadratic_gradient(point):
    """学習率を比べる図の関数について，指定した点での勾配を返す．"""
    x, y = point
    return np.array((2 * x, 8 * y))


def cubic(x):
    """行き着く点の図の関数の値を返す．"""
    return x**3 - 3 * x


def cubic_gradient(x):
    """行き着く点の図の関数について，指定した点での勾配を返す．"""
    return 3 * x**2 - 3


def descend(gradient, start, learning_rate, update_count):
    """始点から始めて，勾配降下法で更新するたびの点を順に並べた配列を返す．"""
    points = [np.array(start)]
    for _ in range(update_count):
        points.append(points[-1] - learning_rate * gradient(points[-1]))
    return np.array(points)


def draw_learning_rate():
    """学習率ごとの点の動きを関数の等高線の上に描き，左右に並べて書き出す．"""
    figure, all_axes = plt.subplots(1, len(QUADRATIC_LEARNING_RATES), figsize=(10.0, 4.8), sharey=True)
    x, y = np.meshgrid(np.linspace(-1.5, 5.0, 261), np.linspace(-5.0, 5.0, 401))

    for axes, learning_rate in zip(all_axes, QUADRATIC_LEARNING_RATES):
        # 等高線と，値が最小になる点
        axes.contour(
            x,
            y,
            quadratic(x, y),
            levels=QUADRATIC_CONTOUR_LEVELS,
            colors="tab:blue",
            linewidths=0.8,
            alpha=0.6,
        )
        axes.scatter(0.0, 0.0, color="tab:green", marker="*", s=120, zorder=6, label="minimum")

        # 点の動きと始点
        points = descend(quadratic_gradient, QUADRATIC_START, learning_rate, QUADRATIC_UPDATE_COUNT)
        axes.plot(points[:, 0], points[:, 1], color="tab:orange", marker="o", markersize=4, linewidth=1.2, zorder=4)
        axes.scatter(*QUADRATIC_START, color="black", zorder=5, label="start (4, 2)")

        # 縦横の縮尺をそろえ，軸の名前と題を付ける
        axes.set_aspect("equal")
        axes.set_xlabel("$x$")
        axes.set_title(f"learning rate {learning_rate:g}")

    # 左端の図にだけ縦軸の名前と凡例を付け，全体を書き出す
    all_axes[0].set_ylabel("$y$")
    all_axes[0].legend(loc="lower right", fontsize=9)
    save(figure, "optimizer-learning-rate.png")


def draw_stationary_points():
    """関数のグラフの上に，始点からの点の動きと勾配が0の2点を描いて書き出す．"""
    figure, axes = plt.subplots(figsize=(7.0, 4.8))

    # 関数のグラフ
    x = np.linspace(-3.1, 2.4, 551)
    axes.plot(x, cubic(x), color="tab:blue", linewidth=1.5, label="$f(x) = x^3 - 3x$")

    # 点の動きと始点
    points = descend(cubic_gradient, CUBIC_START, CUBIC_LEARNING_RATE, CUBIC_UPDATE_COUNT)
    axes.scatter(points, cubic(points), color="tab:orange", s=22, zorder=4, label="updates")
    axes.scatter(CUBIC_START, cubic(CUBIC_START), color="black", zorder=5, label="start $x = 2$")

    # 勾配が0の2点とその点での接線
    for point, color, offset, align in ((-1.0, "tab:red", 10, "bottom"), (1.0, "tab:green", -10, "top")):
        value = cubic(point)
        axes.plot((point - 0.6, point + 0.6), (value, value), color=color, linestyle="--", linewidth=1.2, zorder=3)
        axes.scatter(point, value, color=color, s=60, zorder=6)
        axes.annotate(
            f"gradient 0\n$x = {point:g}$, $f(x) = {value:g}$",
            (point, value),
            xytext=(0, offset),
            textcoords="offset points",
            color=color,
            ha="center",
            va=align,
        )

    # 表示の範囲と軸の名前と凡例を付けて書き出す
    axes.set_ylim(-21.0, 7.0)
    axes.set_xlabel("$x$")
    axes.set_ylabel("$f(x)$")
    axes.grid(True, linewidth=0.3)
    axes.legend(loc="lower right", fontsize=9)
    save(figure, "optimizer-stationary-points.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_learning_rate()
    draw_stationary_points()


if __name__ == "__main__":
    main()
