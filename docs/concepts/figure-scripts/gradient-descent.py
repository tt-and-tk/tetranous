"""docs/concepts/math/gradient-descent.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save

# 始点
START = (4.0, 2.0)

# 比べる学習率と，更新の回数
LEARNING_RATES = (0.01, 0.1, 0.26)
UPDATE_COUNT = 10

# 等高線を描く値
CONTOUR_LEVELS = (2, 8, 18, 32, 50, 72)


def f(x, y):
    """例の関数の値を返す．"""
    return x**2 + 4 * y**2


def gradient(point):
    """例の関数の，指定した点での勾配を返す．"""
    x, y = point
    return np.array((2 * x, 8 * y))


def descend(learning_rate):
    """始点と，勾配降下法で更新するたびの点を，順に並べた配列を返す．"""
    points = [np.array(START)]
    for _ in range(UPDATE_COUNT):
        points.append(points[-1] - learning_rate * gradient(points[-1]))
    return np.array(points)


def draw_learning_rate():
    """学習率ごとの点の動きを，例の関数の等高線の上に描き，左右に並べて書き出す．"""
    figure, all_axes = plt.subplots(1, len(LEARNING_RATES), figsize=(10.0, 4.8), sharey=True)
    x, y = np.meshgrid(np.linspace(-1.5, 5.0, 261), np.linspace(-5.0, 5.0, 401))

    for axes, learning_rate in zip(all_axes, LEARNING_RATES):
        # 等高線と，値が最小になる点
        axes.contour(x, y, f(x, y), levels=CONTOUR_LEVELS, colors="tab:blue", linewidths=0.8, alpha=0.6)
        axes.scatter(0.0, 0.0, color="tab:green", marker="*", s=120, zorder=6, label="minimum")

        # 点の動きと始点
        points = descend(learning_rate)
        axes.plot(points[:, 0], points[:, 1], color="tab:orange", marker="o", markersize=4, linewidth=1.2, zorder=4)
        axes.scatter(*START, color="black", zorder=5, label="start (4, 2)")

        # 縦横の縮尺をそろえ，軸の名前と題を付ける
        axes.set_aspect("equal")
        axes.set_xlabel("$x$")
        axes.set_title(f"learning rate {learning_rate:g}")

    # 左端の図にだけ縦軸の名前と凡例を付け，全体を書き出す
    all_axes[0].set_ylabel("$y$")
    all_axes[0].legend(loc="lower right", fontsize=9)
    save(figure, "gradient-descent-learning-rate.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_learning_rate()


if __name__ == "__main__":
    main()
