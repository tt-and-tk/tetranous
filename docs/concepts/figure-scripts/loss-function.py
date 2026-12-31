"""docs/concepts/neural-network/loss-function.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save

# 点で示す差
MARKED_DIFFERENCES = (1.0, 2.0)

# 点で示す，当てはまるクラスの出力
MARKED_OUTPUTS = (0.1, 0.5)


def draw_squared_error():
    """出力と目的変数の値の差と，差の2乗の関係のグラフを描いて書き出す．"""
    figure, axes = plt.subplots(figsize=(4.0, 3.5))

    # 差の2乗のグラフ
    x = np.linspace(-3.0, 3.0, 301)
    axes.plot(x, x**2, color="tab:blue")

    # 点と，点から両方の軸への破線
    for difference in MARKED_DIFFERENCES:
        square = difference**2
        style = {"color": "tab:orange", "linestyle": "--", "linewidth": 1.0}
        axes.plot((difference, difference, 0.0), (0.0, square, square), **style)
        axes.scatter(difference, square, color="tab:orange", zorder=3)
        label = f"({difference:g}, {square:g})"
        axes.annotate(label, (difference, square), xytext=(8, -4), textcoords="offset points", fontsize=10)

    axes.axhline(0.0, color="gray", linewidth=0.8)
    axes.axvline(0.0, color="gray", linewidth=0.8)
    axes.set_xlim(-3.0, 3.0)
    axes.set_ylim(-0.5, 9.0)
    axes.set_xlabel("$y - t$")
    axes.set_ylabel("$(y - t)^2$")
    axes.grid(True, linewidth=0.3)
    save(figure, "loss-function-squared-error.png")


def draw_cross_entropy():
    """当てはまるクラスの出力と，1件のデータの交差エントロピーの関係のグラフを描いて書き出す．"""
    figure, axes = plt.subplots(figsize=(4.0, 3.5))

    # 出力の対数の符号を反転した値のグラフ
    y = np.linspace(0.001, 1.0, 1000)
    axes.plot(y, -np.log(y), color="tab:blue")

    # 点と，点から両方の軸への破線
    for output in MARKED_OUTPUTS:
        loss = -np.log(output)
        style = {"color": "tab:orange", "linestyle": "--", "linewidth": 1.0}
        axes.plot((output, output, 0.0), (0.0, loss, loss), **style)
        axes.scatter(output, loss, color="tab:orange", zorder=3)
        label = f"({output:g}, {loss:.2f})"
        axes.annotate(label, (output, loss), xytext=(8, 4), textcoords="offset points", fontsize=10)

    axes.axhline(0.0, color="gray", linewidth=0.8)
    axes.axvline(0.0, color="gray", linewidth=0.8)
    axes.set_xlim(-0.05, 1.05)
    axes.set_ylim(-0.3, 5.0)
    axes.set_xlabel("$y$")
    axes.set_ylabel(r"$-\ln y$")
    axes.grid(True, linewidth=0.3)
    save(figure, "loss-function-cross-entropy.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_squared_error()
    draw_cross_entropy()


if __name__ == "__main__":
    main()
