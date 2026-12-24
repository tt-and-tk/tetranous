"""docs/concepts/neural-network/loss-function.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save

# 点で示す差
MARKED_DIFFERENCES = (1.0, 2.0)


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


def main():
    """すべての図を描いて書き出す．"""
    draw_squared_error()


if __name__ == "__main__":
    main()
