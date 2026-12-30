"""平均が0で分散が1の一様分布と正規分布の確率密度を描き，PNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_output import save


def draw_distribution(axes, title, x, density):
    """確率密度を描き，値が-1から1までの範囲に入る確率を面積で示す．"""
    axes.plot(x, density, color="tab:blue")
    axes.fill_between(x, density, where=(-1 <= x) & (x <= 1), color="tab:blue", alpha=0.3)

    # 左右の図で同じ目盛りを使う
    axes.set_xlim(-3.5, 3.5)
    axes.set_xticks(range(-3, 4))
    axes.set_ylim(0, 0.45)
    axes.set_yticks(np.arange(0, 0.5, 0.1))
    axes.set_xlabel("$x$")
    axes.set_ylabel("確率密度")
    axes.set_title(title)
    axes.grid(True, linewidth=0.3)


def main():
    """一様分布を左に，標準正規分布を右に並べて書き出す．"""
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Yu Gothic", "Meiryo", "Hiragino Sans"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")

    # 一様分布では区間の両端で確率密度が変わる．両端の位置に縦線を引く
    bound = np.sqrt(3)
    height = 1 / (2 * bound)
    x = np.array([-3.5, -bound, -bound, -1, 1, bound, bound, 3.5])
    density = np.array([0, 0, height, height, height, height, 0, 0])
    draw_distribution(axes[0], "一様分布", x, density)

    # 標準正規分布の確率密度を0.01刻みで求める
    x = np.linspace(-3.5, 3.5, 701)
    density = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    draw_distribution(axes[1], "標準正規分布", x, density)
    save(figure, "probability-distribution.png")


# 直接実行したときだけ図を作る
if __name__ == "__main__":
    # 2つの分布を比較する図を描く
    main()
