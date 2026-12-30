"""一様分布と正規分布の図を描き，PNGで書き出す．"""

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


def draw_uniform():
    """一様分布の平均から両端までの距離と，区間に値が入る確率を示す．"""
    figure, axes = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    lower, upper = -1, 1
    mean = (lower + upper) / 2
    height = 1 / (upper - lower)
    c, d = -0.85, -0.15

    # 確率密度のグラフを描き，区間に対応する長方形を塗る
    axes.plot([lower, lower, upper, upper], [0, height, height, 0], color="tab:blue")
    axes.fill_between([c, d], height, color="tab:blue", alpha=0.3)
    axes.text((c + d) / 2, height / 2, r"$P(c \leq X \leq d)$", ha="center", va="center", fontsize=13)

    # 平均と両端の位置を縦線で示し，平均から両端までの距離を描く
    level = height * 1.18
    axes.vlines([lower, mean, upper], [height, 0, height], level, color="gray", linestyles="--", linewidth=1)
    for end in (lower, upper):
        axes.annotate("", xy=(end, level), xytext=(mean, level), arrowprops={"arrowstyle": "<->"})
        axes.text((mean + end) / 2, level, "$a$", ha="center", va="bottom", fontsize=13)

    # 目盛りに区間の両端，平均，確率密度を表す記号を書く
    axes.set_xlim(lower - 0.2, upper + 0.2)
    axes.set_ylim(0, height * 1.35)
    axes.set_xticks([lower, c, d, mean, upper], ["$l$", "$c$", "$d$", r"$\mu$", "$u$"], fontsize=13)
    axes.set_yticks([height], [r"$\frac{1}{u-l}$"], fontsize=16, va="center")
    axes.set_xlabel("$x$", fontsize=13)
    axes.set_ylabel("確率密度")
    axes.spines[["right", "top"]].set_visible(False)
    save(figure, "uniform-distribution.png")


def normal_density(x, mean, deviation):
    """平均と標準偏差を指定して正規分布の確率密度を求める．"""
    return np.exp(-((x - mean) / deviation) ** 2 / 2) / (np.sqrt(2 * np.pi) * deviation)


def draw_normal():
    """正規分布の平均だけを変えた場合と標準偏差だけを変えた場合を左右に並べる．"""
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    x = np.linspace(-5, 5, 1001)

    # 左右の図で同じ縮尺を使う
    for axes in (left, right):
        axes.set_xlim(x[0], x[-1])
        axes.set_ylim(0, 0.5)
        axes.set_yticks([])
        axes.set_xlabel("$x$", fontsize=12)
        axes.set_ylabel("確率密度")
        axes.spines[["right", "top"]].set_visible(False)

    # 標準偏差を固定し，平均に合わせて山の中心が移る様子を示す
    left.set_title(r"平均だけを変えた場合 ($\mu_1 < \mu_2$)")
    left.set_xticks([-1.5, 1.5], [r"$\mu_1$", r"$\mu_2$"], fontsize=12)
    for mean, color in ((-1.5, "tab:blue"), (1.5, "tab:orange")):
        left.plot(x, normal_density(x, mean, 1), color=color, linewidth=2)
        left.vlines(mean, 0, normal_density(mean, mean, 1), color=color, linestyles="--", linewidth=1)

    # 平均を固定し，標準偏差に応じて山の幅と高さが変わる様子を示す
    right.set_title(r"標準偏差だけを変えた場合 ($\sigma_1 < \sigma_2$)")
    right.set_xticks([0], [r"$\mu$"], fontsize=12)
    right.vlines(0, 0, normal_density(0, 0, 1), color="gray", linestyles="--", linewidth=1)
    right.plot(x, normal_density(x, 0, 1), color="tab:blue", linewidth=2, label=r"$\sigma_1$")
    right.plot(x, normal_density(x, 0, 1.8), color="tab:orange", linewidth=2, label=r"$\sigma_2$")
    right.legend(loc="upper right", frameon=False, fontsize=12)
    save(figure, "normal-distribution.png")


def draw_comparison():
    """一様分布を左に，標準正規分布を右に並べて書き出す．"""
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")

    # 一様分布では区間の両端で確率密度が変わる．両端の位置に縦線を引く
    bound = np.sqrt(3)
    height = 1 / (2 * bound)
    x = np.array([-3.5, -bound, -bound, -1, 1, bound, bound, 3.5])
    density = np.array([0, 0, height, height, height, height, 0, 0])
    draw_distribution(axes[0], "一様分布", x, density)

    # 標準正規分布の確率密度を0.01刻みで求める
    x = np.linspace(-3.5, 3.5, 701)
    density = normal_density(x, 0, 1)
    draw_distribution(axes[1], "標準正規分布", x, density)
    save(figure, "probability-distribution.png")


# 直接実行したときだけ図を作る
if __name__ == "__main__":
    # 日本語の表示に使うフォントを指定し，すべての図を描く
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Yu Gothic", "Meiryo", "Hiragino Sans"]
    draw_uniform()
    draw_normal()
    draw_comparison()
