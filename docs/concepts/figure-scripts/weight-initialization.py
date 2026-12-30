"""docs/concepts/neural-network/weight-initialization.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from figure_output import save


def draw_variance():
    """入力がすべて1のときの重み付き和の分散を，各重みの分散を横に並べて表す．"""
    figure, axes = plt.subplots(figsize=(6.0, 2.5))

    # 上から順に，入力の数だけを増やした場合と，さらに重みの分散を小さくした場合を比べる
    cases = [(2, 1, "tab:blue"), (8, 1, "tab:blue"), (8, 0.25, "tab:orange")]
    for row, (count, variance, color) in enumerate(cases):
        for index in range(count):
            axes.barh(row, variance, left=index * variance, height=0.58, color=color, edgecolor="white")
        axes.text(count * variance + 0.1, row, f"${count * variance:g}v$", va="center")

    # 横軸の目盛りを基準の分散vの倍数で示す
    axes.set_yticks(range(3), ["$k = 2$", "$k = 8$", "$k = 8$"])
    axes.invert_yaxis()
    axes.set_xticks(range(0, 9, 2), ["0", "$2v$", "$4v$", "$6v$", "$8v$"])
    axes.set_xlim(0, 8.8)
    axes.set_xlabel(r"$\mathrm{Var}(z)$")
    axes.set_axisbelow(True)
    axes.grid(axis="x", linewidth=0.3)
    axes.spines[["top", "right"]].set_visible(False)
    save(figure, "weight-initialization-variance.png")


# スクリプトを直接実行したときだけ図を作る
if __name__ == "__main__":
    # 重み付き和の分散を図にする
    draw_variance()
