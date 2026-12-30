"""docs/concepts/neural-network/weight-initialization.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from figure_output import save
from network_diagram import DOTS_HEIGHT, HEIGHTS, INPUT_RADIUS, NODE_RADIUS, create_axes, draw_arrow, draw_circle


def draw_dense():
    """全結合層の入力の数とノードの数を示し，1番目のノードに入る重みを描く．"""
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Yu Gothic", "Meiryo", "Hiragino Sans"]
    figure, axes = create_axes((9.0, 6.2), (-1.1, 7.9), (-2.7, 3.7))
    node_x = 4.6
    output_x = 7.0

    # すべての入力を各ノードにつなぎ，1番目のノードへの矢印だけを青で描く
    for height, index in zip(HEIGHTS, ("1", "2", "k")):
        draw_circle(axes, (0, height), INPUT_RADIUS, f"$x_{index}$", "tab:blue")
        for number, node_height in enumerate(HEIGHTS, 1):
            color = "tab:blue" if number == 1 else "lightgray"
            slope = (node_height - height) / node_x
            offset = NODE_RADIUS / (1 + slope**2) ** 0.5
            end = (node_x - offset, node_height - offset * slope)
            style = {"arrowstyle": "-|>", "color": color, "linewidth": 1.5, "shrinkB": 0}
            axes.annotate("", xy=end, xytext=(0, height), arrowprops=style,
                          zorder=2 if number == 1 else 1)
        axes.text(1.25, height + (HEIGHTS[0] - height) * 1.25 / node_x + 0.25,
                  f"$w_{{1{index}}}$", color="tab:blue", ha="center", fontsize=13)

    # ノードの番号と出力
    for height, index in zip(HEIGHTS, ("1", "2", "m")):
        draw_circle(axes, (node_x, height), NODE_RADIUS, f"${index}$", "tab:orange")
        draw_arrow(axes, (node_x + NODE_RADIUS, height), (output_x - 0.35, height))
        axes.text(output_x, height, f"$y_{index}$", ha="center", va="center", fontsize=13)

    # 列の見出しと省略を表す点
    axes.text(2.2, 3.35, "重み $w_{1j}$", ha="center", va="center", color="tab:blue", fontsize=13)
    for x, title in ((0, "入力の数 $k$"), (node_x, "ノードの数 $m$"), (output_x, "出力")):
        axes.text(x, 3.35, title, ha="center", va="center", fontsize=13)
        axes.text(x, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)

    # 青い矢印に対応する重みを使って1番目のノードの出力を表す
    axes.text(3.4, -1.85, "1番目のノードの出力", ha="center", fontsize=12)
    axes.text(3.4, -2.4, r"$y_1 = f(w_{11} x_1 + w_{12} x_2 + \cdots + w_{1k} x_k + b_1)$",
              ha="center", fontsize=15)
    save(figure, "weight-initialization-dense.png")


if __name__ == "__main__":
    draw_dense()
