"""docs/concepts/dense-layer.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from network_diagram import (
    DOTS_HEIGHT,
    HEIGHTS,
    INPUT_RADIUS,
    NODE_RADIUS,
    OUTPUT_DIRECTORY,
    create_axes,
    draw_arrow,
    draw_circle,
    draw_connection,
)


def save(figure, name):
    """図をdense-layer-<name>.pngとして書き出して閉じる．"""
    figure.savefig(OUTPUT_DIRECTORY / f"dense-layer-{name}.png", dpi=100, bbox_inches="tight")
    plt.close(figure)


def draw_node():
    """1つのノードの計算を描いて書き出す．"""
    figure, axes = create_axes((6.0, 4.0), (-0.5, 6.6), (-1.4, 3.2))
    sum_center = (3.0, 0.75)
    function_center = (4.6, 0.75)

    # 入力から和への矢印と，矢印に掛ける重み
    for height, index in zip(HEIGHTS, ("1", "2", "k")):
        draw_circle(axes, (0.0, height), INPUT_RADIUS, f"$x_{index}$", "tab:blue")
        draw_connection(axes, (0.0, height), INPUT_RADIUS, sum_center, NODE_RADIUS)
        middle = (height + sum_center[1]) / 2
        axes.text(1.5, middle + 0.2, f"$w_{index}$", ha="center", va="bottom", fontsize=12)
    axes.text(0.0, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)

    # 和に足すバイアス
    axes.text(3.0, 2.4, "$b$", ha="center", va="center", fontsize=12)
    draw_arrow(axes, (3.0, 2.15), (3.0, sum_center[1] + NODE_RADIUS))

    # 和，活性化関数，出力の順の流れ
    draw_circle(axes, sum_center, NODE_RADIUS, r"$\Sigma$", "tab:orange")
    draw_circle(axes, function_center, NODE_RADIUS, "$f$", "tab:orange")
    draw_connection(axes, sum_center, NODE_RADIUS, function_center, NODE_RADIUS)
    draw_arrow(axes, (function_center[0] + NODE_RADIUS, 0.75), (5.9, 0.75))
    axes.text(6.15, 0.75, "$y$", ha="center", va="center", fontsize=12)

    # ノードの範囲
    axes.add_patch(plt.Rectangle((2.3, 0.05), 3.0, 1.4, fill=False, edgecolor="tab:orange", linestyle="--"))
    axes.text(3.8, -0.2, "Node", ha="center", va="center", fontsize=11)

    save(figure, "node")


def draw_layer():
    """すべてのノードがすべての入力を受け取る全結合層を描いて書き出す．"""
    figure, axes = create_axes((5.5, 4.5), (-0.6, 5.2), (-1.5, 3.6))

    # すべての入力とすべてのノードの間の矢印
    for input_height in HEIGHTS:
        for node_height in HEIGHTS:
            draw_connection(axes, (0.0, input_height), INPUT_RADIUS, (3.0, node_height), NODE_RADIUS)

    # 入力
    for height, index in zip(HEIGHTS, ("1", "2", "k")):
        draw_circle(axes, (0.0, height), INPUT_RADIUS, f"$x_{index}$", "tab:blue")

    # ノードと，ノードごとの出力
    for height, index in zip(HEIGHTS, ("1", "2", "m")):
        draw_circle(axes, (3.0, height), NODE_RADIUS, "", "tab:orange")
        draw_arrow(axes, (3.0 + NODE_RADIUS, height), (4.4, height))
        axes.text(4.7, height, f"$y_{index}$", ha="center", va="center", fontsize=12)

    # 省略を表す点と，列の見出し
    for x, title in ((0.0, "Input"), (3.0, "Nodes"), (4.7, "Output")):
        axes.text(x, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)
        axes.text(x, 3.3, title, ha="center", va="center", fontsize=11)

    save(figure, "layer")


def main():
    """すべての図を描いて書き出す．"""
    draw_node()
    draw_layer()


if __name__ == "__main__":
    main()
