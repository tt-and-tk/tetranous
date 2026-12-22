"""docs/concepts/fully-connected-layer.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUTPUT_DIRECTORY = Path(__file__).resolve().parent.parent / "figures"

# 入力の値とノードの円の半径
INPUT_RADIUS = 0.3
NODE_RADIUS = 0.45

# 縦に並べる3つの円の高さと，省略を表す点の高さ
HEIGHTS = (2.4, 1.2, -0.9)
DOTS_HEIGHT = 0.15


def save(figure, name):
    """図をfully-connected-layer-<name>.pngとして書き出して閉じる．"""
    figure.savefig(OUTPUT_DIRECTORY / f"fully-connected-layer-{name}.png", dpi=100, bbox_inches="tight")
    plt.close(figure)


def create_axes(size, x_limits, y_limits):
    """軸を表示しない，縦横の縮尺が同じ図を作る．"""
    figure, axes = plt.subplots(figsize=size)
    axes.set_aspect("equal")
    axes.set_xlim(*x_limits)
    axes.set_ylim(*y_limits)
    axes.axis("off")
    return figure, axes


def draw_circle(axes, center, radius, label, color):
    """中にラベルを書いた円を描く．"""
    axes.add_patch(plt.Circle(center, radius, facecolor="white", edgecolor=color, linewidth=1.5, zorder=3))
    axes.text(*center, label, ha="center", va="center", fontsize=12, zorder=4)


def draw_arrow(axes, start, end):
    """始点から終点への矢印を描く．"""
    style = {"arrowstyle": "-|>", "color": "gray", "linewidth": 1.0, "shrinkA": 0, "shrinkB": 0}
    axes.annotate("", xy=end, xytext=start, arrowprops=style)


def draw_connection(axes, start, start_radius, end, end_radius):
    """2つの円の中心を結ぶ直線のうち，円の外側の部分を矢印で描く．"""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = (dx**2 + dy**2) ** 0.5
    ux, uy = dx / length, dy / length
    draw_arrow(
        axes,
        (start[0] + ux * start_radius, start[1] + uy * start_radius),
        (end[0] - ux * end_radius, end[1] - uy * end_radius),
    )


def draw_node():
    """1つのノードの計算を描いて書き出す．"""
    figure, axes = create_axes((6.0, 4.0), (-0.5, 6.6), (-1.4, 3.2))
    sum_center = (3.0, 0.75)
    function_center = (4.6, 0.75)

    # 入力の値から和への矢印と，矢印に掛ける重み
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
    """すべてのノードがすべての入力の値を受け取る全結合層を描いて書き出す．"""
    figure, axes = create_axes((5.5, 4.5), (-0.6, 5.2), (-1.5, 3.6))

    # すべての入力の値とすべてのノードの間の矢印
    for input_height in HEIGHTS:
        for node_height in HEIGHTS:
            draw_connection(axes, (0.0, input_height), INPUT_RADIUS, (3.0, node_height), NODE_RADIUS)

    # 入力の値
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
