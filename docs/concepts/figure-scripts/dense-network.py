"""docs/concepts/dense-network.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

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

# 入力と各層の，横の位置・円の半径・円の色・見出し
COLUMNS = (
    (0.0, INPUT_RADIUS, "tab:blue", "Input"),
    (3.0, NODE_RADIUS, "tab:orange", "Hidden layer 1"),
    (6.0, NODE_RADIUS, "tab:orange", "Hidden layer 2"),
    (9.0, NODE_RADIUS, "tab:orange", "Output layer"),
)

# 出力の横の位置
OUTPUT_X = 10.9


def save(figure, name):
    """図をdense-network-<name>.pngとして書き出して閉じる．"""
    figure.savefig(OUTPUT_DIRECTORY / f"dense-network-{name}.png", dpi=100, bbox_inches="tight")
    plt.close(figure)


def draw_layers():
    """入力・2つの中間層・出力層を順につないだ多層パーセプトロンを描いて書き出す．"""
    figure, axes = create_axes((9.5, 4.2), (-0.6, 11.6), (-1.5, 3.6))

    # 隣り合う列の，すべての円の間の矢印
    for (start_x, start_radius, _, _), (end_x, end_radius, _, _) in zip(COLUMNS, COLUMNS[1:]):
        for start_height in HEIGHTS:
            for end_height in HEIGHTS:
                draw_connection(axes, (start_x, start_height), start_radius, (end_x, end_height), end_radius)

    # 入力と各層の円，省略を表す点，見出し
    for x, radius, color, title in COLUMNS:
        for height in HEIGHTS:
            draw_circle(axes, (x, height), radius, "", color)
        axes.text(x, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)
        axes.text(x, 3.3, title, ha="center", va="center", fontsize=11)

    # 出力層のノードごとの出力
    for height in HEIGHTS:
        draw_arrow(axes, (COLUMNS[-1][0] + NODE_RADIUS, height), (OUTPUT_X, height))
    axes.text(OUTPUT_X, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)
    axes.text(OUTPUT_X, 3.3, "Output", ha="center", va="center", fontsize=11)

    save(figure, "layers")


def main():
    """すべての図を描いて書き出す．"""
    draw_layers()


if __name__ == "__main__":
    main()
