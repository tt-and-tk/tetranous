"""docs/concepts/neural-network/overview.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from figure_output import save
from network_diagram import create_axes, draw_arrow

# 箱の高さの半分
HALF_HEIGHT = 0.5

# 上の段に左から順に並べる箱の，左端・右端・文字・色．値は青，計算はオレンジで描く
FLOW_BOXES = (
    (0.0, 2.2, "Explanatory\nvariables", "tab:blue"),
    (3.0, 5.6, "Neural network\n(weights, biases)", "tab:orange"),
    (6.4, 7.8, "Output", "tab:blue"),
    (8.6, 10.6, "Loss function", "tab:orange"),
    (11.4, 12.6, "Loss", "tab:blue"),
)

# 目的変数の値の箱の，縦の中心
TARGET_Y = -1.8

# 重みとバイアスの更新を表す矢印が通る高さ
UPDATE_Y = 1.3


def draw_box(axes, left, right, y, label, color):
    """縦の中心がyの，中に文字を書いた箱を描く．"""
    size = (right - left, 2 * HALF_HEIGHT)
    axes.add_patch(plt.Rectangle((left, y - HALF_HEIGHT), *size, facecolor="white", edgecolor=color, linewidth=1.5))
    axes.text((left + right) / 2, y, label, ha="center", va="center", fontsize=11)


def draw_flow():
    """説明変数の値から損失を計算し，重みとバイアスを更新する流れを描いて書き出す．"""
    figure, axes = create_axes((11.0, 4.0), (-0.2, 12.8), (-2.5, 2.0))

    # 上の段の箱と，隣り合う箱の間の矢印
    for left, right, label, color in FLOW_BOXES:
        draw_box(axes, left, right, 0.0, label, color)
    for (_, start, _, _), (end, _, _, _) in zip(FLOW_BOXES, FLOW_BOXES[1:]):
        draw_arrow(axes, (start, 0.0), (end, 0.0))

    # 目的変数の値の箱と，損失関数への矢印
    loss_left, loss_right, _, _ = FLOW_BOXES[3]
    draw_box(axes, loss_left, loss_right, TARGET_Y, "Target\nvariables", "tab:blue")
    loss_x = (loss_left + loss_right) / 2
    draw_arrow(axes, (loss_x, TARGET_Y + HALF_HEIGHT), (loss_x, -HALF_HEIGHT))

    # 損失からニューラルネットワークへ戻る，重みとバイアスの更新の矢印
    start_x = (FLOW_BOXES[4][0] + FLOW_BOXES[4][1]) / 2
    end_x = (FLOW_BOXES[1][0] + FLOW_BOXES[1][1]) / 2
    axes.plot((start_x, start_x, end_x), (HALF_HEIGHT, UPDATE_Y, UPDATE_Y), color="gray", linewidth=1.0)
    draw_arrow(axes, (end_x, UPDATE_Y), (end_x, HALF_HEIGHT))
    axes.text(
        (start_x + end_x) / 2,
        UPDATE_Y + 0.12,
        "Update weights and biases to reduce the loss",
        ha="center",
        va="bottom",
        fontsize=11,
    )

    save(figure, "overview-flow.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_flow()


if __name__ == "__main__":
    main()
