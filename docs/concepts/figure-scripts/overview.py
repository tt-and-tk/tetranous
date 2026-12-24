"""docs/concepts/neural-network/overview.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from figure_output import save
from network_diagram import create_axes, draw_arrow

# 箱の高さの半分
HALF_HEIGHT = 0.5

# 上の段に左から順に並べる箱の，左端・右端・文字・色．値は青，ニューラルネットワークはオレンジで描く
INPUT_BOX = (0.0, 2.2, "Input\n(explanatory\nvariables)", "tab:blue")
NETWORK_BOX = (3.2, 5.8, "Neural network\n(weights, biases)", "tab:orange")
PREDICTION_BOX = (6.8, 8.6, "Prediction", "tab:blue")
LOSS_BOX = (9.9, 11.5, "Loss", "tab:blue")
FLOW_BOXES = (INPUT_BOX, NETWORK_BOX, PREDICTION_BOX, LOSS_BOX)

# 目的変数の値の箱の，縦の中心
TARGET_Y = -1.9

# 重みとバイアスの調整を表す矢印が通る高さ
ADJUST_Y = 1.7


def draw_box(axes, box, y):
    """縦の中心がyの，中に文字を書いた箱を描く．"""
    left, right, label, color = box
    size = (right - left, 2 * HALF_HEIGHT)
    axes.add_patch(plt.Rectangle((left, y - HALF_HEIGHT), *size, facecolor="white", edgecolor=color, linewidth=1.5))
    axes.text((left + right) / 2, y, label, ha="center", va="center", fontsize=11)


def draw_range(axes, left, right, bottom, top, label, color):
    """左下に名前を書いた，薄い色の範囲を描く．"""
    size = (right - left, top - bottom)
    axes.add_patch(plt.Rectangle((left, bottom), *size, facecolor=color, edgecolor="gray", linestyle="--", zorder=0))
    axes.text(left + 0.15, bottom + 0.12, label, ha="left", va="bottom", fontsize=12, fontweight="bold")


def draw_flow():
    """入力から予測値と損失を計算し，重みとバイアスを調整する流れを描いて書き出す．"""
    figure, axes = create_axes((11.0, 5.0), (-0.7, 12.0), (-2.8, 2.5))

    # 学習の範囲と，その中の順伝播の範囲
    draw_range(axes, -0.6, 11.9, -2.7, 2.4, "Training (repeated)", "whitesmoke")
    draw_range(axes, -0.3, PREDICTION_BOX[1] + 0.3, -1.2, 0.8, "Forward propagation", "lightcyan")

    # 上の段の箱と，隣り合う箱の間の矢印
    for box in FLOW_BOXES:
        draw_box(axes, box, 0.0)
    for (_, start, _, _), (end, _, _, _) in zip(FLOW_BOXES, FLOW_BOXES[1:]):
        draw_arrow(axes, (start, 0.0), (end, 0.0))

    # 目的変数の値の箱と，損失への矢印
    loss_left, loss_right, _, _ = LOSS_BOX
    draw_box(axes, (loss_left, loss_right, "Target\nvariables", "tab:blue"), TARGET_Y)
    loss_x = (loss_left + loss_right) / 2
    draw_arrow(axes, (loss_x, TARGET_Y + HALF_HEIGHT), (loss_x, -HALF_HEIGHT))

    # 損失からニューラルネットワークへ戻る，重みとバイアスの調整の矢印
    network_x = (NETWORK_BOX[0] + NETWORK_BOX[1]) / 2
    axes.plot((loss_x, loss_x, network_x), (HALF_HEIGHT, ADJUST_Y, ADJUST_Y), color="gray", linewidth=1.0)
    draw_arrow(axes, (network_x, ADJUST_Y), (network_x, HALF_HEIGHT))
    label = "Adjust weights and biases to reduce the loss"
    axes.text((loss_x + network_x) / 2, ADJUST_Y + 0.12, label, ha="center", va="bottom", fontsize=11)

    save(figure, "overview-flow.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_flow()


if __name__ == "__main__":
    main()
