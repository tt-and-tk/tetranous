"""docs/concepts/neural-network/dense-network.mdの図を描き，docs/concepts/figures/にPNGで書き出す．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from figure_output import save
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from network_diagram import (
    DOTS_HEIGHT,
    HEIGHTS,
    INPUT_RADIUS,
    NODE_RADIUS,
    create_axes,
    draw_arrow,
    draw_circle,
    draw_connection,
)

# データの数を表す色と，データの数の意味．行列の図と，具体的な大きさの図に共通である
DATA_COLOR = "tab:purple"
DATA_MEANING = "number of data"

# 層のつながりの図の，入力と各層の，横の位置・円の半径・円の色・見出し
LAYERS_COLUMNS = (
    (0.0, INPUT_RADIUS, "tab:blue", "Input"),
    (3.0, NODE_RADIUS, "tab:orange", "Hidden layer 1"),
    (6.0, NODE_RADIUS, "tab:orange", "Hidden layer 2"),
    (9.0, NODE_RADIUS, "tab:orange", "Output layer"),
)

# 層のつながりの図の，出力の横の位置
LAYERS_OUTPUT_X = 10.9

# 行列の図で，辺の長さが表す数ごとの，辺の長さ・記号・色・意味
DATA_EDGE = (2.4, "$n$", DATA_COLOR, DATA_MEANING)
INPUT_EDGE = (1.7, "$k_l$", "tab:brown", "number of inputs of layer $l$")
NODE_EDGE = (1.1, "$m_l$", "deeppink", "number of nodes of layer $l$")

# 具体的な大きさの図の，データの数
EXAMPLE_DATA_COUNT = 10

# 具体的な大きさの図の，円の半径，縦に隣り合う円の中心の間隔，横に隣り合う列の間隔
EXAMPLE_RADIUS = 0.3
EXAMPLE_INTERVAL = 0.8
EXAMPLE_COLUMN_INTERVAL = 4.0

# 具体的な大きさの図の，行列の記号の縦の位置
EXAMPLE_SYMBOL_Y = -3.7

# 具体的な大きさの図に左から順に並べる，入力と各層の，円の数・円の色・見出し・円が表すもの・入力と各層の出力の行列の記号
EXAMPLE_COLUMNS = (
    (4, "tab:blue", "Input", "inputs", "$X$"),
    (8, "tab:orange", "Hidden layer 1", "nodes", "$H_1$"),
    (6, "tab:green", "Hidden layer 2", "nodes", "$H_2$"),
    (3, "tab:red", "Output layer", "nodes", "$H_3$"),
)


def draw_layers():
    """入力・2つの隠れ層・出力層を順につないだ多層パーセプトロンを描いて書き出す．この図はoverview.mdでも使い，その本文で円の色と矢印の向きに触れている．"""
    figure, axes = create_axes((9.5, 4.2), (-0.6, 11.6), (-1.5, 3.6))

    # 隣り合う列の，すべての円の間の矢印
    for (start_x, start_radius, _, _), (end_x, end_radius, _, _) in zip(LAYERS_COLUMNS, LAYERS_COLUMNS[1:]):
        for start_height in HEIGHTS:
            for end_height in HEIGHTS:
                draw_connection(axes, (start_x, start_height), start_radius, (end_x, end_height), end_radius)

    # 入力と各層の円，省略を表す点，見出し
    for x, radius, color, title in LAYERS_COLUMNS:
        for height in HEIGHTS:
            draw_circle(axes, (x, height), radius, "", color)
        axes.text(x, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)
        axes.text(x, 3.3, title, ha="center", va="center", fontsize=11)

    # 出力層のノードごとの出力
    for height in HEIGHTS:
        draw_arrow(axes, (LAYERS_COLUMNS[-1][0] + NODE_RADIUS, height), (LAYERS_OUTPUT_X, height))
    axes.text(LAYERS_OUTPUT_X, DOTS_HEIGHT, r"$\vdots$", ha="center", va="center", fontsize=14)
    axes.text(LAYERS_OUTPUT_X, 3.3, "Output", ha="center", va="center", fontsize=11)

    save(figure, "dense-network-layers.png")


def draw_matrix(axes, left, symbol, row_count_edge, column_count_edge):
    """縦の中心が0の長方形で行列を描き，左の辺に行の数を，上の辺に列の数を書く．"""

    # 行列を表す長方形
    height, row_count_symbol, row_count_color, _ = row_count_edge
    width, column_count_symbol, column_count_color, _ = column_count_edge
    bottom, top, right = -height / 2, height / 2, left + width
    axes.add_patch(plt.Rectangle((left, bottom), width, height, facecolor="whitesmoke", edgecolor="none"))

    # 行の数を表す左右の辺と，列の数を表す上下の辺
    for x in (left, right):
        axes.plot((x, x), (bottom, top), color=row_count_color, linewidth=2.5)
    for y in (bottom, top):
        axes.plot((left, right), (y, y), color=column_count_color, linewidth=2.5)

    # 行列の記号，行の数，列の数
    axes.text((left + right) / 2, 0.0, symbol, ha="center", va="center", fontsize=14)
    axes.text(left - 0.12, 0.0, row_count_symbol, ha="right", va="center", fontsize=13, color=row_count_color)
    axes.text(
        (left + right) / 2,
        top + 0.12,
        column_count_symbol,
        ha="center",
        va="bottom",
        fontsize=13,
        color=column_count_color,
    )


def draw_matrices():
    """1つの層のミニバッチの計算に使う各行列の，行の数と列の数を描いて書き出す．"""
    figure, axes = create_axes((9.5, 4.0), (-0.6, 10.4), (-2.9, 1.8))

    # 活性化関数を施す前の値を求める行列と，出力の行列
    draw_matrix(axes, 0.0, "$H_{l-1}$", DATA_EDGE, INPUT_EDGE)
    draw_matrix(axes, 2.5, r"$W_l^\top$", INPUT_EDGE, NODE_EDGE)
    axes.text(4.1, 0.0, "$+$", ha="center", va="center", fontsize=16)
    draw_matrix(axes, 4.9, "$B_l$", DATA_EDGE, NODE_EDGE)
    draw_matrix(axes, 8.3, "$H_l$", DATA_EDGE, NODE_EDGE)

    # 活性化関数
    draw_arrow(axes, (6.3, 0.0), (7.7, 0.0))
    axes.text(7.0, 0.15, "$f_l$", ha="center", va="bottom", fontsize=14)

    # 辺の色ごとの，記号とその意味
    for index, (_, symbol, color, meaning) in enumerate((DATA_EDGE, INPUT_EDGE, NODE_EDGE)):
        axes.text(0.0, -1.8 - 0.4 * index, f"{symbol}: {meaning}", ha="left", va="center", fontsize=11, color=color)

    save(figure, "dense-network-matrices.png")


def draw_shape(axes, center, symbol, row_count, column_count):
    """行列の記号の下に，(行の数, 列の数)の形で形状を書く．row_countとcolumn_countは，数と色の組である．"""

    # 行列の記号
    x, y = center
    axes.text(x, y, symbol, ha="center", va="center", fontsize=13)

    # 形状の文字を，数だけ色を変えて横に並べる
    parts = (("(", "black"), row_count, (", ", "black"), column_count, (")", "black"))
    areas = [TextArea(str(text), textprops={"color": color, "fontsize": 12}) for text, color in parts]
    shape = HPacker(children=areas, align="baseline", pad=0, sep=0)
    axes.add_artist(AnnotationBbox(shape, (x, y - 0.6), frameon=False, pad=0))


def draw_example():
    """具体的な大きさの多層パーセプトロンを，円を省略せずに，各行列の形状と合わせて描いて書き出す．"""
    figure, axes = create_axes((12.2, 7.2), (-1.1, 16.2), (-5.9, 4.4))

    # 列ごとの横の位置
    column_xs = [index * EXAMPLE_COLUMN_INTERVAL for index in range(len(EXAMPLE_COLUMNS))]

    # 列ごとの，円の中心
    centers = [
        [(x, EXAMPLE_INTERVAL * ((count - 1) / 2 - index)) for index in range(count)]
        for x, (count, *_) in zip(column_xs, EXAMPLE_COLUMNS)
    ]

    # 隣り合う列の，すべての円の間の矢印
    for starts, ends in zip(centers, centers[1:]):
        for start in starts:
            for end in ends:
                draw_connection(axes, start, EXAMPLE_RADIUS, end, EXAMPLE_RADIUS)

    # 出力層のノードごとの出力の矢印
    for x, y in centers[-1]:
        draw_arrow(axes, (x + EXAMPLE_RADIUS, y), (x + EXAMPLE_COLUMN_INTERVAL - EXAMPLE_RADIUS, y))

    # 入力と各層の，円・見出し・円の数を描く．円の右側の矢印の真下には，入力と各層の出力の行列の形状を書く
    data = (EXAMPLE_DATA_COUNT, DATA_COLOR)
    for x, (count, color, title, unit, symbol), column_centers in zip(column_xs, EXAMPLE_COLUMNS, centers):
        for center in column_centers:
            draw_circle(axes, center, EXAMPLE_RADIUS, "", color)
        axes.text(x, 4.1, title, ha="center", va="center", fontsize=12)
        axes.text(x, 3.6, f"{count} {unit}", ha="center", va="center", fontsize=12, color=color)
        draw_shape(axes, (x + EXAMPLE_COLUMN_INTERVAL / 2, EXAMPLE_SYMBOL_Y), symbol, data, (count, color))

    # 各層の円の真下の，転置した重みの形状
    for index, (previous, layer) in enumerate(zip(EXAMPLE_COLUMNS, EXAMPLE_COLUMNS[1:]), 1):
        center = (column_xs[index], EXAMPLE_SYMBOL_Y)
        draw_shape(axes, center, rf"$W_{index}^\top$", (previous[0], previous[1]), (layer[0], layer[1]))

    # 形状の読み方と，データの数の色．横の位置は，横の間隔を円の並びの数だけ並べた幅の中央とする
    note_x = len(EXAMPLE_COLUMNS) * EXAMPLE_COLUMN_INTERVAL / 2
    axes.text(note_x, -5.1, "Shape: (number of rows, number of columns)", ha="center", va="center", fontsize=11)
    axes.text(
        note_x,
        -5.6,
        f"{EXAMPLE_DATA_COUNT}: {DATA_MEANING}",
        ha="center",
        va="center",
        fontsize=11,
        color=DATA_COLOR,
    )

    save(figure, "dense-network-example.png")


def main():
    """すべての図を描いて書き出す．"""
    draw_layers()
    draw_matrices()
    draw_example()


if __name__ == "__main__":
    main()
