"""全結合層の逆伝播で勾配を足し合わせる行と列を描く．"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from figure_output import save


def draw_matrix(axes, column, color, fill):
    """行列Zで重みとバイアスが影響する列，または入力が影響する行を示す．"""
    axes.set_xlim(-1.8, 5.8)
    axes.set_ylim(-3.4, 7.7)
    axes.axis("off")

    # 行はデータに，列はノードに対応する
    axes.text(2.5, 5.66, "ノード ($m$ 列)", ha="center")
    axes.text(-1.12, 2.5, "データ ($n$ 行)", rotation=90, ha="center", va="center")
    axes.text(-0.4, 5.66, "$Z$", fontsize=16, ha="center")
    for position, row, node in ((0.5, "1", "1"), (2.5, "i", "j"), (4.5, "n", "m")):
        axes.text(-0.35, 5 - position, f"${row}$", ha="center", va="center")
        axes.text(position, 5.29, f"${node}$", ha="center", va="center")

    # 逆伝播で足し合わせる方向に沿って帯を描く
    band = Rectangle((2, 0), 1, 5) if column else Rectangle((0, 2), 5, 1)
    band.set(facecolor=fill, edgecolor=color, linewidth=1.6, zorder=2)
    axes.add_patch(band)
    axes.add_patch(Rectangle((0, 0), 5, 5, fill=False, edgecolor="gray"))

    # 行と列の途中を省略し，帯の中の要素に色を付ける
    for y, row in ((4.5, "1"), (2.5, "i"), (0.5, "n")):
        for x, node in ((0.5, "1"), (2.5, "j"), (4.5, "m")):
            selected = node == "j" if column else row == "i"
            axes.text(x, y, f"$z_{{{row}{node}}}$", ha="center", va="center",
                      color=color if selected else "0.35", fontsize=14)
        for gap in (1.5, 3.5):
            axes.text(gap, y, r"$\cdots$", ha="center", va="center")
            axes.text(y, gap, r"$\vdots$", ha="center", va="center")


def main():
    """勾配をデータごとに足す場合とノードごとに足す場合を並べる．"""
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Yu Gothic", "Meiryo", "Hiragino Sans"]
    plt.rcParams["font.size"] = 12
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 6.6))
    figure.subplots_adjust(wspace=0.02)
    blue, orange = "#12629d", "#a34707"

    # 順伝播で損失に影響する経路
    draw_matrix(left, True, blue, "#dcefff")
    draw_matrix(right, False, orange, "#ffead6")
    left.text(2, 7, r"重み $w_{jr}$ とバイアス $b_j$", ha="center", fontsize=15, color=blue)
    right.text(2, 7, r"入力 $x_{ir}$", ha="center", fontsize=15, color=orange)
    left.text(2, 6.25, "第 $j$ 列を通って損失に影響する", ha="center")
    right.text(2, 6.25, "第 $i$ 行を通って損失に影響する", ha="center")

    # 同じ位置の勾配を使って，各経路からの寄与を足す
    figure.text(0.51, 0.292, r"逆伝播で使う勾配  $d_{ij}=\partial E / \partial z_{ij}$", ha="center")
    left.text(2, -1.6, "データ $i$ について足す", ha="center", color=blue)
    right.text(2, -1.6, "ノード $j$ について足す", ha="center", color=orange)
    left.text(2, -2.7, r"$\frac{\partial E}{\partial w_{jr}}=\sum_{i=1}^n d_{ij}x_{ir}"
              r"\quad \frac{\partial E}{\partial b_j}=\sum_{i=1}^n d_{ij}$",
              ha="center", va="center", fontsize=15)
    right.text(2, -2.7, r"$\frac{\partial E}{\partial x_{ir}}=\sum_{j=1}^m d_{ij}w_{jr}$",
               ha="center", va="center", fontsize=15)
    save(figure, "training-gradients.png")


# スクリプトを直接実行したときだけ図を作る
if __name__ == "__main__":
    # 全結合層の逆伝播を図にする
    main()
