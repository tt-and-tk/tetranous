"""README.mdの損失と正解率の推移のグラフを描き，同じディレクトリにPNGで書き出す．"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# グラフを書き出すファイル
OUTPUT_FILE = Path(__file__).resolve().parent / "training-curve.png"

# 学習のプログラムが表示した値．学習前をエポック0とし，訓練データの損失は無いのでNoneにする
# (エポック，訓練データの損失，テストデータの損失，テストデータの正解率(%))
RECORDS = (
    (0, None, 2.449743, 12.12),
    (1, 0.271640, 0.147327, 95.16),
    (2, 0.115865, 0.097700, 97.12),
    (3, 0.082253, 0.093131, 96.95),
    (4, 0.064874, 0.076328, 97.65),
    (5, 0.051902, 0.076733, 97.72),
    (6, 0.043743, 0.070053, 97.78),
    (7, 0.034884, 0.072377, 97.70),
    (8, 0.029525, 0.067424, 98.00),
    (9, 0.024326, 0.066634, 97.98),
    (10, 0.019826, 0.070079, 98.07),
)


def main():
    """左に損失，右に正解率の折れ線グラフを描いて書き出す．"""
    # 2つのグラフの枠を左右に並べ，値を項目ごとに分けて，データごとの線の書式を決める
    figure, (loss_axes, accuracy_axes) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    epochs, training_losses, test_losses, accuracies = zip(*RECORDS)
    training_style = {"color": "tab:blue", "marker": "o", "linestyle": "-"}
    test_style = {"color": "tab:orange", "marker": "s", "linestyle": "--"}

    # 訓練データの損失は，値がある1エポック以降だけを描く
    loss_axes.plot(epochs[1:], training_losses[1:], label="training data", **training_style)
    loss_axes.plot(epochs, test_losses, label="test data", **test_style)
    loss_axes.set_title("loss")
    loss_axes.set_xlabel("epoch (0: before training)")
    loss_axes.set_ylabel("loss (log scale)")
    loss_axes.set_xticks(epochs)
    loss_axes.legend(loc="upper right", fontsize=9)

    # 学習前の損失が大きく離れていても終盤の差が読めるように，縦軸を対数目盛にする
    loss_axes.set_yscale("log")
    loss_axes.set_yticks((0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0))
    loss_axes.yaxis.set_major_formatter(ScalarFormatter())
    loss_axes.minorticks_off()

    # 学習前の正解率は大きく離れているので，1エポック以降だけを縦軸の範囲を絞って描く
    accuracy_axes.plot(epochs[1:], accuracies[1:], label="test data", **test_style)
    accuracy_axes.set_title("accuracy")
    accuracy_axes.set_xlabel("epoch")
    accuracy_axes.set_ylabel("accuracy (%)")
    accuracy_axes.set_xticks(epochs[1:])
    accuracy_axes.set_ylim(94.0, 99.0)
    accuracy_axes.legend(loc="lower right", fontsize=9)

    # 目盛りの線を付けて書き出す
    for axes in (loss_axes, accuracy_axes):
        axes.grid(True, linewidth=0.3)
    figure.tight_layout()
    figure.savefig(OUTPUT_FILE, dpi=100, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
