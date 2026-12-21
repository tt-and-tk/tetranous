"""docs/concepts/activation-function.mdの図を描き，このスクリプトと同じディレクトリにPNGで書き出す．"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIRECTORY = Path(__file__).resolve().parent

# XORの4点の入力と，XORの値
XOR_INPUTS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_OUTPUTS = np.array([0, 1, 1, 0])


def relu(x):
    """ReLUの値を返す．"""
    return np.maximum(x, 0.0)


def sigmoid(x):
    """シグモイド関数の値を返す．"""
    return 1.0 / (1.0 + np.exp(-x))


def save(figure, name):
    """図をactivation-function-<name>.pngとして書き出して閉じる．"""
    figure.savefig(OUTPUT_DIRECTORY / f"activation-function-{name}.png", dpi=100, bbox_inches="tight")
    plt.close(figure)


def draw_function(name, title, function, y_limits):
    """1変数の関数のグラフを描いて書き出す．"""
    x = np.linspace(-6.0, 6.0, 601)
    figure, axes = plt.subplots(figsize=(4.0, 3.0))
    axes.plot(x, function(x), color="tab:blue")
    axes.axhline(0.0, color="gray", linewidth=0.8)
    axes.axvline(0.0, color="gray", linewidth=0.8)
    axes.set_xlim(-6.0, 6.0)
    axes.set_ylim(*y_limits)
    axes.set_xlabel("$x$")
    axes.set_title(title)
    axes.grid(True, linewidth=0.3)
    save(figure, name)


def draw_points(axes, points):
    """XORの値が0の点を丸で，1の点を三角で描く．"""
    for output, marker, color in ((0, "o", "tab:blue"), (1, "^", "tab:orange")):
        selected = points[XOR_OUTPUTS == output]
        axes.scatter(selected[:, 0], selected[:, 1], marker=marker, s=120, color=color, label=f"XOR = {output}", zorder=3)
    axes.legend(loc="upper left")
    axes.set_aspect("equal")
    axes.grid(True, linewidth=0.3)


def draw_xor_input():
    """XORの4点を，入力の平面に描いて書き出す．"""
    figure, axes = plt.subplots(figsize=(4.0, 4.0))
    draw_points(axes, XOR_INPUTS)
    axes.set_xlim(-0.5, 1.5)
    axes.set_ylim(-0.5, 1.5)
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.set_title("Input")
    save(figure, "xor-input")


def draw_xor_hidden():
    """XORの4点を中間の層で写した点と，それを分ける直線を描いて書き出す．"""
    sums = XOR_INPUTS[:, 0] + XOR_INPUTS[:, 1]
    hidden = np.stack([relu(sums), relu(sums - 1.0)], axis=1)
    figure, axes = plt.subplots(figsize=(4.0, 4.0))
    draw_points(axes, hidden)

    # 出力 h1 - 2 h2 が1/2になる直線
    h1 = np.linspace(-0.5, 2.5, 2)
    axes.plot(h1, (h1 - 0.5) / 2.0, color="tab:green", linestyle="--", label="$h_1 - 2 h_2 = 1/2$")
    axes.legend(loc="upper left")

    axes.set_xlim(-0.5, 2.5)
    axes.set_ylim(-0.5, 1.5)
    axes.set_xlabel("$h_1$")
    axes.set_ylabel("$h_2$")
    axes.set_title("Hidden layer")
    save(figure, "xor-hidden")


def main():
    """すべての図を描いて書き出す．"""
    draw_function("identity", "$f(x) = x$", lambda x: x, (-6.0, 6.0))
    draw_function("sigmoid", r"$\sigma(x)$", sigmoid, (-0.2, 1.2))
    draw_function("tanh", r"$\tanh(x)$", np.tanh, (-1.2, 1.2))
    draw_function("relu", r"$\mathrm{ReLU}(x)$", relu, (-1.0, 6.0))
    draw_xor_input()
    draw_xor_hidden()


if __name__ == "__main__":
    main()
