"""解説の図をPNGで書き出す関数と，書き出すディレクトリ．"""

from pathlib import Path

import matplotlib.pyplot as plt

# 図を書き出すディレクトリ
OUTPUT_DIRECTORY = Path(__file__).resolve().parent.parent / "figures"


def save(figure, file_name):
    """図を，指定したファイル名のPNGとして書き出して閉じる．"""
    figure.savefig(OUTPUT_DIRECTORY / file_name, dpi=100, bbox_inches="tight")
    plt.close(figure)
