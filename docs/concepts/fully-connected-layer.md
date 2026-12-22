# 全結合層

## ノード

ノードは，全結合層の1つの出力の値を計算する単位である．ノードは， $k$ 個の入力の値 $x_1, \dots, x_k$ を受け取り，次の式で1つの値 $y$ を出力する．  

```math
y = f \left( \sum_{j=1}^{k} w_j x_j + b \right)
```

$w_1, \dots, w_k$ を重み， $b$ をバイアスと呼ぶ． $f$ は活性化関数である([活性化関数](activation-function.md)を参照)．ノードは，入力の値に重みを掛けて足し合わせ(重み付き和)，バイアスを足し，活性化関数を施す．  

![1つのノードの計算．入力に重みを掛けた和にバイアスを足し，活性化関数を施す](figures/fully-connected-layer-node.png)

重みとバイアスは，次の役割を持つ．  

- 重み $w_j$ は，入力の値 $x_j$ が出力にどう影響するかを決める．絶対値が大きいほど， $x_j$ の変化が重み付き和を大きく変える．正の重みでは $x_j$ が増えると重み付き和が増え，負の重みでは減る  
- バイアス $b$ は，入力の値によらずに足す値で，活性化関数に渡す値を一定の量だけずらす．活性化関数に渡す値は，重み付き和が $-b$ より大きいときに正になる  

バイアスが無いと，入力の値がすべて0のとき，重みの値によらず出力は $f(0)$ になる．バイアスがあれば，このときの出力 $f(b)$ も変えられる．  

## 全結合層の計算

全結合層は， $m$ 個のノードを並べたものである．すべてのノードが，すべての入力の値を受け取る．  

![全結合層．すべての入力から，すべてのノードへ矢印が伸びる](figures/fully-connected-layer-layer.png)

重みとバイアスはノードごとに違い，活性化関数はすべてのノードで同じである． $i$ 番目のノードが $j$ 番目の入力の値に掛ける重みを $w_{ij}$ ， $i$ 番目のノードのバイアスを $b_i$ とすると， $i$ 番目のノードの出力 $y_i$ は次の式になる．  

```math
y_i = f \left( \sum_{j=1}^{k} w_{ij} x_j + b_i \right) \quad (i = 1, \dots, m)
```

$w_{ij}$ を $i$ 行 $j$ 列に並べた行列を $W$ とし，入力・バイアス・出力を縦ベクトル $\boldsymbol{x}, \boldsymbol{b}, \boldsymbol{y}$ で表すと， $m$ 個の式は次の1つの式にまとまる． $f$ は，ベクトルの要素ごとに施す．  

```math
\boldsymbol{y} = f(W \boldsymbol{x} + \boldsymbol{b})
```

$W$ の $i$ 行目は， $i$ 番目のノードの重みである．それぞれの形状は，次の表のとおりである．  

| 記号 | 意味 | 形状 |
|:-:|:-|:-|
| $\boldsymbol{x}$ | 入力 | 要素が $k$ 個の縦ベクトル |
| $W$ | 重み | $m$ 行 $k$ 列の行列 |
| $\boldsymbol{b}$ | バイアス | 要素が $m$ 個の縦ベクトル |
| $\boldsymbol{y}$ | 出力 | 要素が $m$ 個の縦ベクトル |

活性化関数を施さない全結合層の扱いは，[恒等関数](activation-function.md#恒等関数)の節を参照．  

このライブラリでは，[`FullyConnectedLayer`](../../lib/src/main/java/tetranous/nn/FullyConnectedLayer.java)が全結合層を表す．  

## ミニバッチの計算

ミニバッチは，まとめて計算する複数の入力の組である． $n$ 件の入力 $\boldsymbol{x}^{(1)}, \dots, \boldsymbol{x}^{(n)}$ に対する出力 $\boldsymbol{y}^{(1)}, \dots, \boldsymbol{y}^{(n)}$ は，1つの行列の式で計算できる．  

1件の入力の式 $\boldsymbol{y} = f(W \boldsymbol{x} + \boldsymbol{b})$ の両辺を転置する． $f$ は要素ごとに施すので，転置してから施しても結果は同じである．積の転置は $(W \boldsymbol{x})^\top = \boldsymbol{x}^\top W^\top$ なので，次の式になる．  

```math
\boldsymbol{y}^\top = f(\boldsymbol{x}^\top W^\top + \boldsymbol{b}^\top)
```

この式では，1件の入力と1件の出力が，どちらも横ベクトルである． $n$ 件の入力と出力を，それぞれ行に並べて行列 $X$ と $Y$ にする．バイアスは，同じ $\boldsymbol{b}^\top$ を $n$ 行に並べて行列 $B$ にする．  

```math
X = \begin{pmatrix} (\boldsymbol{x}^{(1)})^\top \\ \vdots \\ (\boldsymbol{x}^{(n)})^\top \end{pmatrix}, \quad
Y = \begin{pmatrix} (\boldsymbol{y}^{(1)})^\top \\ \vdots \\ (\boldsymbol{y}^{(n)})^\top \end{pmatrix}, \quad
B = \begin{pmatrix} \boldsymbol{b}^\top \\ \vdots \\ \boldsymbol{b}^\top \end{pmatrix}
```

行列積 $X W^\top$ の各行は， $X$ の同じ行と $W^\top$ の積である．そのため， $n$ 件の式は次の1つの式にまとまる．  

```math
Y = f(X W^\top + B)
```

$X$ は $n$ 行 $k$ 列， $W^\top$ は $k$ 行 $m$ 列， $B$ と $Y$ は $n$ 行 $m$ 列である．  

## 計算の例

2つの入力の値 $x_1, x_2$ から，ANDとORを1つの全結合層で計算する．ANDは，2つの入力の値がどちらも1のときだけ1を返す．ORは，少なくとも一方が1のとき1を返す．  

1番目のノードでANDを，2番目のノードでORを計算する．活性化関数はシグモイド関数 $\sigma$ とし，重みとバイアスは次の値にする．  

```math
W = \begin{pmatrix} 20 & 20 \\ 20 & 20 \end{pmatrix}, \quad \boldsymbol{b} = \begin{pmatrix} -30 \\ -10 \end{pmatrix}
```

2つのノードの出力は，次の式になる．  

```math
y_1 = \sigma(20 x_1 + 20 x_2 - 30), \quad y_2 = \sigma(20 x_1 + 20 x_2 - 10)
```

4件の入力をミニバッチにまとめると，活性化関数を施す前の値は次のようになる．  

```math
X W^\top + B =
\begin{pmatrix} 0 & 0 \\ 0 & 1 \\ 1 & 0 \\ 1 & 1 \end{pmatrix}
\begin{pmatrix} 20 & 20 \\ 20 & 20 \end{pmatrix} +
\begin{pmatrix} -30 & -10 \\ -30 & -10 \\ -30 & -10 \\ -30 & -10 \end{pmatrix} =
\begin{pmatrix} -30 & -10 \\ -10 & 10 \\ -10 & 10 \\ 10 & 30 \end{pmatrix}
```

この値にシグモイド関数を施した出力は，次の表のとおりである．表の $y_1$ と $y_2$ は，小数第5位までに丸めた値である．  

| $x_1$ | $x_2$ | $y_1$ | AND | $y_2$ | OR |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | 0 | 0.00000 | 0 | 0.00005 | 0 |
| 0 | 1 | 0.00005 | 0 | 0.99995 | 1 |
| 1 | 0 | 0.00005 | 0 | 0.99995 | 1 |
| 1 | 1 | 0.99995 | 1 | 1.00000 | 1 |

シグモイド関数の値は0にも1にもならないが，出力はANDとORの値に近い．2つのノードの重みは同じで，バイアスだけが違う．重み付き和 $20 x_1 + 20 x_2$ が30を超えるのは入力の値が両方とも1のときだけで，10を超えるのは少なくとも一方が1のときである．  
