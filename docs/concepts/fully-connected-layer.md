# 全結合層

全結合層は，すべての入力とすべての出力がつながった層である．入力に重みを掛けて足し合わせ，バイアスを加え，活性化関数を施した値を出力する．  

## ノード

ノードは，全結合層の出力のうち1つを計算する単位である．1件の入力に含まれる値の個数を $k$ とする．ノードは，この $k$ 個の値 $x_1, \dots, x_k$ を受け取り，次の式で1つの値 $y$ を出力する．  

```math
y = f \left( \sum_{j=1}^{k} w_j x_j + b \right)
```

$w_1, \dots, w_k$ を重み， $b$ をバイアスと呼ぶ． $f$ は活性化関数である([活性化関数](activation-function.md)を参照)．以下では， $x_1, \dots, x_k$ の1つ1つも入力と呼ぶ．ノードは，入力に重みを掛けて足し合わせ(重み付き和)，バイアスを足し，活性化関数を施す．  

![1つのノードの計算．入力に重みを掛けた和にバイアスを足し，活性化関数を施す](figures/fully-connected-layer-node.png)

重みとバイアスは，次の役割を持つ．  

- 重み $w_j$ は，入力 $x_j$ が出力にどう影響するかを決める．絶対値が大きいほど， $x_j$ の変化が重み付き和を大きく変える．正の重みでは $x_j$ が増えると重み付き和が増え，負の重みでは減る  
- バイアス $b$ は，入力によらずに足す値で，活性化関数に渡す値を一定の量だけずらす．活性化関数に渡す値は，重み付き和が $-b$ より大きいときに正になる  

バイアスが無いと，入力がすべて0のとき，重みによらず出力は $f(0)$ になる．バイアスがあれば，このときの出力 $f(b)$ も変えられる．  

## 全結合層の計算

1件の出力に含まれる値の個数を $m$ とする．全結合層は， $m$ 個のノードを並べた層である．すべてのノードが，すべての入力を受け取る．  

![全結合層．すべての入力から，すべてのノードへ矢印が伸びる](figures/fully-connected-layer-layer.png)

重みとバイアスは，ノードごとに持つ．活性化関数は，すべてのノードで同じである． $i$ 番目のノードが $j$ 番目の入力に掛ける重みを $w_{ij}$ ， $i$ 番目のノードのバイアスを $b_i$ とすると， $i$ 番目のノードの出力 $y_i$ は次の式になる．  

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

活性化関数を施さない全結合層は，活性化関数を恒等関数とした全結合層である．理由は，[恒等関数](activation-function.md#恒等関数)の節を参照．  

このライブラリでは，[`FullyConnectedLayer`](../../lib/src/main/java/tetranous/nn/FullyConnectedLayer.java)が全結合層を表す．  

## ミニバッチの計算

ミニバッチは，まとめて計算する入力の組である．ミニバッチに含まれる入力の件数を $n$ とする． $n$ 件の入力 $\boldsymbol{x}^{(1)}, \dots, \boldsymbol{x}^{(n)}$ に対する出力 $\boldsymbol{y}^{(1)}, \dots, \boldsymbol{y}^{(n)}$ は，1つの行列の式で計算できる．  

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
