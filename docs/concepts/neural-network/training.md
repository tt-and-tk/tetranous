# ニューラルネットワークの学習

データを使って予測値が正解に近づくように[重みとバイアス](overview.md#重みとバイアス)を調整することを学習と呼ぶ．重みとバイアスをまとめてパラメータと呼ぶ．  

## 学習の流れ

[パラメータの初期値](weight-initialization.md)を決めた後，次の計算を繰り返す．  

1. 入力と現在のパラメータを使い，先頭の層から順に予測値を求める(順伝播)．  
1. 予測値と正解から，[損失関数](loss-function.md)で予測の外れ具合を求める．  
1. 損失を求めた計算を逆にたどり，各パラメータについての損失の勾配を求める(逆伝播)．  
1. [最適化手法](optimizer.md)で，現在のパラメータと勾配から次のパラメータを求める．  

繰り返しに使うデータの分け方と，学習の結果の確かめ方は[学習の進め方](../../practices/model-training.md)で説明する．  

## ミニバッチを使った学習

[多層パーセプトロン](dense-network.md#ミニバッチの計算)では，ミニバッチの各データに同じ重みとバイアスを使う．順伝播ではデータごとに予測値を求め，逆伝播では各データから得た勾配を足し合わせる．  

この節では，要素ごとに施す[活性化関数](activation-function.md)を使う層で式を導く．softmaxは要素ごとに施す関数ではないので，出力層にsoftmaxを使う場合は[補足](#補足-softmaxを使う出力層)で説明する．  

### 順伝播で予測値を求める

[全結合層](dense-layer.md#ミニバッチの計算)の入力の数を $k$ ，ノードの数を $m$ ，ミニバッチのデータの数を $n$ とする．各データの入力を行に並べると，層の計算に使うテンソルの形状は次のようになる．  

| 記号 | 意味 | 形状 |
|:-:|:-|:-:|
| $X$ | 層の入力 | $(n, k)$ |
| $W$ | 各ノードの重みを行に並べたもの | $(m, k)$ |
| $\boldsymbol{b}$ | 各ノードのバイアス | $(m)$ |
| $B$ | 同じバイアスを $n$ 行に並べたもの | $(n, m)$ |
| $Z$ | 重み付き和にバイアスを足した値 | $(n, m)$ |
| $Y$ | 層の出力 | $(n, m)$ |

入力と重みの転置の行列積を求め，各行にバイアスを足す．その結果に活性化関数 $f$ を要素ごとに施す．  

```math
Z = XW^\top + B, \qquad Y = f(Z)
```

行列の要素は小文字で表す．データの番号を $i$ ，ノードの番号を $j$ ，入力の番号を $r$ とする．ノード $j$ がデータ $i$ の入力 $x_{ir}$ に掛ける重みは $w_{jr}$ である．  

$XW^\top$ の第 $i$ 行第 $j$ 列の要素は， $X$ の第 $i$ 行と $W$ の第 $j$ 行の内積である．これにノード $j$ のバイアス $b_j$ を足した値が $z_{ij}$ である．  

```math
z_{ij} = \sum_{r=1}^{k} x_{ir} w_{jr} + b_j, \qquad y_{ij} = f(z_{ij})
```

各層の出力 $Y$ を次の層の入力 $X$ として，同じ計算を繰り返す．最後の層(出力層)の出力がミニバッチ全体の予測値である．  

### 予測値と正解から損失を求める

出力層の予測値 $Y$ と同じ順に正解を並べたテンソルを $T$ とする．[損失関数](loss-function.md) $L$ に $Y$ と $T$ を渡すと，ミニバッチ全体の損失が1つの値 $E$ として得られる．  

```math
E = L(Y, T)
```

### 逆伝播で各層の勾配を求める

損失 $E$ から順伝播の計算を逆にたどり，出力層から順に各層の[勾配](../math/partial-derivative.md#勾配)を求めることを逆伝播と呼ぶ．  

逆伝播の目的は，各層のパラメータの更新に使う次の2つの勾配を求めることである．  

```math
\frac{\partial E}{\partial W}, \qquad
\frac{\partial E}{\partial \boldsymbol{b}}
```

左は各重みについての損失の偏微分係数を $W$ と同じ形に並べた行列である．右は各バイアスについての損失の偏微分係数を $\boldsymbol{b}$ と同じ順に並べたベクトルである．[勾配降下法](optimizer.md#勾配降下法)では，それぞれの偏微分係数の符号と大きさから，対応するパラメータをどちらにどれだけ動かすかを決める．  

#### 1つの重みについての偏微分を連鎖律で分ける

重みについての勾配のうち，第 $j$ 行第 $r$ 列の要素 $\frac{\partial E}{\partial w_{jr}}$ を求める．重み $w_{jr}$ はすべてのデータで使う．したがって， $w_{jr}$ を変えると， $Z$ の第 $j$ 列のすべての要素が変わりうる．  

データ $i$ では， $w_{jr}$ を使って $z_{ij}$ を求める．活性化関数は要素ごとに施すので， $z_{ij}$ が損失に影響する経路は同じ位置の出力 $y_{ij}$ を通る．  

```math
w_{jr} \longrightarrow z_{ij} \longrightarrow y_{ij} \longrightarrow E
```

以下では，経路上の各関数が微分できる点で式を導く．[ReLU](activation-function.md#relu)は原点で微分できないため，このライブラリの逆伝播では原点での傾きを0として計算する．  

[連鎖律](../math/automatic-differentiation.md#計算を逆にたどる)により，経路を逆にたどって各区間の微分係数を掛け合わせ，データごとに得た積を足す．  

```math
\frac{\partial E}{\partial w_{jr}}
= \sum_{i=1}^{n}
\frac{\partial E}{\partial y_{ij}}
\frac{\partial y_{ij}}{\partial z_{ij}}
\frac{\partial z_{ij}}{\partial w_{jr}}
```

まず左の2つの因子を掛けて， $z_{ij}$ についての損失の偏微分係数を求める．次に残りの因子を順伝播の式から求める．  

#### 活性化関数を施す前の値についての勾配

1つ目の因子 $\frac{\partial E}{\partial y_{ij}}$ は，層の出力についての勾配 $\frac{\partial E}{\partial Y}$ の第 $i$ 行第 $j$ 列の要素である．  

出力層では $Y$ がそのまま損失関数の第1引数になる．正解 $T$ を固定して第1引数について求めた勾配を $L'(Y,T)$ と書くと， $E = L(Y,T)$ から次の式が得られる．  

```math
\frac{\partial E}{\partial Y} = L'(Y,T), \qquad
\frac{\partial E}{\partial y_{ij}} = \left(L'(Y,T)\right)_{ij}
```

[隠れ層](#隠れ層の重みについての勾配)では，次の層から伝わる勾配を使う．  

2つ目の因子は， $y_{ij} = f(z_{ij})$ を微分すると求まる．  

```math
\frac{\partial y_{ij}}{\partial z_{ij}} = f'(z_{ij})
```

この2つの因子の積を $d_{ij}$ とする．  

```math
d_{ij} = \frac{\partial E}{\partial z_{ij}}
= \frac{\partial E}{\partial y_{ij}} \frac{\partial y_{ij}}{\partial z_{ij}}
= \frac{\partial E}{\partial y_{ij}} f'(z_{ij})
```

$d_{ij}$ を $Z$ と同じ形状 $(n, m)$ に並べた行列が，活性化関数を施す前の値についての勾配 $D$ である． $\odot$ は同じ位置の要素どうしの掛け算を表す．  

```math
D = \frac{\partial E}{\partial Z} = \frac{\partial E}{\partial Y} \odot f'(Z)
```

#### 重みとバイアスについての勾配

3つ目の因子を求めるために，順伝播で $z_{ij}$ を求めた式を $w_{jr}$ で偏微分する． $w_{jr}$ を含む項は $x_{ir} w_{jr}$ だけである．  

```math
\frac{\partial z_{ij}}{\partial w_{jr}}
= \frac{\partial}{\partial w_{jr}} (x_{ir} w_{jr})
= x_{ir}
```

重みについての偏微分の式に，最初の2つの因子の積 $d_{ij}$ と3つ目の因子 $x_{ir}$ を代入する．  

```math
\begin{aligned}
\frac{\partial E}{\partial w_{jr}}
&= \sum_{i=1}^{n} \frac{\partial E}{\partial z_{ij}} \frac{\partial z_{ij}}{\partial w_{jr}} \\
&= \sum_{i=1}^{n} d_{ij} x_{ir}
\end{aligned}
```

右辺は $D$ の第 $j$ 列と $X$ の第 $r$ 列の内積である．この内積が行列積 $D^\top X$ の第 $j$ 行第 $r$ 列の要素になる．  

```math
\frac{\partial E}{\partial W} = D^\top X
```

バイアス $b_j$ も $Z$ の第 $j$ 列の各要素に使うので，最初の2つの因子の積は同じ $d_{ij}$ になる．3つ目の因子は $z_{ij}$ を $b_j$ で偏微分した値である． $z_{ij}$ には $b_j$ をそのまま足すので，この値は1になる．  

```math
\frac{\partial E}{\partial b_j}
= \sum_{i=1}^{n} \frac{\partial E}{\partial z_{ij}} \frac{\partial z_{ij}}{\partial b_j}
= \sum_{i=1}^{n} d_{ij}
```

すべての要素が1の長さ $n$ の縦ベクトルを $\boldsymbol{1}$ とする．右辺は $D$ の第 $j$ 列と $\boldsymbol{1}$ の内積なので，各列の合計は次の行列積で求められる．  

```math
\frac{\partial E}{\partial \boldsymbol{b}} = D^\top \boldsymbol{1}
```

#### 出力層の重みについての勾配

重みについての勾配に $D$ の式を代入する．出力層では $\frac{\partial E}{\partial Y}$ を $L'(Y,T)$ で置き換えられる．  

```math
\begin{aligned}
\frac{\partial E}{\partial W}
 &= D^\top X \\
 &= \left(\frac{\partial E}{\partial Y} \odot f'(Z)\right)^\top X \\
 &= \left(L'(Y,T) \odot f'(Z)\right)^\top X
\end{aligned}
```

さらに順伝播の式を代入すると，入力 $X$ ，重み $W$ ，バイアスを並べた行列 $B$ ，正解 $T$ から勾配を求める式になる．  

```math
\frac{\partial E}{\partial W}
= \left(
L'\left(f(XW^\top+B),T\right)
\odot f'(XW^\top+B)
\right)^\top X
```

#### 隠れ層の重みについての勾配

隠れ層の出力 $Y$ は，その後のすべての層を通ってから損失関数に渡る．したがって，隠れ層の出力についての損失の勾配 $\frac{\partial E}{\partial Y}$ を求めるには，損失関数に加えて，後に続く各層で出力がどう変わるかも考える必要がある．  

隠れ層の出力は次の層の入力でもある．例えば，次の図では，出力層の入力についての勾配がそのまま隠れ層の出力についての勾配になる．  

```mermaid
flowchart LR
    X[入力] --> H[隠れ層] --> Y[出力層] --> L[損失関数]
    L -. 予測値についての勾配 .-> Y
    Y -. 出力層の入力についての勾配 .-> H
```

今考えている隠れ層と区別するため，次の層の記号には右上に $+$ を付ける．次の層の入力 $X^+$ は $Y$ と同じなので，求めたい勾配は次のように書ける．  

```math
\frac{\partial E}{\partial Y} = \frac{\partial E}{\partial X^+}
```

隠れ層のノード $j$ の出力 $y_{ij}$ は，次の層の $j$ 番目の入力 $x_{ij}^+$ になる．データ $i$ について，次の層の $m^+$ 個のノードがすべてこの入力を使う．  

重みとバイアスについては， $Z$ の第 $j$ 列に沿ってデータごとの結果を足した．入力 $x_{ij}^+$ については， $Z^+$ の第 $i$ 行に沿ってノードごとの結果を足す．次の層のノードの番号を $s$ とすると， $z_{is}^+$ のうち $x_{ij}^+$ を含む項は $x_{ij}^+ w_{sj}^+$ だけである．  

```math
\begin{aligned}
\frac{\partial E}{\partial x_{ij}^+}
&= \sum_{s=1}^{m^+} \frac{\partial E}{\partial z_{is}^+} \frac{\partial z_{is}^+}{\partial x_{ij}^+} \\
&= \sum_{s=1}^{m^+} d_{is}^+ w_{sj}^+
\end{aligned}
```

右辺は $D^+$ の第 $i$ 行と $W^+$ の第 $j$ 列の内積である．この内積が行列積 $D^+ W^+$ の第 $i$ 行第 $j$ 列の要素になる．  

```math
\frac{\partial E}{\partial Y} = \frac{\partial E}{\partial X^+} = D^+ W^+
```

出力層から順に逆伝播してきたので， $D^+$ には次の層より後の計算の影響も含まれている．行列積 $D^+ W^+$ を隠れ層の重みについての勾配の式に代入する．  

```math
\begin{aligned}
\frac{\partial E}{\partial W}
 &= D^\top X \\
 &= \left(\frac{\partial E}{\partial Y} \odot f'(Z)\right)^\top X \\
 &= \left((D^+ W^+) \odot f'(Z)\right)^\top X
\end{aligned}
```

同じ $D$ を使ってバイアスについての勾配も求める．先頭の層まで繰り返せば，全層のパラメータを更新できる．先頭の層に与えたデータを固定して学習する場合は，そのデータについての勾配は必要ない．  

#### 補足 softmaxを使う出力層

[softmax](activation-function.md#softmax)では，1つの $z_{ij}$ が $Y$ の第 $i$ 行のすべての出力に影響する．そのため， $d_{ij}$ は同じ位置の出力 $y_{ij}$ だけからは求められず，第 $i$ 行のすべての出力を通る経路を足して求める．足し合わせるノードの番号を $s$ とする．  

```math
d_{ij} = \frac{\partial E}{\partial z_{ij}}
= \sum_{s=1}^{m} \frac{\partial E}{\partial y_{is}} \frac{\partial y_{is}}{\partial z_{ij}}
```

損失関数に交差エントロピーを使うと， $D$ は次の簡単な式になる．導出は[softmaxと組み合わせたときの勾配](loss-function.md#softmaxと組み合わせたときの勾配)で説明する．  

```math
D = \frac{1}{n} (Y - T)
```

softmaxを使うことで変わるのは $D$ の求め方だけである． $Z$ を求める計算は同じなので，この $D$ を使えば，重みとバイアスについての勾配も，隠れ層へ伝える勾配も，ここまでと同じ式で求められる．  

```math
\frac{\partial E}{\partial W} = D^\top X, \qquad
\frac{\partial E}{\partial \boldsymbol{b}} = D^\top \boldsymbol{1}, \qquad
\frac{\partial E}{\partial X} = D W
```

3つ目の式は，出力層の入力 $X$ についての勾配である． $X$ は直前の隠れ層の出力なので，この勾配は，隠れ層から見た $\frac{\partial E}{\partial X^+} = D^+ W^+$ に当たる．  

### パラメータを更新してもう一度予測する

[勾配降下法](optimizer.md#勾配降下法)の学習率を $\eta$ とする．各層の重みとバイアスから，対応する勾配に学習率を掛けた値を要素ごとに引く．  

```math
W' = W - \eta \frac{\partial E}{\partial W}, \qquad
\boldsymbol{b}' = \boldsymbol{b} - \eta \frac{\partial E}{\partial \boldsymbol{b}}
```

すべての層で更新前のパラメータから求めた勾配を使う．更新後の予測値を求めるには，各層で新しい重み $W'$ とバイアス $\boldsymbol{b}'$ を使い，先頭の層から順伝播をやり直す．  

## このライブラリでの学習

ここでは，ミニバッチの損失をもとに，多層パーセプトロンの全層のパラメータをまとめて1回更新する手順を説明する．  

多層パーセプトロンからパラメータの一覧を取得すると，先頭の層から重み，バイアスの順にテンソルが並んでいる．この一覧を使って[自動微分](../math/automatic-differentiation.md)で損失の勾配を求めると，パラメータと同じ順に勾配が得られる．  

勾配降下法では，パラメータの一覧と勾配の一覧の同じ位置にあるテンソルを組にして更新後の値を求める．更新後の値を元の多層パーセプトロンに設定すると，各パラメータが次の逆伝播で勾配を求める独立変数になる．  
