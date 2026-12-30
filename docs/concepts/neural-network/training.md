# ニューラルネットワークの学習

データを使って予測値が正解に近づくように[重みとバイアス](overview.md#重みとバイアス)を調整することを学習と呼ぶ．重みとバイアスをまとめてパラメータと呼ぶ．  

## 学習の流れ

[パラメータの初期値](weight-initialization.md)を決めた後，次の計算を繰り返す．  

1. 入力と現在のパラメータを使い，先頭の層から順に予測値を求める(順伝播)．  
1. 予測値と正解から，[損失関数](loss-function.md)で予測の外れ具合を求める．  
1. 損失を求めた計算を逆にたどり，各パラメータについての損失の勾配を求める(逆伝播)．  
1. [最適化手法](optimizer.md)で，現在のパラメータと勾配から次のパラメータを求める．  

## ノードの学習

[全結合層のノード](dense-layer.md#ノード)が入力 $x$ から予測値 $y$ を求めるとする．入力に掛ける重みを $w$ ，バイアスを $b$ ，正解を $t$ とする．  

### 予測値と損失を求める

活性化関数に[恒等関数](activation-function.md#恒等関数)を使うと，重み付き和にバイアスを足した値がそのまま予測値になる．この入力に対する損失 $E$ に[平均二乗誤差](loss-function.md#平均二乗誤差)を使う．ここではデータが1件で出力も1つなので，平均二乗誤差は予測値と正解の差の2乗に等しい．  

```math
y = wx + b, \qquad E = (y - t)^2
```

### 勾配を求める

予測値を求めてから，損失を計算した．逆伝播ではまず予測値について損失を微分する．  

```math
\frac{\partial E}{\partial y} = 2(y-t)
```

次に，重みとバイアスのそれぞれについて予測値を微分した結果を掛ける．計算を逆にたどって勾配を求める仕組みは[自動微分](../math/automatic-differentiation.md)を参照．  

```math
\begin{aligned}
\frac{\partial E}{\partial w} &= \frac{\partial E}{\partial y}\frac{\partial y}{\partial w} = 2(y-t)x \\
\frac{\partial E}{\partial b} &= \frac{\partial E}{\partial y}\frac{\partial y}{\partial b} = 2(y-t)
\end{aligned}
```

### パラメータを更新してもう一度予測する

[勾配降下法](optimizer.md#勾配降下法)の学習率を $\eta$ とする．更新後の重み $w'$ とバイアス $b'$ は，どちらも更新前の予測値 $y$ を使って求める．  

```math
\begin{aligned}
w' &= w - \eta \frac{\partial E}{\partial w} = w - 2\eta(y-t)x \\
b' &= b - \eta \frac{\partial E}{\partial b} = b - 2\eta(y-t)
\end{aligned}
```

同じ入力 $x$ に対する更新後の予測値 $y'$ と損失 $E'$ は次のようになる．  

```math
y' = w'x + b', \qquad E' = (y' - t)^2
```

予測値が変わると，正解との差も変わる．そこで，次の逆伝播では $y' - t$ を使って勾配を求め直す．  

## このライブラリでの学習

[XORの学習プログラム](../../../apps/src/main/java/tetranous/apps/XorTraining.java)は，[ミニバッチ](overview.md#ミニバッチ)全体の平均二乗誤差を求める．逆伝播で得られる勾配の一覧は，順伝播に使ったパラメータの一覧と同じ順に並ぶ．  

勾配降下法では，一覧の同じ位置にあるパラメータと勾配を組にして更新後の値を求める．各層に設定した新しい値が，次の逆伝播で勾配を求める独立変数になる．  
