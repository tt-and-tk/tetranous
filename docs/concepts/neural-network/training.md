# ニューラルネットワークの学習

ニューラルネットワークは，入力に重みを掛け，バイアスを加えて予測値を求める．同じ入力でも，重みやバイアスが変われば予測値は変わる．予測値が正解に近づくように，データを使って重みとバイアスを調整することを学習と呼ぶ．  

## 学習の流れ

[重みとバイアス](overview.md#重みとバイアス)をまとめてパラメータと呼ぶ．学習を始めるときに[パラメータの初期値](weight-initialization.md)を決める．次の4つの計算を1回行うと，パラメータが1回更新される．  

1. 入力と現在のパラメータを使い，先頭の層から順に予測値を求める(順伝播)．  
1. 予測値と正解から，[損失関数](loss-function.md)で予測の外れ具合を求める．  
1. 損失を求めた計算を逆にたどり，各パラメータについての損失の勾配を求める(逆伝播)．  
1. [最適化手法](optimizer.md)で，現在のパラメータと勾配から次のパラメータを求める．  

更新すると，予測値だけでなく勾配も変わりうる．そこで，次の更新では順伝播から計算し直す．  

## 1つのノードを使った例

[全結合層](dense-layer.md)のノードが1つだけあり，活性化関数は[恒等関数](activation-function.md#恒等関数)とする．入力 $x$ が2のときに正解 $t$ が5になるデータを1件使う．重み $w$ の初期値を1，バイアス $b$ の初期値を0とする．  

### 予測値と損失を求める

予測値を $y$ とし，損失 $E$ には[平均二乗誤差](loss-function.md#平均二乗誤差)を使う．データが1件で出力が1つなので，予測値と正解の差の2乗がそのまま損失になる．  

```math
y = wx + b = 1 \times 2 + 0 = 2, \qquad E = (y - t)^2 = (2 - 5)^2 = 9
```

### 勾配を求める

まず予測値について損失を微分する．次に，重みとバイアスのそれぞれについて予測値を微分した結果を掛ける．このように計算を逆にたどる仕組みは[自動微分](../math/automatic-differentiation.md)を参照．  

```math
\begin{aligned}
\frac{\partial E}{\partial y} &= 2(y-t) = -6 \\
\frac{\partial E}{\partial w} &= \frac{\partial E}{\partial y}\frac{\partial y}{\partial w} = -6 \times 2 = -12 \\
\frac{\partial E}{\partial b} &= \frac{\partial E}{\partial y}\frac{\partial y}{\partial b} = -6 \times 1 = -6
\end{aligned}
```

重みを少し増やすと，予測値は増やした量の2倍だけ増える．バイアスを増やすと，予測値は増やした量だけ増える．この違いが勾配の2つの成分に表れている．  

### パラメータを更新してもう一度予測する

[勾配降下法](optimizer.md#勾配降下法)で学習率を0.05とする．重みとバイアスのどちらにも，更新前の予測値から求めた勾配を使う．  

```math
\begin{aligned}
w &= 1 - 0.05 \times (-12) = 1.6 \\
b &= 0 - 0.05 \times (-6) = 0.3
\end{aligned}
```

同じ入力に対して，予測値は $1.6 \times 2 + 0.3 = 3.5$ になる．損失は $(3.5-5)^2 = 2.25$ に減る．次の逆伝播では，予測値についての損失の微分係数は $2(3.5-5)=-3$ になる．  

## このライブラリでの学習

[XORの学習](../../../apps/xor.md)では，4件のデータを1つの[ミニバッチ](overview.md#ミニバッチ)にまとめる．[学習プログラム](../../../apps/src/main/java/tetranous/apps/XorTraining.java)が1回の更新で行う計算は次のとおりである．  

```java
Tensor output = model.forward(inputs);
Tensor loss = lossFunction.apply(output, targets);
List<Tensor> parameters = model.getParameters();
List<Tensor> gradients = loss.backward(parameters);
model.setParameters(optimizer.update(parameters, gradients));
```

`loss`は4件の平均二乗誤差を持つスカラーである．`backward`には順伝播に使ったパラメータを渡す．返される一覧の各位置には，渡した一覧の同じ位置にあるパラメータについての勾配が入る．  

| 一覧の順 | パラメータ | パラメータと勾配の形状 |
|:-:|:-|:-|
| 1 | 隠れ層の重み | `(4, 2)` |
| 2 | 隠れ層のバイアス | `(4)` |
| 3 | 出力層の重み | `(1, 4)` |
| 4 | 出力層のバイアス | `(1)` |

`update`は2つの一覧の同じ位置どうしを組にして，更新後の値を求める．`setParameters`でその値を各層に設定すると，次の順伝播では新しい値が独立変数になる．次の逆伝播で勾配を求めるのは，この新しい値についてである．  
