# 自動微分

自動微分は，関数の計算に使う演算ごとに微分の規則を用意し，それらを組み合わせて関数の微分係数を求める方法である．ここでは1つの数を出力する関数の[勾配](partial-derivative.md#勾配)を，計算の順を逆にたどって求める方法を説明する．この方法を逆モード自動微分と呼ぶ．  

## 計算グラフ

2つの数 $a$ と $b$ の積が4からどのくらい離れているかを，差の2乗で表す．この値を $E$ とする．  

```math
c = ab, \qquad d = c - 4, \qquad E = d \times d
```

$a = 2$ ， $b = 3$ のとき，順に計算すると $c = 6$ ， $d = 2$ ， $E = 4$ になる．この点での $E$ の勾配を求める．  

どの値をどの演算に使ったかを表す図を計算グラフと呼ぶ．矢印は値を渡す向きを表す．最後の掛け算には同じ値 $d$ を2回使う．  

```text
a ─┐                  ┌─→┐
   ├→ (×) → c → (−) → d   ├→ (×) → E
b ─┘             ↑    └─→┘
                 4
```

## 連鎖律と逆伝播

$b$ を固定して $a$ を少し動かすと， $c$ ， $d$ ， $E$ の順に値が変わる．ここで $E = d^2$ を $d$ の関数とみる． $d$ を動かすと最後の掛け算の左右の入力が同時に変わるので， $\frac{\partial E}{\partial d}$ を求めるときは左右それぞれの変化が $E$ に及ぼす影響を足す．  

$a$ についての $E$ の[偏微分係数](partial-derivative.md#偏微分の定義)は，次のように各段階の微分係数を掛け合わせて求められる．この決まりを連鎖律と呼ぶ．  

```math
\frac{\partial E}{\partial a}
= \frac{\partial E}{\partial d}
  \frac{\partial d}{\partial c}
  \frac{\partial c}{\partial a}
```

$b$ を動かす場合も， $c$ から先の計算は同じである．そこで $E$ から計算グラフを逆にたどると， $c$ についての $E$ の微分係数を一度求めるだけで， $a$ と $b$ の両方の計算に使える．このように結果から入力に向かって連鎖律を使い，勾配を求めることを逆伝播と呼ぶ．  

### 同じ値を何度も使うとき

まず $E = d \times d$ を考える．左の入力だけを動かしたときの微分係数は，右の入力の値 $d$ である．右の入力だけを動かしたときも，同じく $d$ である．  

同じ値から結果までに複数の経路があるときは，各経路から届く勾配を足す．  

```math
\frac{\partial E}{\partial d} = d + d = 2 + 2 = 4
```

### 各入力についての偏微分係数

次に $d = c - 4$ を考える． $c$ を増やすと $d$ も同じだけ増えるので， $c$ についての $d$ の微分係数は1である．  

```math
\frac{\partial E}{\partial c}
= \frac{\partial E}{\partial d} \frac{\partial d}{\partial c}
= 4 \times 1 = 4
```

最後に $c = ab$ を考える． $a$ についての $c$ の偏微分係数は $b$ で， $b$ についての $c$ の偏微分係数は $a$ である．それぞれに，今求めた $c$ についての $E$ の微分係数を掛ける．  

```math
\begin{aligned}
\frac{\partial E}{\partial a}
&= \frac{\partial E}{\partial c} \frac{\partial c}{\partial a}
= 4 \times 3 = 12 \\
\frac{\partial E}{\partial b}
&= \frac{\partial E}{\partial c} \frac{\partial c}{\partial b}
= 4 \times 2 = 8
\end{aligned}
```

したがって点 $(2, 3)$ での $E$ の勾配は $(12, 8)^\top$ である．  
