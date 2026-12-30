# 理論の解説の目次

理論の解説を読む順に並べる．  

## 基本概念

ニューラルネットワークに限らない数学の概念の解説である．  

| 解説 | 内容 |
|:-|:-|
| [確率分布](math/probability-distribution.md) | 期待値と分散，独立な確率変数の和と積の分散，一様分布と正規分布の違い |
| [偏微分](math/partial-derivative.md) | 複数の変数を持つ関数を1つの変数で微分する方法と，関数の値が最も速く増える向きを表す勾配 |
| [自動微分](math/automatic-differentiation.md) | 計算の記録を逆にたどって各変数についての偏微分係数を求める方法 |

## ニューラルネットワーク

| 解説 | 内容 |
|:-|:-|
| [ニューラルネットワークの全体像](neural-network/overview.md) | ニューラルネットワークの仕組みと使い道，主な概念 |
| [活性化関数](neural-network/activation-function.md) | 層が重みとバイアスで求めた値に施す関数の役割と種類ごとの性質 |
| [全結合層](neural-network/dense-layer.md) | すべての入力とすべての出力がつながった層の計算 |
| [多層パーセプトロン](neural-network/dense-network.md) | 全結合層を順に重ねたニューラルネットワークの計算 |
| [損失関数](neural-network/loss-function.md) | 予測の外れ具合を1つの数で表す関数の種類と性質 |
| [最適化手法](neural-network/optimizer.md) | 勾配を使ってパラメータを更新し，損失を小さくする方法の種類と計算 |
| [重みの初期化](neural-network/weight-initialization.md) | 重みの初期値を乱数で決める理由と，層の入力の数や活性化関数に合わせて乱数の範囲を決める方法 |
| [ニューラルネットワークの学習](neural-network/training.md) | 予測値から損失と勾配を求め，パラメータを更新して再び予測するまでの計算 |
