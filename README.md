# Tetranous

四則演算からニューラルネットワークを組み上げ，文章を生成する対話AIまでを自作するJavaのライブラリ．  

名前の読みはテトラヌース．ギリシャ語で4を表すtetraと，知性を表すnousを組み合わせた造語で，四つの演算から生まれる知性を意味する．  

## 目標

- 多次元配列(テンソル)と自動微分を，四則演算から実装する  
- その上に，全結合層・畳み込み層・RNN・LSTM・Transformerを順に実装する  
- Transformerで文章を生成するモデルを学習させ，対話できる形に仕上げる  
- 階層的な自己回帰モデルPHOTON([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))を実装し，Transformerと比較する  

ライブラリ本体は，Javaの標準ライブラリ以外に依存しない．  

## 文書

| 文書 | 内容 |
|:-|:-|
| [docs/roadmap.md](docs/roadmap.md) | 開発の段階と，各段階の完了条件 |
| [docs/design.md](docs/design.md) | 設計の方針 |
| [AGENTS.md](AGENTS.md) | AIエージェントが作業するときの決まり |

## ライセンス

[PolyForm Noncommercial License 1.0.0](LICENSE.md)．非商用の目的に限り利用できる．  
