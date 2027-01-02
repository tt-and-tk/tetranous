# Tetranous

四則演算からニューラルネットワークを組み上げ，文章を生成する対話AIまでを自作するJavaのライブラリ．  

名前の読みはテトラヌース．ギリシャ語で4を表すtetraと，知性を表すnousを組み合わせた造語で，四つの演算から生まれる知性を意味する．  

## 構成

Gradleのマルチプロジェクト構成で，`lib`と`apps`がサブプロジェクトである．ビルドとテストの手順は，[docs/environment.md](docs/environment.md)の「ビルドとテスト」に書く．  

```
tetranous/
├── .agents/             Codexがスキルを見つけるための入口
├── .claude/             Claude Codeのプロジェクトの設定と，Claude CodeとCodexに共通のスキルの本文
├── .codex/              Codexのプロジェクトの設定
├── .github/
│   └── workflows/       CIのワークフロー(GitHub Actions)
├── .worktrees/          (gitで管理しない) issueごとの作業ツリー
├── AGENTS.md            AIエージェントが作業するときに読むファイルの案内
├── LICENSE.md           ライセンス
├── apps/                ライブラリを使うプログラム(学習・生成・測定など)と，その使い方と実行の記録
├── buildSrc/            サブプロジェクトに共通のビルドの設定(convention plugin)
├── data/
│   └── cache/           (gitで管理しない) 配布元から取得したデータと，前処理を行うプログラムの出力
├── docs/                ソース以外の文書(開発の段階，書き方と開発の決まり，理論の解説など)
├── gradle/              Gradle Wrapperの本体と設定
├── gradle.properties    Gradleの動作の設定と，ライブラリのバージョン
├── gradlew              Gradle Wrapperの起動スクリプト(Linux)
├── gradlew.bat          Gradle Wrapperの起動スクリプト(Windows)
├── lib/                 ライブラリ本体．仕様と設計はJavadocに書く
├── runs/                (gitで管理しない) 学習の出力(チェックポイントとログ)
└── settings.gradle.kts  サブプロジェクトの一覧
```

## ライセンス

[PolyForm Noncommercial License 1.0.0](LICENSE.md)．非商用の目的に限り利用できる．  
