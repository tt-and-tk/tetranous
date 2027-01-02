# 開発と実行に使う環境と，ビルドとテストの手順

開発と実行には次の2つの環境を使う．  

| 環境 | OS | 用途 |
|:-|:-|:-|
| Claude Codeのクラウドのセッション | Linux | 実装，テスト，数分で終わる実行 |
| 手元のPC(Ryzen 7 7700，RTX 4060 Ti 16GB) | Windows 11 | 時間のかかる学習，CUDAを使う計算 |

2つの環境で受け渡すファイル(前処理したデータと学習済みの重み)はGitHubのReleasesに置く．  

## ビルドとテスト

どちらの環境でも同じ手順でビルドとテストを行う．ビルドにはリポジトリに含めたGradle Wrapperを使う．Gradle Wrapperは固定した版のGradleを初回の実行時に取得するので，Gradleを別に入れる必要は無い．  

### 必要なJDK

JDKは次の2つの役割で使う．1つのJDK 25で両方を兼ねてよい．  

| 役割 | 必要な版 | 探される場所 |
|:-|:-|:-|
| Gradleを動かす | 17以上(Gradle 9が動く版) | 環境変数`JAVA_HOME`．無ければ`PATH`の`java` |
| ソースをコンパイルし，テストを実行する | 25 | Gradleが自身の起動に使ったJDK，環境変数`JAVA_HOME`，OSごとの標準のインストール先から探す |

コンパイルとテストに使うJDKはJavaのtoolchainとして25を指定している．JDKの自動取得は`gradle.properties`で無効にしているので，各環境にJDK 25を入れておく．  

| 環境 | JDK 25の入れ方 |
|:-|:-|
| Claude Codeのクラウドのセッション | Claude Codeの環境の設定にあるsetup script(リポジトリには含めない)で`apt-get install -y openjdk-25-jdk-headless`を実行して入れる |
| 手元のPC | JDK 25のインストーラで入れる |

GradleがJDK 25を見つけられない場合，ビルドは`Cannot find a Java installation on your machine`を含むエラーで止まる．このときは環境変数`JAVA_HOME`をJDK 25のディレクトリにする．Gradleを動かすJDKもJDK 25になるが，JDK 25は両方の役割を満たす．  

### コマンド

リポジトリの最上位のディレクトリで次のコマンドを実行する．WindowsのコマンドはコマンドプロンプトとPowerShellのどちらでも動く．  

| 操作 | Linux | Windows |
|:-|:-|:-|
| ビルドとテスト | `./gradlew build` | `.\gradlew.bat build` |
| テストだけ | `./gradlew test` | `.\gradlew.bat test` |
| GradleがJDKを見つけられるかを確かめる | `./gradlew javaToolchains` | `.\gradlew.bat javaToolchains` |

`javaToolchains`の出力に`Language Version`が25のJDKがあれば，GradleはJDK 25を見つけている．  

### CI

GitHub Actionsで次の2つのワークフローをLinuxで実行する．  

| ワークフロー | ファイル | 実行するとき | 行うこと |
|:-|:-|:-|:-|
| ビルドとテスト | `.github/workflows/build.yml` | main以外のブランチにpushしたとき | 「コマンド」の表の「ビルドとテスト」を実行する |
| バージョンの確認 | `.github/workflows/version.yml` | mainへのPRを作ったときと，そのPRのブランチにpushしたとき | ライブラリのバージョンを上げたかを確かめる |

CIの結果はPRの画面のchecksで確かめられる．  

#### ワークフロー「ビルドとテスト」

pushした変更が`build.yml`の`paths-ignore`のパターンに当てはまるファイルだけの場合は実行しない．ビルドとテストの結果に影響しないファイルやディレクトリをリポジトリの最上位に加えるときは，`paths-ignore`にも加える．  

最新のコミットで「ビルドとテスト」が実行されていない場合は，同じブランチで最後に起動した「ビルドとテスト」の結果をリポジトリのActionsの画面で確かめる．  

「ビルドとテスト」で使うJDK 25はワークフローの中で入れる．JDKの版を変えるときは，Javaのtoolchainの指定とワークフローで入れるJDKの版の両方を変える．  

#### ワークフロー「バージョンの確認」

PRをmainに取り込んだ結果をmainと比べ，次のように判定する．バージョンは番号ごとに数として比べる(`0.10.0`は`0.9.0`より大きい)．先頭に余分な0の無い3つの番号で書かれていないバージョンは，読み取れないものとして扱う．  

| `lib/src/main/`の違い | バージョン | 判定 |
|:-|:-|:-|
| 無い | 比べない | 成功 |
| ある | 取り込んだ結果のバージョンが，mainのバージョンより大きい | 成功 |
| ある | 取り込んだ結果のバージョンが，mainのバージョン以下である | 失敗 |
| ある | mainのバージョンか，取り込んだ結果のバージョンが読み取れない | 失敗 |

PRがmainと競合している間は，このワークフローは実行されない．  

失敗したときは，両方のバージョンと行うべきことがログに表示される．バージョンの上げ方は[conventions.md](conventions.md)の「バージョン」の節に書く．  

mainを保護するルールセット`protect-main`では，次の2つをマージの条件にする．この設定はユーザーがGitHubの画面で行う．  

- 必須のチェックの「バージョンの確認」が成功していること  
- PRのブランチが最新のmainを取り込んでいること  

## 解説の図と記録のグラフ

解説の図と実行の記録のグラフを描くにはPython 3とmatplotlibとNumPyを使う．matplotlibとNumPyは`pip install matplotlib numpy`で入れる．  

解説の図を描くスクリプトは図を使う解説ごとに1つ用意し，名前は解説の文書と同じである．例えば`dense-layer.md`の図は`dense-layer.py`で描く．  

記録のグラフを描くスクリプトの置き場所は[workflow.md](workflow.md#実行の記録)の「実行の記録」に書く．  

図とグラフを描き直すにはリポジトリの最上位のディレクトリで次のコマンドを実行する．山かっこの部分は次のものに置き換える．  

- `<解説の名前>`: 解説の文書のファイル名から拡張子を除いた部分  
- `<記録のディレクトリ>`: 記録を置いたディレクトリの，`apps/src/main/java/tetranous/apps/`からの相対パス．例えばMNISTの学習の記録では`mnist`  
- `<グラフの名前>`: グラフを描くスクリプトのファイル名から拡張子を除いた部分  

| 操作 | Linux | Windows |
|:-|:-|:-|
| 解説の図を描き直す | `python3 docs/concepts/figure-scripts/<解説の名前>.py` | `py docs\concepts\figure-scripts\<解説の名前>.py` |
| 記録のグラフを描き直す | `python3 apps/src/main/java/tetranous/apps/<記録のディレクトリ>/<グラフの名前>.py` | `py apps\src\main\java\tetranous\apps\<記録のディレクトリ>\<グラフの名前>.py` |

## 手元のPCのGPU

手元のPCのGPUは画面の表示にも使われる．WindowsはGPUの処理が約2秒を超えて続くと，GPUをリセットする．  

## Codexの設定

Codexで作業するときはこのリポジトリを信頼する設定にする．`.codex/rules/`の規則はこの設定にしたときに効く．  

Codexの既定のサンドボックスでは，`.git`と`.agents`と`.codex`への書き込みと通信にユーザーの承認が要る．例えば次のコマンドがこれに当たる．  

- `git`で履歴や作業ツリーを変えるコマンド  
- `git push`  
- `gh api`  
- `codex exec`  
