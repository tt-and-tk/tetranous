# 開発と実行に使う環境と，ビルドとテストの手順

開発と実行には，次の2つの環境を使う．  

| 環境 | OS | 用途 |
|:-|:-|:-|
| Claude Codeのクラウドのセッション | Linux | 実装，テスト，数分で終わる実行 |
| 手元のPC(Ryzen 7 7700，RTX 4060 Ti 16GB) | Windows 11 | 時間のかかる学習，CUDAを使う計算 |

2つの環境の間で受け渡すファイル(前処理したデータと学習済みの重み)は，GitHubのReleasesに置く．  

## ビルドとテスト

どちらの環境でも，同じ手順でビルドとテストを行う．ビルドには，リポジトリに含めたGradle Wrapperを使う．Gradle Wrapperは，固定した版のGradleを初回の実行時に取得するので，Gradleを別に入れる必要は無い．  

### 必要なJDK

JDKは，次の2つの役割で使う．1つのJDK 25で両方を兼ねてよい．  

| 役割 | 必要な版 | 探される場所 |
|:-|:-|:-|
| Gradleを動かす | 17以上(Gradle 9が動く版) | 環境変数`JAVA_HOME`．無ければ`PATH`の`java` |
| ソースをコンパイルし，テストを実行する | 25 | Gradleが，Gradleを動かしているJDK，環境変数`JAVA_HOME`，OSごとの標準のインストール先から探す |

コンパイルとテストに使うJDKは，Javaのtoolchainとして25を指定している．JDKの自動取得は`gradle.properties`で無効にしているので，各環境にJDK 25を入れておく．  

| 環境 | JDK 25の入れ方 |
|:-|:-|
| Claude Codeのクラウドのセッション | Claude Codeの環境の設定にあるsetup script(リポジトリには含めない)で，`apt-get install -y openjdk-25-jdk-headless`を実行して入れる |
| 手元のPC | JDK 25のインストーラで入れる |

GradleがJDK 25を見つけられない場合，ビルドは`Cannot find a Java installation on your machine`を含むエラーで止まる．このときは，環境変数`JAVA_HOME`をJDK 25のディレクトリにする．Gradleを動かすJDKもJDK 25になるが，JDK 25は両方の役割を満たす．  

### コマンド

リポジトリの最上位のディレクトリで，次のコマンドを実行する．Windowsのコマンドは，コマンドプロンプトとPowerShellのどちらでも動く．  

| 操作 | Linux | Windows |
|:-|:-|:-|
| ビルドとテスト | `./gradlew build` | `.\gradlew.bat build` |
| テストだけ | `./gradlew test` | `.\gradlew.bat test` |
| GradleがJDKを見つけられるかを確かめる | `./gradlew javaToolchains` | `.\gradlew.bat javaToolchains` |

`javaToolchains`の出力に，`Language Version`が25のJDKがあれば，GradleはJDK 25を見つけている．  

### CI

main以外のブランチにpushすると，GitHub ActionsがLinuxで「コマンド」の表の「ビルドとテスト」を実行する．ワークフローは`.github/workflows/build.yml`に書く．  

pushした変更が`build.yml`の`paths-ignore`のパターンに当てはまるファイルだけの場合は，実行しない．ビルドとテストの結果に影響しないファイルやディレクトリをリポジトリの最上位に加えるときは，`paths-ignore`にも加える．  

CIの結果はPRの画面のchecksで確かめられる．最新のコミットでCIが実行されていない場合は，同じブランチで最後に起動したCIの結果をリポジトリのActionsの画面で確かめる．  

CIのJDK 25は，ワークフローの中で入れる．JDKの版を変えるときは，Javaのtoolchainの指定と，ワークフローで入れるJDKの版の両方を変える．  

## 解説の図

解説の図を描くには，Python 3とmatplotlibとNumPyを使う．matplotlibとNumPyは，`pip install matplotlib numpy`で入れる．  

図を描くスクリプトは，図を使う解説ごとに1つあり，名前は解説の文書と同じである．例えば，`dense-layer.md`の図は`dense-layer.py`で描く．複数の解説で使う図は，図のファイル名の先頭にある解説のスクリプトで描く．例えば，`dense-network-layers.png`は`overview.md`でも使うが，`dense-network.py`で描く．  

図を描き直すには，リポジトリの最上位のディレクトリで，次のコマンドを実行する．`<解説の名前>`は，解説の文書のファイル名から拡張子を除いた部分である．  

| 操作 | Linux | Windows |
|:-|:-|:-|
| 図を描き直す | `python3 docs/concepts/figure-scripts/<解説の名前>.py` | `py docs\concepts\figure-scripts\<解説の名前>.py` |

## 手元のPCのGPU

手元のPCのGPUは，画面の表示も行っている．Windowsは，GPUの処理が約2秒を超えて続くと，GPUをリセットする．  
