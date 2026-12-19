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
| Gradleを動かす | 17以上 | 環境変数`JAVA_HOME`．無ければ`PATH`の`java` |
| ソースをコンパイルし，テストを実行する | 25 | Gradleが，OSの標準のインストール先と`JAVA_HOME`から探す |

コンパイルとテストに使うJDKは，Javaのtoolchainとして25を指定している．GradleはJDK 25を自動では取得しないので，各環境に入れておく．  

| 環境 | JDK 25の入れ方 |
|:-|:-|
| クラウドのセッション | 環境のsetup scriptで，Ubuntuのパッケージ`openjdk-25-jdk-headless`を入れる |
| 手元のPC | JDK 25のインストーラで入れる |

GradleがJDK 25を見つけられない場合，ビルドは`Cannot find a Java installation on your machine`で始まるエラーで止まる．このときは，環境変数`JAVA_HOME`をJDK 25のディレクトリにする．  

### コマンド

リポジトリの最上位のディレクトリで，次のコマンドを実行する．  

| 操作 | Linux | Windows |
|:-|:-|:-|
| ビルドとテスト | `./gradlew build` | `gradlew.bat build` |
| テストだけ | `./gradlew test` | `gradlew.bat test` |
| GradleがJDKを見つけられるかを確かめる | `./gradlew javaToolchains` | `gradlew.bat javaToolchains` |

## 手元のPCのGPU

手元のPCのGPUは，画面の表示も行っている．Windowsは，GPUの処理が約2秒を超えて続くと，GPUをリセットする．  
