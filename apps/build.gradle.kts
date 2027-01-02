plugins {
    id("buildlogic.java-common-conventions")
}

dependencies {
    implementation(project(":lib"))
}

// リポジトリの最上位を作業ディレクトリとし，ビルドと同じ版のJavaでプログラムを実行する
tasks.withType<JavaExec>().configureEach {
    group = "application"
    workingDir = rootDir
    classpath = sourceSets.main.get().runtimeClasspath
    javaLauncher.set(javaToolchains.launcherFor(java.toolchain))
}

// XORの学習を実行する
tasks.register<JavaExec>("runXor") {
    description = "XORを学習して損失と予測値を表示する"
    mainClass.set("tetranous.apps.xor.XorTraining")
}

// MNISTの学習を実行する
tasks.register<JavaExec>("runMnist") {
    description = "MNISTを学習して損失と正解率を表示する"
    mainClass.set("tetranous.apps.mnist.MnistTraining")
}
