plugins {
    id("buildlogic.java-common-conventions")
}

dependencies {
    implementation(project(":lib"))
}

// プログラムの作業ディレクトリをリポジトリの最上位にする
tasks.withType<JavaExec>().configureEach {
    workingDir = rootDir
}

// XORの学習をビルドと同じ版のJavaで実行する
tasks.register<JavaExec>("runXor") {
    group = "application"
    description = "XORを学習して損失と予測値を表示する"
    classpath = sourceSets.main.get().runtimeClasspath
    mainClass.set("tetranous.apps.xor.XorTraining")
    javaLauncher.set(javaToolchains.launcherFor(java.toolchain))
}
