plugins {
    id("buildlogic.java-common-conventions")
}

dependencies {
    implementation(project(":lib"))
}

// プログラムを，リポジトリの最上位を作業ディレクトリとして，ビルドと同じ版のJavaで実行する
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
