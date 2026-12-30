plugins {
    id("buildlogic.java-library-conventions")
}

// ライブラリのJARファイル名とマニフェストに同じバージョンを使う
tasks.jar {
    archiveBaseName.set(rootProject.name)
    manifest {
        attributes["Implementation-Version"] = project.version.toString()
    }
}
