package tetranous;

/// {@summary Tetranousライブラリ全体の情報．}  
public final class Tetranous {

    /// {@summary インスタンスの生成を防ぐ．}  
    private Tetranous() {}

    /// {@summary 実行中のTetranousのバージョンを取得する．}  
    ///
    /// JARファイルのマニフェストにある`Implementation-Version`の値を返す．クラスファイルを直接読み込んだ場合など，バージョン情報が得られないことがある．  
    ///
    /// @return ライブラリのバージョン  
    /// @throws IllegalStateException バージョン情報が得られない場合  
    public static String getVersion() {
        String version = Tetranous.class.getPackage().getImplementationVersion();

        // バージョン情報の有無を確認する
        if (version == null) {
            // バージョン情報が得られないため例外を投げる
            throw new IllegalStateException("Tetranousのバージョン情報が得られない");
        }

        return version;
    }
}
