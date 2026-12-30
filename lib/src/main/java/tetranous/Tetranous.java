package tetranous;

/// {@summary Tetranousライブラリ全体の情報．}  
public final class Tetranous {

    /// {@summary インスタンスの生成を防ぐ．}  
    private Tetranous() {}

    /// {@summary 実行中のTetranousのバージョンを取得する．}  
    ///
    /// JARファイルのマニフェストにある`Implementation-Version`の値を返す．クラスファイルを直接読み込んだ場合など，バージョン情報が得られないことがある．  
    ///
    /// @return ライブラリのバージョン．バージョン情報が得られない場合は`null`  
    public static String getVersion() {
        return Tetranous.class.getPackage().getImplementationVersion();
    }
}
