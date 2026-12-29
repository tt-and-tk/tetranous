package tetranous.nn;

import tetranous.tensor.Tensor;

/// {@summary 全結合層の重みの初期化方法．}  
///
/// 乱数列の先頭を指定するには[Tensor#setSeed(long)]を使う．  
///
/// 一様分布の範囲と活性化関数に応じた選び方は，`docs/concepts/neural-network/weight-initialization.md`を参照．  
public enum WeightInitializer {

    /// {@summary 一様分布を使うXavier初期化．}  
    XAVIER_UNIFORM,

    /// {@summary 一様分布を使うHe初期化．}  
    HE_UNIFORM;

    /// {@summary 一様分布から重みの初期値を取り出す．}  
    ///
    /// 入力の数かノードの数が0の場合，乱数を使わない．  
    ///
    /// @param inputCount 入力の数`k`(0以上)  
    /// @param nodeCount ノードの数`m`(0以上)  
    /// @return 形状`(m, k)`の重みを表す定数のテンソル  
    /// @throws IllegalArgumentException 入力の数かノードの数が負の場合，重みの要素の数が`int`の範囲を超える場合  
    /// @throws IllegalStateException デバイスが設定されていない場合  
    public Tensor sample(int inputCount, int nodeCount) {
        // 入力の数かノードの数が負なら，例外を投げる
        if (inputCount < 0 || nodeCount < 0) {
            throw new IllegalArgumentException("入力の数" + inputCount + "かノードの数" + nodeCount + "が負である");
        }

        // 重みの要素の数がintの範囲を超えれば，例外を投げる
        long size = (long) inputCount * nodeCount;
        if (size > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("重みの要素の数" + size + "がintの範囲を超える");
        }

        // 要素が無ければ，一様分布の範囲を求めずに空のテンソルを返す
        int[] shape = {nodeCount, inputCount};
        if (size == 0) {
            return Tensor.of(shape, new float[0]);
        }

        // 初期化方法に応じて一様分布の上限を決める
        long denominator = switch (this) {
            case XAVIER_UNIFORM -> (long) inputCount + nodeCount;
            case HE_UNIFORM -> inputCount;
        };
        return Tensor.uniform(shape, (float) Math.sqrt(6.0 / denominator));
    }
}
