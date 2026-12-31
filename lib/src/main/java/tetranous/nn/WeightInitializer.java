package tetranous.nn;

import java.util.function.BiFunction;
import tetranous.random.RandomSource;
import tetranous.tensor.Tensor;

/// {@summary 全結合層の重みの初期化方法．}  
///
/// 乱数列の先頭を指定するには[RandomSource#setSeed(long)]を使う．  
///
/// 一様分布の範囲と活性化関数に応じた選び方は，`docs/concepts/neural-network/weight-initialization.md`を参照．  
public enum WeightInitializer {

    /// {@summary 一様分布を使うXavier初期化．}  
    XAVIER_UNIFORM(WeightInitializer::xavierUniform),

    /// {@summary 一様分布を使うHe初期化．}  
    HE_UNIFORM(WeightInitializer::heUniform);

    /// {@summary 入力の数とノードの数から重みの初期値を求める関数．}  
    private final BiFunction<Integer, Integer, Tensor> function;

    /// {@summary 初期値を求める関数を指定して初期化方法を作る．}  
    ///
    /// @param function 第1引数を入力の数，第2引数をノードの数とする関数  
    WeightInitializer(BiFunction<Integer, Integer, Tensor> function) {
        this.function = function;
    }

    /// {@summary 全結合層の重みを初期化する．}  
    ///
    /// 入力の数かノードの数が0の場合，乱数を使わない．  
    ///
    /// @param inputCount 入力の数`k`(0以上)  
    /// @param nodeCount ノードの数`m`(0以上)  
    /// @return 形状`(m, k)`の重みを表す定数のテンソル  
    /// @throws IllegalArgumentException 入力の数かノードの数が負の場合，重みの要素の数が`int`の範囲を超える場合  
    /// @throws IllegalStateException デバイスが設定されていない場合  
    public Tensor initialize(int inputCount, int nodeCount) {
        // 入力の数かノードの数が負なら，例外を投げる
        if (inputCount < 0 || nodeCount < 0) {
            throw new IllegalArgumentException("入力の数" + inputCount + "かノードの数" + nodeCount + "が負である");
        }

        // 重みの要素の数がintの範囲を超えれば，例外を投げる
        long size = (long) inputCount * nodeCount;
        if (size > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("重みの要素の数" + size + "がintの範囲を超える");
        }

        // 要素が無ければ，乱数を使わずに空のテンソルを返す
        if (size == 0) {
            return Tensor.of(new int[] {nodeCount, inputCount}, new float[0]);
        }

        return this.function.apply(inputCount, nodeCount);
    }

    /// {@summary Xavier初期化で重みを作る．}  
    ///
    /// @param inputCount 入力の数(正)  
    /// @param nodeCount ノードの数(正)  
    /// @return 初期化した重み  
    private static Tensor xavierUniform(int inputCount, int nodeCount) {
        float bound = (float) Math.sqrt(6.0 / ((long) inputCount + nodeCount));
        return WeightInitializer.uniform(inputCount, nodeCount, bound);
    }

    /// {@summary He初期化で重みを作る．}  
    ///
    /// @param inputCount 入力の数(正)  
    /// @param nodeCount ノードの数(正)  
    /// @return 初期化した重み  
    private static Tensor heUniform(int inputCount, int nodeCount) {
        float bound = (float) Math.sqrt(6.0 / inputCount);
        return WeightInitializer.uniform(inputCount, nodeCount, bound);
    }

    /// {@summary 0を中心とする一様分布から重みを作る．}  
    ///
    /// @param inputCount 入力の数(正)  
    /// @param nodeCount ノードの数(正)  
    /// @param bound 一様分布の上限(正)  
    /// @return 初期化した重み  
    private static Tensor uniform(int inputCount, int nodeCount, float bound) {
        // ノードごとに入力に掛ける重みを順に決める
        float[] values = new float[nodeCount * inputCount];
        for (int i = 0; i < values.length; i++) {
            values[i] = RandomSource.uniform(bound);
        }

        return Tensor.of(new int[] {nodeCount, inputCount}, values);
    }
}
