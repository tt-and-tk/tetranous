package tetranous.nn;

import java.util.Arrays;
import java.util.Objects;
import tetranous.tensor.Tensor;

/// {@summary 全結合層．}  
///
/// 入力の数を`k`，ノードの数を`m`，ミニバッチのデータの数を`n`とする．`k`・`m`・`n`は，どれも0以上である．  
///
/// 理論は，`docs/concepts/dense-layer.md`を参照．  
public final class DenseLayer {

    /// {@summary 重み．}  
    private final Tensor weight;

    /// {@summary バイアス．}  
    private final Tensor bias;

    /// {@summary 活性化関数．}  
    private final ActivationFunction activationFunction;

    /// {@summary 重み・バイアス・活性化関数を指定して全結合層を作る．}  
    ///
    /// @param weight 形状`(m, k)`の重み  
    /// @param bias 形状`(m)`のバイアス  
    /// @param activationFunction 活性化関数  
    /// @throws NullPointerException `weight`・`bias`・`activationFunction`のどれかが`null`の場合  
    /// @throws IllegalArgumentException `weight`の次元数が2でない場合，`bias`の次元数が1でない場合，`weight`の次元0の長さと`bias`の長さが違う場合  
    public DenseLayer(Tensor weight, Tensor bias, ActivationFunction activationFunction) {
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(bias, "bias");
        Objects.requireNonNull(activationFunction, "activationFunction");
        int[] weightShape = weight.shape();
        int[] biasShape = bias.shape();

        // 重みの次元数が2でなければ，例外を投げる
        if (weightShape.length != 2) {
            throw new IllegalArgumentException("重みの形状" + Arrays.toString(weightShape) + "の次元数が2でない");
        }

        // バイアスの次元数が1でなければ，例外を投げる
        if (biasShape.length != 1) {
            throw new IllegalArgumentException("バイアスの形状" + Arrays.toString(biasShape) + "の次元数が1でない");
        }

        // 重みの次元0の長さとバイアスの長さが違えば，例外を投げる
        if (weightShape[0] != biasShape[0]) {
            throw new IllegalArgumentException(
                    "重みの形状" + Arrays.toString(weightShape) + "の次元0の長さと，バイアスの形状"
                            + Arrays.toString(biasShape) + "の長さが違う");
        }

        this.weight = weight;
        this.bias = bias;
        this.activationFunction = activationFunction;
    }

    /// {@summary 入力の数を取得する．}  
    ///
    /// @return 入力の数`k`  
    public int inputCount() {
        return this.weight.shape()[1];
    }

    /// {@summary ノードの数を取得する．}  
    ///
    /// @return ノードの数`m`  
    public int nodeCount() {
        return this.weight.shape()[0];
    }

    /// {@summary ミニバッチの入力に対する出力を計算する．}  
    ///
    /// @param input 形状`(n, k)`の入力  
    /// @return 形状`(n, m)`の出力  
    /// @throws NullPointerException `input`が`null`の場合  
    /// @throws IllegalArgumentException `input`の次元数が2でない場合，`input`の次元1の長さと重みの次元1の長さが違う場合，出力の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException 計算の途中で，0と無限大の積か，正の無限大と負の無限大の和が生じる場合  
    public Tensor forward(Tensor input) {
        Objects.requireNonNull(input, "input");
        int[] inputShape = input.shape();
        int[] weightShape = this.weight.shape();

        // 入力の次元数が2でなければ，例外を投げる
        if (inputShape.length != 2) {
            throw new IllegalArgumentException("入力の形状" + Arrays.toString(inputShape) + "の次元数が2でない");
        }

        // 入力の次元1の長さと重みの次元1の長さが違えば，例外を投げる
        if (inputShape[1] != weightShape[1]) {
            throw new IllegalArgumentException(
                    "入力の形状" + Arrays.toString(inputShape) + "の次元1の長さと，重みの形状"
                            + Arrays.toString(weightShape) + "の次元1の長さが違う");
        }

        // 重みだけを転置して入力との行列積を求め，その各行にバイアスを足し，活性化関数を施す
        Tensor weightedSum = input.matrixMultiply(this.weight.transpose());
        Tensor shifted = weightedSum.add(this.bias.broadcastTo(weightedSum.shape()));
        return this.activationFunction.apply(shifted);
    }
}
