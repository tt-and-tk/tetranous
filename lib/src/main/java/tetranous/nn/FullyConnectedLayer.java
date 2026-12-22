package tetranous.nn;

import java.util.Arrays;
import java.util.Objects;
import tetranous.tensor.Tensor;

/// {@summary 全結合層．出力の値のそれぞれを，すべての入力の値と，重み・バイアス・活性化関数から計算する．}  
///
/// 全結合層は不変である．1件の入力の値の個数を`k`，1件の出力の値の個数を`m`とすると，重みの形状は`(m, k)`，バイアスの形状は`(m)`である．重みの添字`(i, j)`の要素は，`i`番目の出力の値を求めるときに，`j`番目の入力の値に掛ける重みである．`k`と`m`は0でもよい．  
///
/// 1件の入力に対する`i`番目の出力の値は，入力の値に重みの`i`行目を掛けた和にバイアスの`i`番目の要素を足し，活性化関数を施した値である．出力は[#apply(Tensor)]で求める．  
///
/// 活性化関数を施さない全結合層は，活性化関数に[ActivationFunction#IDENTITY]を指定して作る．  
///
/// 理論は，`docs/concepts/fully-connected-layer.md`を参照．  
public final class FullyConnectedLayer {

    /// {@summary 形状`(m, k)`の重み．}  
    private final Tensor weight;

    /// {@summary 形状`(m)`のバイアス．}  
    private final Tensor bias;

    /// {@summary 重み付き和にバイアスを足した値に，要素ごとに施す活性化関数．}  
    private final ActivationFunction activationFunction;

    /// {@summary 重み・バイアス・活性化関数を指定して全結合層を作る．}  
    ///
    /// @param weight 形状`(m, k)`の重み  
    /// @param bias 形状`(m)`のバイアス  
    /// @param activationFunction 重み付き和にバイアスを足した値に，要素ごとに施す活性化関数  
    /// @throws NullPointerException `weight`・`bias`・`activationFunction`のどれかが`null`の場合  
    /// @throws IllegalArgumentException `weight`の次元数が2でない場合，`bias`の次元数が1でない場合，`weight`の次元0の長さと`bias`の長さが違う場合  
    public FullyConnectedLayer(Tensor weight, Tensor bias, ActivationFunction activationFunction) {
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

        // 重みとバイアスで出力の値の個数が違えば，例外を投げる
        if (weightShape[0] != biasShape[0]) {
            throw new IllegalArgumentException(
                    "重みの形状" + Arrays.toString(weightShape) + "の次元0の長さと，バイアスの形状"
                            + Arrays.toString(biasShape) + "の長さが違う");
        }

        this.weight = weight;
        this.bias = bias;
        this.activationFunction = activationFunction;
    }

    /// {@summary ミニバッチの入力に対する出力を計算する．}  
    ///
    /// ミニバッチに含まれる入力の件数を`n`とすると，形状`(n, k)`の入力から形状`(n, m)`の出力を計算する．入力の1行が1件の入力で，出力の同じ行がその入力に対する出力である．1件の入力に対する出力は，形状`(1, k)`の入力を渡して計算する．  
    ///
    /// `n`は0でもよい．`k`が0なら，出力の各行はバイアスに活性化関数を施した値である．  
    ///
    /// @param input 形状`(n, k)`の入力  
    /// @return 形状`(n, m)`の出力  
    /// @throws NullPointerException `input`が`null`の場合  
    /// @throws IllegalArgumentException `input`の次元数が2でない場合，`input`の次元1の長さと重みの次元1の長さが違う場合，出力の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException 計算の途中で，0と無限大の積か，正の無限大と負の無限大の和が生じる場合  
    public Tensor apply(Tensor input) {
        Objects.requireNonNull(input, "input");
        int[] inputShape = input.shape();
        int[] weightShape = this.weight.shape();

        // 入力の次元数が2でなければ，例外を投げる
        if (inputShape.length != 2) {
            throw new IllegalArgumentException("入力の形状" + Arrays.toString(inputShape) + "の次元数が2でない");
        }

        // 入力と重みで1件の入力の値の個数が違えば，例外を投げる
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
