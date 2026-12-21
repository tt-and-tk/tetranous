package tetranous.nn;

import java.util.Objects;
import java.util.function.UnaryOperator;
import tetranous.tensor.Tensor;

/// {@summary テンソルの要素ごとに施す活性化関数．}  
///
/// 各定数が1つの活性化関数を表す．関数の値は[#apply(Tensor)]で求める．  
///
/// 各関数の定義・値域・導関数と，`float`で計算するときの性質は，`docs/concepts/activation-function.md`を参照．  
public enum ActivationFunction {

    /// {@summary 恒等関数．}  
    ///
    /// 入力のテンソルをそのまま返す．  
    IDENTITY(UnaryOperator.identity()),

    /// {@summary シグモイド関数．}  
    ///
    /// 正の無限大は1，負の無限大は0になる．結果の絶対誤差は1e-6未満である．  
    SIGMOID(ActivationFunction::sigmoid),

    /// {@summary tanh(双曲線正接関数)．}  
    ///
    /// 正の無限大は1，負の無限大は-1になる．結果の絶対誤差は1e-6未満である．0の近くでは相対誤差が大きく，絶対値が約3e-8未満の入力では結果が0になる．  
    TANH(ActivationFunction::tanh),

    /// {@summary ReLU．}  
    ///
    /// `-0`は`0`になる．負の無限大は0，正の無限大は正の無限大になる．  
    RELU(ActivationFunction::relu);

    /// {@summary テンソルの要素ごとに関数の値を求める本体．}  
    private final UnaryOperator<Tensor> function;

    /// {@summary 本体を指定して活性化関数を作る．}  
    ///
    /// @param function テンソルの要素ごとに関数の値を求める本体  
    ActivationFunction(UnaryOperator<Tensor> function) {
        this.function = function;
    }

    /// {@summary 入力のテンソルの要素ごとに，関数の値を求める．}  
    ///
    /// 要素を持たないテンソルには，要素を持たない同じ形状のテンソルを返す．どの入力の値でも，計算の途中でNaNは生じない．  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとに関数の値を求めた，入力と同じ形状のテンソル  
    /// @throws NullPointerException `input`が`null`の場合  
    public Tensor apply(Tensor input) {
        Objects.requireNonNull(input, "input");
        return this.function.apply(input);
    }

    /// {@summary 要素ごとにシグモイド関数の値を求める．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとにシグモイド関数の値を求めたテンソル  
    private static Tensor sigmoid(Tensor input) {
        Tensor one = Tensor.scalar(1).broadcastTo(input.shape());

        // 1 / (1 + exp(-x))を計算する
        return one.divide(one.add(input.negate().exp()));
    }

    /// {@summary 要素ごとにtanhの値を求める．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとにtanhの値を求めたテンソル  
    private static Tensor tanh(Tensor input) {
        Tensor one = Tensor.scalar(1).broadcastTo(input.shape());
        Tensor two = Tensor.scalar(2).broadcastTo(input.shape());

        // 定義どおりの式ではなく，2σ(2x) - 1で計算する(docs/concepts/activation-function.mdの「浮動小数点数で計算するときの性質」を参照)
        return ActivationFunction.sigmoid(input.multiply(two)).multiply(two).subtract(one);
    }

    /// {@summary 要素ごとにReLUの値を求める．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとにReLUの値を求めたテンソル  
    private static Tensor relu(Tensor input) {
        Tensor zero = Tensor.scalar(0).broadcastTo(input.shape());
        return input.maximum(zero);
    }
}
