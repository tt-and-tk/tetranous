package tetranous.nn;

import java.util.Objects;
import java.util.function.UnaryOperator;
import tetranous.tensor.Tensor;

/// {@summary テンソルの要素ごとに施す活性化関数．}  
///
/// 各定数が1つの活性化関数を表す．関数の値は[#apply(Tensor)]で求める．  
///
/// 各関数の定義・値域・導関数と，`float`で計算するときの性質は，`docs/concepts/neural-network/activation-function.md`を参照．  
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
    /// 要素を持たないテンソルには，要素を持たない同じ形状のテンソルを返す．無限大を含むどの入力の値に対しても，計算の途中でNaNは生じない．  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとに関数の値を求めた，入力と同じ形状のテンソル  
    /// @throws NullPointerException `input`が`null`の場合  
    public Tensor apply(Tensor input) {
        // 入力を検査し，要素ごとに関数の値を求める
        Objects.requireNonNull(input, "input");
        return this.function.apply(input);
    }

    /// {@summary 要素ごとにシグモイド関数の値を求める．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとにシグモイド関数の値を求めたテンソル  
    private static Tensor sigmoid(Tensor input) {
        // 1 / (1 + exp(-x))を計算する
        Tensor one = ActivationFunction.filledLike(input, 1);
        return one.divide(one.add(input.negate().exp()));
    }

    /// {@summary 要素ごとにtanhの値を求める．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとにtanhの値を求めたテンソル  
    private static Tensor tanh(Tensor input) {
        // 2σ(2x) - 1を計算する
        Tensor one = ActivationFunction.filledLike(input, 1);
        Tensor two = ActivationFunction.filledLike(input, 2);
        return ActivationFunction.sigmoid(input.multiply(two)).multiply(two).subtract(one);
    }

    /// {@summary 要素ごとにReLUの値を求める．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 要素ごとにReLUの値を求めたテンソル  
    private static Tensor relu(Tensor input) {
        // max(x, 0)を計算する
        Tensor zero = ActivationFunction.filledLike(input, 0);
        return input.maximum(zero);
    }

    /// {@summary 入力と同じ形状で，すべての要素が指定した値のテンソルを作る．}  
    ///
    /// @param input 形状を合わせるテンソル  
    /// @param value 要素の値  
    /// @return 作ったテンソル  
    private static Tensor filledLike(Tensor input, float value) {
        return Tensor.scalar(value).broadcastTo(input.shape());
    }
}
