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
    ///
    /// 出力が0か1に丸められても，入力についての勾配は0とは限らない．  
    SIGMOID(ActivationFunction::sigmoid, (x, g) -> g * ActivationFunction.sigmoidDerivative(x)),

    /// {@summary tanh(双曲線正接関数)．}  
    ///
    /// 正の無限大は1，負の無限大は-1になる．結果の絶対誤差は1e-6未満である．0の近くでは相対誤差が大きく，絶対値が約3e-8未満の入力では結果が0になる．  
    ///
    /// 出力が-1か1に丸められても，入力についての勾配は0とは限らない．  
    TANH(x -> 2 * ActivationFunction.sigmoid(2 * x) - 1,
            (x, g) -> g * (4 * ActivationFunction.sigmoidDerivative(2 * x))),

    /// {@summary ReLU．}  
    ///
    /// `-0`は`0`になる．負の無限大は0，正の無限大は正の無限大になる．入力が0のときの勾配は0とする．  
    RELU(x -> Math.max(x, 0), ActivationFunction::reluBackward);

    /// {@summary テンソルの要素ごとに関数の値を求める本体．}  
    private final UnaryOperator<Tensor> function;

    /// {@summary 本体を指定して活性化関数を作る．}  
    ///
    /// @param function テンソルの要素ごとに関数の値を求める本体  
    ActivationFunction(UnaryOperator<Tensor> function) {
        this.function = function;
    }

    /// {@summary 要素ごとの関数と逆伝播の規則を指定して活性化関数を作る．}  
    ///
    /// @param function 入力の要素から出力の要素を求める関数  
    /// @param backward 入力の要素と出力についての勾配から，入力についての勾配を求める関数  
    ActivationFunction(Tensor.FloatUnaryOperator function, Tensor.FloatBinaryOperator backward) {
        this(input -> input.map(function, backward));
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

    /// {@summary シグモイド関数の値を返す．}  
    ///
    /// @param x 入力の要素  
    /// @return シグモイド関数の値  
    private static float sigmoid(float x) {
        return 1 / (1 + (float) Math.exp(-x));
    }

    /// {@summary シグモイド関数の導関数の値を返す．}  
    ///
    /// @param x シグモイド関数の入力  
    /// @return 導関数の値．入力が正または負の無限大なら0  
    private static float sigmoidDerivative(float x) {
        // 導関数は偶関数なので，指数が正にならない形で求める
        float t = (float) Math.exp(-Math.abs(x));
        return t / ((1 + t) * (1 + t));
    }

    /// {@summary ReLUの入力についての勾配を返す．}  
    ///
    /// @param x 入力の要素  
    /// @param gradient 出力の対応する要素についての勾配  
    /// @return 入力が正なら`gradient`，0以下なら0  
    private static float reluBackward(float x, float gradient) {
        // 入力が正の要素にだけ勾配を伝える
        if (x > 0) {
            return gradient;
        }

        return 0;
    }
}
