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
    /// 入力と同じインスタンスを返す．  
    IDENTITY(UnaryOperator.identity()),

    /// {@summary シグモイド関数．}  
    SIGMOID(ActivationFunction::sigmoid, ActivationFunction::sigmoidBackward),

    /// {@summary tanh(双曲線正接関数)．}  
    TANH(ActivationFunction::tanh, ActivationFunction::tanhBackward),

    /// {@summary ReLU．}  
    RELU(ActivationFunction::relu, ActivationFunction::reluBackward);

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
    /// 要素を持たないテンソルには，要素を持たない同じ形状のテンソルを返す．  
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

    /// {@summary シグモイド関数の入力についての勾配を返す．}  
    ///
    /// @param x 入力の要素  
    /// @param gradient 出力の対応する要素についての勾配  
    /// @return 入力の要素についての勾配  
    private static float sigmoidBackward(float x, float gradient) {
        return gradient * ActivationFunction.sigmoidDerivative(x);
    }

    /// {@summary シグモイド関数の導関数の値を返す．}  
    ///
    /// @param x シグモイド関数の入力  
    /// @return 導関数の値  
    private static float sigmoidDerivative(float x) {
        // 入力の絶対値を使って指数関数の値を求める
        float t = (float) Math.exp(-Math.abs(x));
        return t / ((1 + t) * (1 + t));
    }

    /// {@summary tanhの値を返す．}  
    ///
    /// @param x 入力の要素  
    /// @return tanhの値  
    private static float tanh(float x) {
        return 2 * ActivationFunction.sigmoid(2 * x) - 1;
    }

    /// {@summary tanhの入力についての勾配を返す．}  
    ///
    /// @param x 入力の要素  
    /// @param gradient 出力の対応する要素についての勾配  
    /// @return 入力の要素についての勾配  
    private static float tanhBackward(float x, float gradient) {
        return gradient * (4 * ActivationFunction.sigmoidDerivative(2 * x));
    }

    /// {@summary ReLUの値を返す．}  
    ///
    /// @param x 入力の要素  
    /// @return ReLUの値  
    private static float relu(float x) {
        return Math.max(x, 0);
    }

    /// {@summary ReLUの入力についての勾配を返す．}  
    ///
    /// @param x 入力の要素  
    /// @param gradient 出力の対応する要素についての勾配  
    /// @return 入力の要素についての勾配  
    private static float reluBackward(float x, float gradient) {
        // 入力が正の要素にだけ勾配を伝える
        if (x > 0) {
            return gradient;
        }

        return 0;
    }
}
