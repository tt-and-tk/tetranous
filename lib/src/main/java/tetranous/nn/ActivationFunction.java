package tetranous.nn;

import java.util.Arrays;
import java.util.Objects;
import java.util.function.UnaryOperator;
import tetranous.tensor.Tensor;

/// {@summary 層が重みとバイアスで求めた値を，層の出力に変える活性化関数．}  
///
/// 各定数が1つの活性化関数を表す．関数の値は[#apply(Tensor)]で求める．[#SOFTMAX]は，最後の次元に並ぶ値を1組とし，組ごとに計算する．ほかの関数は要素ごとに計算する．  
///
/// 各関数の定義・値域・微分と，`float`で計算するときの性質は，`docs/concepts/neural-network/activation-function.md`を参照．  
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
    RELU(ActivationFunction::relu, ActivationFunction::reluBackward),

    /// {@summary softmax．}  
    ///
    /// 結果の各要素は0以上1以下で，組ごとの和は丸めの誤差を除いて1である．形状`(n, m)`のミニバッチでは，行(1件のデータ)ごとに計算する．  
    ///
    /// 有限の入力なら，絶対値がどれだけ大きくても値が求まる．組の最大値より約104以上小さい要素の結果は，`float`で0に丸められる．  
    ///
    /// 負の無限大の要素の結果は0である．正の無限大の要素がある組か，すべての要素が負の無限大の組があれば，[ArithmeticException]が投げられる．  
    ///
    /// 形状`()`のテンソルには，[IllegalArgumentException]が投げられる．  
    SOFTMAX(ActivationFunction::softmax);

    /// {@summary 入力のテンソルから，同じ形状の出力のテンソルを求める本体．}  
    private final UnaryOperator<Tensor> function;

    /// {@summary 本体を指定して活性化関数を作る．}  
    ///
    /// @param function 入力のテンソルから，同じ形状の出力のテンソルを求める本体  
    ActivationFunction(UnaryOperator<Tensor> function) {
        this.function = function;
    }

    /// {@summary 要素ごとの関数と逆伝播の規則を指定して，要素ごとに計算する活性化関数を作る．}  
    ///
    /// @param function 入力の要素から出力の要素を求める関数  
    /// @param backward 入力の要素と出力についての勾配から，入力についての勾配を求める関数  
    ActivationFunction(Tensor.FloatUnaryOperator function, Tensor.FloatBinaryOperator backward) {
        this(input -> input.map(function, backward));
    }

    /// {@summary 入力のテンソルに活性化関数を施した値を求める．}  
    ///
    /// 要素を持たないテンソルには，要素を持たない同じ形状のテンソルを返す．  
    ///
    /// @param input 入力のテンソル  
    /// @return 活性化関数を施した，入力と同じ形状のテンソル  
    /// @throws NullPointerException `input`が`null`の場合  
    /// @throws IllegalArgumentException `input`の形状では計算できない場合．条件は，各定数の説明を参照  
    /// @throws ArithmeticException 関数の値が定まらない場合．条件は，各定数の説明を参照  
    public Tensor apply(Tensor input) {
        // 入力を検査し，関数の値を求める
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

    /// {@summary softmaxの値を返す．}  
    ///
    /// @param input 入力のテンソル  
    /// @return 最後の次元に並ぶ値の組ごとにsoftmaxの値を求めた，入力と同じ形状のテンソル  
    /// @throws IllegalArgumentException `input`の形状が`()`の場合  
    /// @throws ArithmeticException 正の無限大の要素がある組か，すべての要素が負の無限大の組がある場合  
    private static Tensor softmax(Tensor input) {
        int[] shape = input.shape();

        // 最後の次元が無ければ，例外を投げる
        if (shape.length == 0) {
            throw new IllegalArgumentException("softmaxは形状()のテンソルに施せない");
        }

        // 要素が無ければ，最大値を求められないので，入力をそのまま返す
        if (Arrays.stream(shape).anyMatch(length -> length == 0)) {
            return input;
        }

        // 指数関数の値が無限大にならないように，組の最大値を引く．組のすべての要素から同じ値を引いてもsoftmaxの値は変わらないので，最大値は定数として扱う
        int dimension = shape.length - 1;
        Tensor maximum = input.detach().max(dimension);
        Tensor exponentials = input.subtract(maximum.broadcastTo(shape)).exp();

        // 指数関数の値を，組ごとの和で割る
        return exponentials.divide(exponentials.sum(dimension).broadcastTo(shape));
    }
}
