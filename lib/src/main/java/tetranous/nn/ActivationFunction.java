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
    /// 数値計算の性質は，[Tensor#sigmoid()]を参照．  
    SIGMOID(Tensor::sigmoid),

    /// {@summary tanh(双曲線正接関数)．}  
    ///
    /// 数値計算の性質は，[Tensor#tanh()]を参照．  
    TANH(Tensor::tanh),

    /// {@summary ReLU．}  
    ///
    /// 数値計算の性質は，[Tensor#relu()]を参照．  
    RELU(Tensor::relu);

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
}
