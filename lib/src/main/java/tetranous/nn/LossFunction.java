package tetranous.nn;

import java.util.Objects;
import java.util.function.BinaryOperator;
import tetranous.tensor.Tensor;

/// {@summary ニューラルネットワークの出力と目的変数の値から，損失を計算する損失関数．}  
///
/// 各定数が1つの損失関数を表す．損失は[#calculate(Tensor, Tensor)]で求める．  
///
/// 各関数の定義と性質は，`docs/concepts/neural-network/loss-function.md`を参照．  
public enum LossFunction {

    /// {@summary 平均二乗誤差．}  
    ///
    /// 要素ごとの差(出力 - 目的変数の値)の2乗の総和を，要素の数で割った値である．形状`(n, m)`では`n * m`で割る．  
    ///
    /// 無限大の要素がある場合の結果は，次のとおりである．  
    ///
    /// - 同じ位置の出力と目的変数の値が，同じ符号の無限大である要素が1つでもあれば，[ArithmeticException]が投げられる  
    /// - それ以外の場合は，正の無限大になる  
    ///
    /// 差・差の2乗・差の2乗の総和のどれかが`float`の範囲を超える場合も，正の無限大になる．差の絶対値が約2.6e-23未満の要素では，差の2乗が0になる．  
    MEAN_SQUARED_ERROR(LossFunction::meanSquaredError);

    /// {@summary 出力と目的変数の値から損失を求める本体．}  
    private final BinaryOperator<Tensor> function;

    /// {@summary 本体を指定して損失関数を作る．}  
    ///
    /// @param function 出力と目的変数の値から損失を求める本体．第1引数が出力，第2引数が目的変数の値  
    LossFunction(BinaryOperator<Tensor> function) {
        this.function = function;
    }

    /// {@summary 出力と目的変数の値から，損失を計算する．}  
    ///
    /// 出力と目的変数の値の次元数は，0以上の任意の数でよい．ミニバッチでは，データの数を`n`，1つのデータの出力の数を`m`として，どちらも形状`(n, m)`である．  
    ///
    /// @param output ニューラルネットワークの出力  
    /// @param target 目的変数の値．形状が`output`と同じであること  
    /// @return 損失を要素に持つ，形状`()`のテンソル  
    /// @throws NullPointerException `output`か`target`が`null`の場合  
    /// @throws IllegalArgumentException `output`と`target`の形状が違う場合，要素が無い場合  
    /// @throws ArithmeticException 損失が定まらない場合．条件は，各定数の説明を参照  
    public Tensor calculate(Tensor output, Tensor target) {
        // 引数を検査し，損失を求める
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(target, "target");
        return this.function.apply(output, target);
    }

    /// {@summary 平均二乗誤差を求める．}  
    ///
    /// @param output ニューラルネットワークの出力  
    /// @param target 目的変数の値  
    /// @return 平均二乗誤差を要素に持つ，形状`()`のテンソル  
    /// @throws IllegalArgumentException `output`と`target`の形状が違う場合，要素が無い場合  
    /// @throws ArithmeticException 同じ位置の要素が，同じ符号の無限大である場合  
    private static Tensor meanSquaredError(Tensor output, Tensor target) {
        // 差の2乗を，すべての要素で平均する
        Tensor difference = output.subtract(target);
        return difference.multiply(difference).mean();
    }
}
