package tetranous.nn;

import java.util.Arrays;
import java.util.Objects;
import java.util.function.BinaryOperator;
import tetranous.tensor.Tensor;

/// {@summary ニューラルネットワークの出力と目的変数の値から，損失を計算する損失関数．}  
///
/// 各定数が1つの損失関数を表す．損失は[#apply(Tensor, Tensor)]で求める．  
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
    ///
    /// 出力と目的変数の値の次元数は，0以上の任意の数でよい．  
    MEAN_SQUARED_ERROR(LossFunction::meanSquaredError),

    /// {@summary 交差エントロピー．}  
    ///
    /// 出力は各クラスに属する確率，目的変数の値はクラスごとの確率であり，どちらも最後の次元にクラスを並べる．クラスが1つに決まっているデータの目的変数の値は，そのクラスの要素を1，ほかの要素を0にする(one-hotベクトル)．  
    ///
    /// 1件のデータの損失は，クラスごとの`-(目的変数の値) * log(出力)`の和である．全体の損失は，データごとの損失の平均である．データの数は，要素の数を最後の次元の長さで割った値である．  
    ///
    /// 次のことは確かめないので，呼び出し側が満たす．  
    ///
    /// - 出力の要素が0以上1以下である  
    /// - 目的変数の値が確率になっている  
    ///
    /// 目的変数の値は定数として扱うので，目的変数の値についての勾配は0になる．  
    ///
    /// 出力が0か負の場合の結果は，次のとおりである．  
    ///
    /// - 目的変数の値が0のクラスの出力は，0でも損失に影響せず，その出力についての勾配は0になる  
    /// - 目的変数の値が正のクラスの出力が0なら，損失は正の無限大になる．この損失から[ActivationFunction#SOFTMAX]の入力まで逆伝播すると，[ArithmeticException]が投げられる  
    /// - 目的変数の値が正のクラスの出力が負なら，[ArithmeticException]が投げられる  
    ///
    /// 目的変数の値が正のクラスの出力が0でなくても，0に近すぎると，出力についての勾配が`float`の範囲を超え，[ActivationFunction#SOFTMAX]の入力までの逆伝播で[ArithmeticException]が投げられる．データが1件なら，そのクラスの[ActivationFunction#SOFTMAX]の入力が，組の最大値より約88以上小さいときに投げられうる．データの数が多いほど，この例外が投げられ始める差は大きくなり，出力が0に丸められる差(約104)に近づく．  
    ///
    /// 形状`()`のテンソルには，[IllegalArgumentException]が投げられる．  
    CROSS_ENTROPY(LossFunction::crossEntropy);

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
    /// ミニバッチでは，データの数を`n`，1つのデータの出力の数を`m`として，出力も目的変数の値も形状`(n, m)`である．ほかに使える次元数は，各定数の説明を参照．  
    ///
    /// @param output ニューラルネットワークの出力  
    /// @param target 目的変数の値．形状が`output`と同じであること  
    /// @return 損失を要素に持つ，形状`()`のテンソル  
    /// @throws NullPointerException `output`か`target`が`null`の場合  
    /// @throws IllegalArgumentException `output`と`target`の形状が違う場合，要素が無い場合，損失関数が扱えない次元数の場合  
    /// @throws ArithmeticException 損失が定まらない場合．条件は，各定数の説明を参照  
    public Tensor apply(Tensor output, Tensor target) {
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

    /// {@summary 交差エントロピーを求める．}  
    ///
    /// @param output 各クラスに属する確率  
    /// @param target クラスごとの確率で表した目的変数の値  
    /// @return 交差エントロピーを要素に持つ，形状`()`のテンソル  
    /// @throws IllegalArgumentException `output`と`target`の形状が違う場合，要素が無い場合，形状が`()`の場合  
    /// @throws ArithmeticException 目的変数の値が正のクラスの出力が負の場合  
    private static Tensor crossEntropy(Tensor output, Tensor target) {
        int[] shape = output.shape();

        // 形状が違えば，例外を投げる
        if (!Arrays.equals(shape, target.shape())) {
            throw new IllegalArgumentException(
                    "出力の形状" + Arrays.toString(shape) + "と目的変数の値の形状" + Arrays.toString(target.shape()) + "が違う");
        }

        // クラスを並べる次元が無いか，要素が無ければ，例外を投げる
        if (shape.length == 0 || Arrays.stream(shape).anyMatch(length -> length == 0)) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(shape) + "のテンソルの交差エントロピーは求められない");
        }

        // 目的変数の値が0の要素では，0と負の無限大の積が生じないように，出力の代わりに1を使って対数を0にする
        Tensor constantTarget = target.detach();
        Tensor used = constantTarget.map(t -> t == 0 ? 0 : 1, (t, gradient) -> 0);
        Tensor unused = constantTarget.map(t -> t == 0 ? 1 : 0, (t, gradient) -> 0);
        Tensor logarithm = output.multiply(used).add(unused).log();

        // 損失が0のときに-0にならないように，和を0から引いて符号を反転し，データの数で割る
        Tensor sum = constantTarget.multiply(logarithm).sum();
        int dataCount = Arrays.stream(shape).limit(shape.length - 1).reduce(1, (a, b) -> a * b);
        return Tensor.scalar(0).subtract(sum).divide(Tensor.scalar(dataCount));
    }
}
