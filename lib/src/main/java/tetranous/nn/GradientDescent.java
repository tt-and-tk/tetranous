package tetranous.nn;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import tetranous.tensor.Tensor;

/// {@summary 勾配と逆の向きにパラメータを動かす最適化手法である，勾配降下法．}  
///
/// 理論は，`docs/concepts/math/gradient-descent.md`を参照．  
public final class GradientDescent implements Optimizer {

    /// {@summary 学習率．}  
    private final float learningRate;

    /// {@summary 学習率を指定して勾配降下法を作る．}  
    ///
    /// @param learningRate 学習率．1回の更新で，勾配の何倍だけ動かすかを表す，0より大きい有限の値  
    /// @throws IllegalArgumentException `learningRate`が0以下・無限大・NaNのどれかの場合  
    public GradientDescent(float learningRate) {
        // 学習率が0より大きい有限の値でなければ，例外を投げる．NaNは有限でない値に含まれる
        if (!Float.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("学習率" + learningRate + "が，0より大きい有限の値でない");
        }

        this.learningRate = learningRate;
    }

    /// {@summary パラメータを1回更新した後の値を，新しい一覧で返す．}  
    ///
    /// 更新後の値は，要素ごとに`パラメータ - 学習率 * 勾配`で計算する．  
    ///
    /// `学習率 * 勾配`か更新後の値が`float`の範囲を超えると，その値は無限大になる．パラメータが有限で`学習率 * 勾配`が無限大の要素では，更新後の値は，`学習率 * 勾配`と逆の符号の無限大になる．  
    ///
    /// @param parameters パラメータの今の値の一覧．空でもよい  
    /// @param gradients 損失の，各パラメータについての勾配の一覧．長さが`parameters`と同じであること  
    /// @return 更新後のパラメータを`parameters`と同じ順に並べた，変更できない一覧．`parameters`が空なら，空の一覧  
    /// @throws NullPointerException `parameters`か`gradients`が`null`の場合，一覧の中に`null`がある場合  
    /// @throws IllegalArgumentException 2つの一覧の長さが違う場合，組になるパラメータと勾配の形状が違う場合  
    /// @throws ArithmeticException パラメータと`学習率 * 勾配`が，同じ符号の無限大である要素がある場合  
    @Override
    public List<Tensor> update(List<Tensor> parameters, List<Tensor> gradients) {
        // 一覧を複製する．一覧か，一覧の中のテンソルがnullなら，ここで例外が投げられる
        List<Tensor> copiedParameters = List.copyOf(parameters);
        List<Tensor> copiedGradients = List.copyOf(gradients);

        // 2つの一覧の長さが違えば，例外を投げる
        if (copiedParameters.size() != copiedGradients.size()) {
            throw new IllegalArgumentException(
                    "パラメータの一覧の長さ" + copiedParameters.size() + "と，勾配の一覧の長さ" + copiedGradients.size()
                            + "が違う");
        }

        // 組ごとに，学習率と勾配の積をパラメータから引く
        Tensor scalarLearningRate = Tensor.scalar(this.learningRate);
        List<Tensor> updatedParameters = new ArrayList<>(copiedParameters.size());
        for (int i = 0; i < copiedParameters.size(); i++) {
            Tensor gradient = copiedGradients.get(i);
            Tensor change = scalarLearningRate.broadcastTo(gradient.shape()).multiply(gradient);
            updatedParameters.add(copiedParameters.get(i).subtract(change));
        }

        return Collections.unmodifiableList(updatedParameters);
    }
}
