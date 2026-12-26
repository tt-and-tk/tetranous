package tetranous.nn;

import java.util.List;
import tetranous.tensor.Tensor;

/// {@summary 最適化手法．}  
///
/// 1つのオブジェクトを繰り返し使うときは，[#update(List, List)]に渡す2つの一覧の同じ位置に，同じパラメータの今の値とその勾配を毎回入れる．  
///
/// 理論と一覧の作り方は，`docs/concepts/neural-network/optimizer.md`を参照．  
public interface Optimizer {

    /// {@summary パラメータを1回更新した後の値を新しい一覧で返す．}  
    ///
    /// 2つの一覧の同じ位置にあるパラメータと勾配を組にして使う．組になるパラメータと勾配は形状が同じである．形状は組ごとに違ってよく，次元数は0以上の任意の数でよい．要素を持たないテンソルも渡せる．  
    ///
    /// 自動微分を使うときは，パラメータの今の値を定数として`parameters`に渡す．独立変数だけを持っている場合は，[Tensor#detach()]で定数にできる．[Tensor#backward(List)]で求めた勾配を同じ順に並べて`gradients`に渡す．更新後の各値から[Tensor#withGradient()]で次の順伝播に使う独立変数を作る．  
    ///
    /// @param parameters パラメータの今の値の一覧．空でもよい  
    /// @param gradients 各パラメータについての損失の勾配の一覧．長さが`parameters`と同じであること  
    /// @return 更新後のパラメータを`parameters`と同じ順に並べた，変更できない一覧．`parameters`が空なら，空の一覧  
    /// @throws NullPointerException `parameters`か`gradients`が`null`の場合，一覧の中に`null`がある場合  
    /// @throws IllegalArgumentException 2つの一覧の長さが違う場合，組になるパラメータと勾配の形状が違う場合  
    List<Tensor> update(List<Tensor> parameters, List<Tensor> gradients);
}
