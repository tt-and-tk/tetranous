package tetranous.nn;

import java.util.List;
import tetranous.tensor.Tensor;

/// {@summary 勾配を使ってパラメータを更新し，損失を小さくする最適化手法．}  
///
/// パラメータは，学習で調整する数値で，重みとバイアスの総称である．[#update(List, List)]に渡す一覧では，1つの層の重みや1つの層のバイアスのように，まとまりごとに1つのテンソルにして並べる．その1つのテンソルも，パラメータと呼ぶ．  
///
/// 1つのオブジェクトを繰り返し使うときは，一覧の同じ位置に，毎回，同じパラメータの今の値とその勾配を入れる．  
public interface Optimizer {

    /// {@summary パラメータを1回更新した後の値を，新しい一覧で返す．}  
    ///
    /// 2つの一覧の同じ位置にあるパラメータと勾配を組にして使う．組になるパラメータと勾配は，形状が同じである．形状は組ごとに違ってよく，次元数は0以上の任意の数でよい．要素を持たないテンソルも渡せる．  
    ///
    /// @param parameters パラメータの今の値の一覧．空でもよい  
    /// @param gradients 損失の，各パラメータについての勾配の一覧．長さが`parameters`と同じであること  
    /// @return 更新後のパラメータを`parameters`と同じ順に並べた，変更できない一覧．`parameters`が空なら，空の一覧  
    /// @throws NullPointerException `parameters`か`gradients`が`null`の場合，一覧の中に`null`がある場合  
    /// @throws IllegalArgumentException 2つの一覧の長さが違う場合，組になるパラメータと勾配の形状が違う場合  
    /// @throws ArithmeticException 更新後の値が定まらない要素がある場合．条件は，各手法の説明を参照  
    List<Tensor> update(List<Tensor> parameters, List<Tensor> gradients);
}
