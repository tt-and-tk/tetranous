package tetranous.nn;

import java.util.List;
import java.util.Objects;
import tetranous.tensor.Tensor;

/// {@summary 多層パーセプトロン．}  
///
/// 1つ以上の全結合層を，計算する順に重ねたネットワークである．ノードの数と活性化関数は，層ごとに自由に決められる．2番目以降の層の入力の数は，前の層のノードの数と等しい．  
///
/// 先頭の層の入力の数を`k`，最後の層のノードの数を`m`，ミニバッチのデータの数を`n`とする．`k`・`m`・`n`は，どれも0以上である．  
///
/// 理論は，`docs/concepts/neural-network/dense-network.md`を参照．  
public final class DenseNetwork {

    /// {@summary 計算する順に並べた全結合層．}  
    private final List<DenseLayer> layers;

    /// {@summary 全結合層を計算する順に重ねて，多層パーセプトロンを作る．}  
    ///
    /// 全結合層を配列で渡した場合，作った後に配列の要素を置き換えても，多層パーセプトロンは変わらない．  
    ///
    /// @param layers 計算する順に並べた1つ以上の全結合層．ある層のノードの数は，その次の層の入力の数と等しい  
    /// @throws NullPointerException `layers`か，`layers`の中の層が`null`の場合  
    /// @throws IllegalArgumentException `layers`が空の場合，ある層のノードの数とその次の層の入力の数が違う場合  
    public DenseNetwork(DenseLayer... layers) {
        Objects.requireNonNull(layers, "layers");
        List<DenseLayer> copiedLayers = List.of(layers);

        // 層が1つも無ければ，例外を投げる
        if (copiedLayers.isEmpty()) {
            throw new IllegalArgumentException("層が1つも無い");
        }

        // 隣り合う2つの層ごとに，前の層のノードの数と次の層の入力の数が違えば，例外を投げる
        for (int i = 1; i < copiedLayers.size(); i++) {
            int nodeCount = copiedLayers.get(i - 1).nodeCount();
            int inputCount = copiedLayers.get(i).inputCount();
            if (nodeCount != inputCount) {
                throw new IllegalArgumentException(
                        i + "番目の層のノードの数" + nodeCount + "と，" + (i + 1) + "番目の層の入力の数" + inputCount
                                + "が違う");
            }
        }

        this.layers = copiedLayers;
    }

    /// {@summary ミニバッチの入力に対する出力を計算する．}  
    ///
    /// @param input 形状`(n, k)`の入力  
    /// @return 形状`(n, m)`の出力  
    /// @throws NullPointerException `input`が`null`の場合  
    /// @throws IllegalArgumentException `input`の次元数が2でない場合，`input`の次元1の長さと先頭の層の入力の数が違う場合，どれかの層の出力の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException どれかの層の計算の途中で，0と無限大の積か，正の無限大と負の無限大の和が生じる場合  
    public Tensor forward(Tensor input) {
        Tensor output = input;

        // 各層の出力を次の層の入力にして，先頭の層から順に計算する
        for (DenseLayer layer : this.layers) {
            output = layer.forward(output);
        }

        return output;
    }
}
