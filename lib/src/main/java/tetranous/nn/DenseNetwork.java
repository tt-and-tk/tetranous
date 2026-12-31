package tetranous.nn;

import java.util.ArrayList;
import java.util.Arrays;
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
    private List<DenseLayer> layers;

    /// {@summary 入力の数を指定して多層パーセプトロンを作る．}  
    ///
    /// ネットワークを作るときに，先頭の層から順に重みを初期化する．初期化には各層で指定した方法を使う．  
    /// 渡された層は未初期化のまま残る．ネットワークの各層の重みとバイアスは独立変数である．バイアスの初期値はすべて0である．  
    ///
    /// @param inputCount 先頭の層の入力の数`k`(0以上)  
    /// @param layers 計算する順に並べた1つ以上の未初期化の全結合層  
    /// @throws NullPointerException `layers`か，`layers`の中の層が`null`の場合  
    /// @throws IllegalArgumentException 入力の数が負の場合，層が無い場合，初期化済みの層がある場合，どれかの層の重みの要素の数が`int`の範囲を超える場合  
    /// @throws IllegalStateException デバイスが設定されていない場合  
    public DenseNetwork(int inputCount, DenseLayer... layers) {
        this.layers = DenseNetwork.createLayers(inputCount, List.of(layers));
    }

    /// {@summary 入力の数を先頭の層から順に決めて各層を初期化する．}  
    ///
    /// @param inputCount 先頭の層の入力の数(0以上)  
    /// @param layers 計算する順に並べた1つ以上の未初期化の全結合層  
    /// @return 初期化済みの層の一覧  
    /// @throws IllegalArgumentException 入力の数が負の場合，層が無い場合，初期化済みの層がある場合，どれかの層の重みの要素の数が`int`の範囲を超える場合  
    /// @throws IllegalStateException デバイスが設定されていない場合  
    private static List<DenseLayer> createLayers(int inputCount, List<DenseLayer> layers) {
        // 層が1つも無ければ，例外を投げる
        if (layers.isEmpty()) {
            throw new IllegalArgumentException("層が1つも無い");
        }

        // 初期化済みの層があれば，乱数を使う前に例外を投げる
        for (DenseLayer layer : layers) {
            if (layer.isInitialized()) {
                throw new IllegalArgumentException("初期化済みの層がある");
            }
        }

        // 各層のノードの数を次の層の入力の数にする
        List<DenseLayer> initializedLayers = new ArrayList<>(layers.size());
        for (DenseLayer layer : layers) {
            initializedLayers.add(layer.initialized(inputCount));
            inputCount = layer.nodeCount();
        }

        return List.copyOf(initializedLayers);
    }

    /// {@summary 初期化済みの全結合層を重ねて多層パーセプトロンを作る．}  
    ///
    /// 例えば，テストで手計算と勾配を比べるときは，`new DenseNetwork(hiddenLayer, outputLayer)`で指定した層のテンソルをそのまま使える．定数で指定したパラメータを学習するには，最初の順伝播の前に`network.setParameters(network.getParameters())`で独立変数にする．通常の学習には[#DenseNetwork(int, DenseLayer...)]を使う．  
    ///
    /// 全結合層を配列で渡した場合，作った後に配列の要素を置き換えても，多層パーセプトロンは変わらない．  
    ///
    /// @param layers 計算する順に並べた1つ以上の全結合層．ある層のノードの数は，その次の層の入力の数と等しい  
    /// @throws NullPointerException `layers`か，`layers`の中の層が`null`の場合  
    /// @throws IllegalArgumentException `layers`が空の場合，未初期化の層がある場合，ある層のノードの数とその次の層の入力の数が違う場合  
    DenseNetwork(DenseLayer... layers) {
        Objects.requireNonNull(layers, "layers");
        List<DenseLayer> copiedLayers = List.of(layers);

        // 層が1つも無ければ，例外を投げる
        if (copiedLayers.isEmpty()) {
            throw new IllegalArgumentException("層が1つも無い");
        }

        // 未初期化の層があれば，例外を投げる
        for (DenseLayer layer : copiedLayers) {
            if (!layer.isInitialized()) {
                throw new IllegalArgumentException("未初期化の層がある");
            }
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

    /// {@summary 順伝播に使うパラメータを取得する．}  
    ///
    /// 一覧の各テンソルは不変である．パラメータが独立変数の場合，逆伝播にこの一覧を渡すと，同じ順に各パラメータについての勾配が得られる．  
    ///
    /// @return 先頭の層から各層の重み，バイアスの順に並べた変更できない一覧  
    public List<Tensor> getParameters() {
        // 各層の重みとバイアスを順に加える
        List<Tensor> parameters = new ArrayList<>();
        for (DenseLayer layer : this.layers) {
            parameters.add(layer.getWeight());
            parameters.add(layer.getBias());
        }

        return List.copyOf(parameters);
    }

    /// {@summary すべてのパラメータを新しい独立変数に置き換える．}  
    ///
    /// 同じテンソルを複数の位置に渡しても，位置ごとに別の独立変数になる．例外を投げた場合，どのパラメータも変わらない．  
    ///
    /// @param parameters [#getParameters()]と同じ順で，各位置の形状が同じパラメータの一覧  
    /// @throws NullPointerException `parameters`か，一覧の中のテンソルが`null`の場合  
    /// @throws IllegalArgumentException パラメータの数が違う場合，対応するパラメータの形状が違う場合  
    public void setParameters(List<Tensor> parameters) {
        List<Tensor> values = List.copyOf(parameters);
        List<Tensor> current = this.getParameters();

        // パラメータの数が違えば，例外を投げる
        if (values.size() != current.size()) {
            throw new IllegalArgumentException("パラメータの数" + values.size() + "が" + current.size() + "と違う");
        }

        // 各位置で更新前後の形状が違えば，例外を投げる
        for (int i = 0; i < current.size(); i++) {
            int[] shape = current.get(i).shape();
            int[] newShape = values.get(i).shape();
            if (!Arrays.equals(shape, newShape)) {
                throw new IllegalArgumentException(
                        (i + 1) + "番目のパラメータの形状" + Arrays.toString(newShape) + "が"
                                + Arrays.toString(shape) + "と違う");
            }
        }

        // すべての層を作ってから一覧を置き換える
        List<DenseLayer> updated = new ArrayList<>(this.layers.size());
        for (int i = 0; i < this.layers.size(); i++) {
            updated.add(this.layers.get(i).withParameters(values.get(2 * i), values.get(2 * i + 1)));
        }

        this.layers = List.copyOf(updated);
    }

    /// {@summary ミニバッチの入力に対する出力を計算する．}  
    ///
    /// @param input 形状`(n, k)`の入力  
    /// @return 形状`(n, m)`の出力  
    /// @throws NullPointerException `input`が`null`の場合  
    /// @throws IllegalArgumentException `input`の次元数が2でない場合，`input`の次元1の長さと先頭の層の入力の数が違う場合，どれかの層の出力の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException どれかの層の計算の途中で，0と無限大の積か，正の無限大と負の無限大の和が生じる場合，どれかの層の活性化関数の値が定まらない場合(条件は[ActivationFunction]の各定数の説明を参照)  
    public Tensor forward(Tensor input) {
        Tensor output = input;

        // 各層の出力を次の層の入力にして，先頭の層から順に計算する
        for (DenseLayer layer : this.layers) {
            output = layer.forward(output);
        }

        return output;
    }
}
