package tetranous.nn;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [DenseNetwork]のテスト．}  
class DenseNetworkTest {

    /// {@summary 入力の数が3，ノードの数が2の層．}  
    private static final DenseLayer FIRST_LAYER = new DenseLayer(
            DenseLayerTest.matrix(new float[][] {{0.5f, -1, 0.25f}, {-0.75f, 0.5f, 1}}),
            DenseLayerTest.vector(0.5f, -0.25f),
            ActivationFunction.TANH);

    /// {@summary 入力の数が2，ノードの数が4の層．}  
    private static final DenseLayer SECOND_LAYER = new DenseLayer(
            DenseLayerTest.matrix(new float[][] {{1, -1}, {0.5f, 2}, {-1.5f, 0.25f}, {-0.5f, -1}}),
            DenseLayerTest.vector(0.25f, -0.5f, 1, 0.75f),
            ActivationFunction.RELU);

    /// {@summary 入力の数が4，ノードの数が1の層．}  
    private static final DenseLayer THIRD_LAYER = new DenseLayer(
            DenseLayerTest.matrix(new float[][] {{1, -0.5f, 0.75f, -1.25f}}),
            DenseLayerTest.vector(0.5f),
            ActivationFunction.SIGMOID);

    /// {@summary [#FIRST_LAYER]に渡す，データの数が4の入力．}  
    private static final float[][] INPUT = {{1, 2, 3}, {-1, 0.5f, 0}, {0, 0, 0}, {2, -1, -0.5f}};

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary ReLUを施す中間層と恒等関数を施す出力層で，4つのデータそれぞれのXORを，まとめて計算できる．}  
    @Test
    void computesXor() {
        DenseLayer hiddenLayer = new DenseLayer(
                DenseLayerTest.matrix(new float[][] {{1, 1}, {1, 1}}),
                DenseLayerTest.vector(0, -1),
                ActivationFunction.RELU);
        DenseLayer outputLayer = new DenseLayer(
                DenseLayerTest.matrix(new float[][] {{1, -2}}), DenseLayerTest.vector(0), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(List.of(hiddenLayer, outputLayer));
        Tensor input = DenseLayerTest.matrix(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}});
        DenseLayerTest.assertTensor(new int[] {4, 1}, new float[] {0, 1, 1, 0}, network.forward(input));
    }

    /// {@summary 大きさと活性化関数が層ごとに違うとき，出力は，層を1つずつ順に計算した結果と一致する．}  
    @Test
    void matchesLayerByLayerCalculation() {
        Tensor input = DenseLayerTest.matrix(DenseNetworkTest.INPUT);
        Tensor firstOutput = DenseNetworkTest.FIRST_LAYER.forward(input);
        Tensor secondOutput = DenseNetworkTest.SECOND_LAYER.forward(firstOutput);
        Tensor thirdOutput = DenseNetworkTest.THIRD_LAYER.forward(secondOutput);
        DenseLayerTest.assertTensor(
                new int[] {4, 1}, thirdOutput.toArray(), DenseNetworkTest.network().forward(input));
    }

    /// {@summary 層が1つなら，出力はその層の出力と一致する．}  
    @Test
    void singleLayerMatchesLayer() {
        Tensor input = DenseLayerTest.matrix(DenseNetworkTest.INPUT);
        DenseNetwork network = new DenseNetwork(List.of(DenseNetworkTest.FIRST_LAYER));
        DenseLayerTest.assertTensor(
                new int[] {4, 2}, DenseNetworkTest.FIRST_LAYER.forward(input).toArray(), network.forward(input));
    }

    /// {@summary ミニバッチの出力の各行は，その行のデータだけを渡した出力と一致する．}  
    @Test
    void eachRowMatchesSingleRowInput() {
        DenseNetwork network = DenseNetworkTest.network();
        Tensor output = network.forward(DenseLayerTest.matrix(DenseNetworkTest.INPUT));

        // 行ごとに，1つのデータだけを渡した出力と比べる
        for (int row = 0; row < DenseNetworkTest.INPUT.length; row++) {
            Tensor single = network.forward(DenseLayerTest.matrix(new float[][] {DenseNetworkTest.INPUT[row]}));
            DenseLayerTest.assertTensor(new int[] {1, 1}, new float[] {output.get(row, 0)}, single);
        }
    }

    /// {@summary データの数が0なら，出力の行の数も0である．}  
    @Test
    void acceptsEmptyMiniBatch() {
        Tensor output = DenseNetworkTest.network().forward(DenseLayerTest.zeros(0, 3));
        DenseLayerTest.assertTensor(new int[] {0, 1}, new float[0], output);
    }

    /// {@summary 作るときに渡したリストを後で変えても，出力は変わらない．}  
    @Test
    void ignoresLaterChangesToList() {
        List<DenseLayer> layers = new ArrayList<>(List.of(DenseNetworkTest.FIRST_LAYER, DenseNetworkTest.SECOND_LAYER));
        DenseNetwork network = new DenseNetwork(layers);
        Tensor input = DenseLayerTest.matrix(DenseNetworkTest.INPUT);
        float[] expected = network.forward(input).toArray();
        layers.add(DenseNetworkTest.THIRD_LAYER);
        DenseLayerTest.assertTensor(new int[] {4, 4}, expected, network.forward(input));
    }

    /// {@summary 層のリストか，リストの中の層が`null`なら，作るときに[NullPointerException]を投げる．}  
    @Test
    void constructorRejectsNull() {
        List<DenseLayer> layers = Arrays.asList(DenseNetworkTest.FIRST_LAYER, null);
        Assertions.assertThrows(NullPointerException.class, () -> new DenseNetwork(null));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseNetwork(layers));
    }

    /// {@summary 層が1つも無ければ，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsNoLayers() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(List.of()));
    }

    /// {@summary ある層のノードの数とその次の層の入力の数が違えば，作るときに，2つの層の位置と2つの数をメッセージに含む[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsMismatchedLayers() {
        DenseNetworkTest.assertConstructorRejects(
                List.of(DenseNetworkTest.FIRST_LAYER, DenseNetworkTest.THIRD_LAYER),
                "1番目の層のノードの数2",
                "2番目の層の入力の数4");
        DenseNetworkTest.assertConstructorRejects(
                List.of(DenseNetworkTest.FIRST_LAYER, DenseNetworkTest.SECOND_LAYER, DenseNetworkTest.FIRST_LAYER),
                "2番目の層のノードの数4",
                "3番目の層の入力の数3");
    }

    /// {@summary 入力が`null`なら，[NullPointerException]を投げる．}  
    @Test
    void forwardRejectsNull() {
        DenseNetwork network = DenseNetworkTest.network();
        Assertions.assertThrows(NullPointerException.class, () -> network.forward(null));
    }

    /// {@summary 入力の次元数が2でなければ，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsInputThatIsNotMatrix() {
        DenseNetwork network = DenseNetworkTest.network();
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(DenseLayerTest.zeros(3)));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(DenseLayerTest.zeros(1, 3, 1)));
    }

    /// {@summary 入力の次元1の長さと先頭の層の入力の数が違えば，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsMismatchedInputLength() {
        DenseNetwork network = DenseNetworkTest.network();
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(DenseLayerTest.zeros(3, 2)));
    }

    /// {@summary 最後でない層の出力の要素の数が`int`の範囲を超えれば，最後の層の出力の要素の数が範囲に収まっても，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsTooManyHiddenOutputElements() {
        int length = 1 << 16;
        DenseLayer hiddenLayer = new DenseLayer(
                DenseLayerTest.zeros(length, 0), DenseLayerTest.zeros(length), ActivationFunction.IDENTITY);
        DenseLayer outputLayer = new DenseLayer(
                DenseLayerTest.zeros(0, length), DenseLayerTest.zeros(0), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(List.of(hiddenLayer, outputLayer));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(DenseLayerTest.zeros(length, 0)));
    }

    /// {@summary 2番目の層の計算の途中で0と無限大の積が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsProductOfZeroAndInfinityInSecondLayer() {
        DenseLayer firstLayer = new DenseLayer(
                DenseLayerTest.matrix(new float[][] {{1}}), DenseLayerTest.zeros(1), ActivationFunction.IDENTITY);
        DenseLayer secondLayer = new DenseLayer(
                DenseLayerTest.zeros(1, 1), DenseLayerTest.zeros(1), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(List.of(firstLayer, secondLayer));
        Tensor input = DenseLayerTest.matrix(new float[][] {{Float.POSITIVE_INFINITY}});

        // 1番目の層だけなら計算でき，2番目の層まで計算すると例外になることを確かめる
        DenseLayerTest.assertTensor(
                new int[] {1, 1}, new float[] {Float.POSITIVE_INFINITY}, firstLayer.forward(input));
        Assertions.assertThrows(ArithmeticException.class, () -> network.forward(input));
    }

    /// {@summary 層のリストから多層パーセプトロンを作ると，指定した文字列をすべてメッセージに含む[IllegalArgumentException]を投げることを確かめる．}  
    ///
    /// @param layers 層のリスト  
    /// @param messageParts メッセージに含まれる文字列  
    private static void assertConstructorRejects(List<DenseLayer> layers, String... messageParts) {
        IllegalArgumentException exception =
                Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(layers));

        // 文字列ごとに，メッセージに含まれることを確かめる
        for (String part : messageParts) {
            Assertions.assertTrue(exception.getMessage().contains(part), exception.getMessage());
        }
    }

    /// {@summary [#FIRST_LAYER]・[#SECOND_LAYER]・[#THIRD_LAYER]を順に重ねた多層パーセプトロンを作る．}  
    ///
    /// @return 作った多層パーセプトロン  
    private static DenseNetwork network() {
        return new DenseNetwork(List.of(
                DenseNetworkTest.FIRST_LAYER, DenseNetworkTest.SECOND_LAYER, DenseNetworkTest.THIRD_LAYER));
    }
}
