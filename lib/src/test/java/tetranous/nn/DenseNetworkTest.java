package tetranous.nn;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.random.RandomSource;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [DenseNetwork]のテスト．}  
class DenseNetworkTest {

    /// {@summary [#firstLayer()]の層に渡す，データの数が4の入力．}  
    private static final float[][] INPUT = {{1, 2, 3}, {-1, 0.5f, 0}, {0, 0, 0}, {2, -1, -0.5f}};

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 各層に指定した方法で重みを初期化し，バイアスを0にする．初期化方法の既定値はXavier初期化である．}  
    @Test
    void initializesLayersInOrder() {
        DenseLayer hidden = new DenseLayer(4, ActivationFunction.TANH);
        DenseLayer output = new DenseLayer(1, ActivationFunction.IDENTITY, WeightInitializer.HE_UNIFORM);
        RandomSource.setSeed(42);
        DenseNetwork network = new DenseNetwork(2, hidden, output);
        List<Tensor> parameters = network.getParameters();

        // 順伝播の順に，重みとバイアスを取り出す
        RandomSource.setSeed(42);
        Assertions.assertEquals(4, parameters.size());
        TestTensors.assertTensor(new int[] {4, 2},
                WeightInitializer.XAVIER_UNIFORM.initialize(2, 4).toArray(), parameters.get(0));
        TestTensors.assertTensor(new int[] {4}, new float[4], parameters.get(1));
        TestTensors.assertTensor(new int[] {1, 4},
                WeightInitializer.HE_UNIFORM.initialize(4, 1).toArray(), parameters.get(2));
        TestTensors.assertTensor(new int[] {1}, new float[1], parameters.get(3));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> parameters.set(0, parameters.get(0)));

        // 渡した層は未初期化のままなので，入力の数を変えて使える
        Assertions.assertThrows(IllegalStateException.class, hidden::inputCount);
        Assertions.assertThrows(IllegalStateException.class, output::inputCount);
        DenseNetwork other = new DenseNetwork(3, hidden, output);
        Assertions.assertArrayEquals(new int[] {4, 3}, other.getParameters().get(0).shape());
    }

    /// {@summary 入力の数と隠れ層のノードの数が0でも，初期化して順伝播できる．}  
    @Test
    void initializesEmptyLayers() {
        DenseNetwork network = new DenseNetwork(0,
                new DenseLayer(0, ActivationFunction.TANH),
                new DenseLayer(1, ActivationFunction.SIGMOID, WeightInitializer.HE_UNIFORM));
        TestTensors.assertTensor(new int[] {2, 1}, new float[] {0.5f, 0.5f}, network.forward(TestTensors.zeros(2, 0)));
    }

    /// {@summary 入力の数を指定するときは未初期化の層だけを，指定しないときは初期化済みの層だけを受け付ける．}  
    @Test
    void rejectsWrongLayerState() {
        DenseLayer layer = new DenseLayer(3, ActivationFunction.TANH);
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(layer));
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(2, layer, DenseNetworkTest.firstLayer()));
    }

    /// {@summary 入力の数が負の場合や層の指定が不正な場合は初期化できない．}  
    @Test
    void rejectsInvalidInitialization() {
        DenseLayer layer = new DenseLayer(2, ActivationFunction.TANH);
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(-1, layer));
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(2));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseNetwork(2, (DenseLayer[]) null));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseNetwork(2, layer, null));
    }

    /// {@summary パラメータの一覧か要素が`null`の場合や，個数か形状が違う場合は，どの層のパラメータも変わらない．}  
    @Test
    void rejectsInvalidParametersWithoutChangingAnyLayer() {
        DenseNetwork network = DenseNetworkTest.network();
        List<Tensor> previous = List.copyOf(network.getParameters());
        Tensor input = TestTensors.matrix(DenseNetworkTest.INPUT);
        Tensor expected = network.forward(input);

        // 最初の層の重みを変え，個数が違う一覧を渡す
        List<Tensor> values = new ArrayList<>(previous);
        values.set(0, TestTensors.zeros(2, 3));
        Assertions.assertThrows(NullPointerException.class, () -> network.setParameters(null));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.setParameters(values.subList(0, 5)));
        values.add(TestTensors.vector(1));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.setParameters(values));
        values.removeLast();

        // 最後の層のバイアスか重みだけが不正な一覧を渡す
        values.set(5, null);
        Assertions.assertThrows(NullPointerException.class, () -> network.setParameters(values));
        values.set(5, TestTensors.zeros(1, 1));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.setParameters(values));
        values.set(5, previous.get(5));
        values.set(4, TestTensors.zeros(4, 1));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.setParameters(values));

        // すべてのパラメータと順伝播の結果を更新前と比べる
        List<Tensor> actual = network.getParameters();
        for (int i = 0; i < previous.size(); i++) {
            Assertions.assertSame(previous.get(i), actual.get(i));
        }
        TestTensors.assertTensor(expected.shape(), expected.toArray(), network.forward(input));
    }

    /// {@summary ReLUを施す隠れ層と恒等関数を施す出力層で，4つのデータそれぞれのXORを，まとめて計算できる．}  
    @Test
    void computesXor() {
        DenseLayer hiddenLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1, 1}, {1, 1}}),
                TestTensors.vector(0, -1),
                ActivationFunction.RELU);
        DenseLayer outputLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1, -2}}), TestTensors.vector(0), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(hiddenLayer, outputLayer);
        Tensor input = TestTensors.matrix(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}});
        TestTensors.assertTensor(new int[] {4, 1}, new float[] {0, 1, 1, 0}, network.forward(input));
    }

    /// {@summary 入力の数・ノードの数・活性化関数が層ごとに違うとき，出力は，層を1つずつ順に計算した結果と一致する．}  
    @Test
    void matchesLayerByLayerCalculation() {
        Tensor input = TestTensors.matrix(DenseNetworkTest.INPUT);
        Tensor firstOutput = DenseNetworkTest.firstLayer().forward(input);
        Tensor secondOutput = DenseNetworkTest.secondLayer().forward(firstOutput);
        Tensor thirdOutput = DenseNetworkTest.thirdLayer().forward(secondOutput);
        TestTensors.assertTensor(
                new int[] {4, 1}, thirdOutput.toArray(), DenseNetworkTest.network().forward(input));
    }

    /// {@summary 層が1つなら，出力はその層の出力と一致する．}  
    @Test
    void singleLayerMatchesLayer() {
        Tensor input = TestTensors.matrix(DenseNetworkTest.INPUT);
        DenseLayer layer = DenseNetworkTest.firstLayer();
        DenseNetwork network = new DenseNetwork(layer);
        TestTensors.assertTensor(
                new int[] {4, 2}, layer.forward(input).toArray(), network.forward(input));
    }

    /// {@summary ミニバッチの出力の各行は，その行のデータだけを渡した出力と一致する．}  
    @Test
    void eachRowMatchesSingleRowInput() {
        DenseNetwork network = DenseNetworkTest.network();
        Tensor output = network.forward(TestTensors.matrix(DenseNetworkTest.INPUT));

        // 行ごとに，1つのデータだけを渡した出力と比べる
        for (int row = 0; row < DenseNetworkTest.INPUT.length; row++) {
            Tensor single = network.forward(TestTensors.matrix(new float[][] {DenseNetworkTest.INPUT[row]}));
            TestTensors.assertTensor(new int[] {1, 1}, new float[] {output.get(row, 0)}, single);
        }
    }

    /// {@summary データの数が0なら，出力の行の数も0である．}  
    @Test
    void acceptsEmptyMiniBatch() {
        Tensor output = DenseNetworkTest.network().forward(TestTensors.zeros(0, 3));
        TestTensors.assertTensor(new int[] {0, 1}, new float[0], output);
    }

    /// {@summary 隠れ層のノードの数が0なら，出力の各行は出力層のバイアスに活性化関数を施した値である．}  
    @Test
    void returnsActivatedOutputBiasWithoutHiddenNodes() {
        DenseLayer hiddenLayer = new DenseLayer(
                TestTensors.zeros(0, 3), TestTensors.vector(), ActivationFunction.TANH);
        DenseLayer outputLayer = new DenseLayer(
                TestTensors.zeros(2, 0), TestTensors.vector(3, -4), ActivationFunction.RELU);
        DenseNetwork network = new DenseNetwork(hiddenLayer, outputLayer);
        Tensor output = network.forward(TestTensors.matrix(DenseNetworkTest.INPUT));
        TestTensors.assertTensor(new int[] {4, 2}, new float[] {3, 0, 3, 0, 3, 0, 3, 0}, output);
    }

    /// {@summary 作るときに渡した配列の要素を後で置き換えても，出力は変わらない．}  
    @Test
    void ignoresLaterChangesToArray() {
        DenseLayer[] layers = {DenseNetworkTest.firstLayer(), DenseNetworkTest.secondLayer()};
        DenseNetwork network = new DenseNetwork(layers);
        Tensor input = TestTensors.matrix(DenseNetworkTest.INPUT);
        float[] expected = network.forward(input).toArray();
        layers[1] = new DenseLayer(TestTensors.zeros(4, 2), TestTensors.zeros(4), ActivationFunction.IDENTITY);
        TestTensors.assertTensor(new int[] {4, 4}, expected, network.forward(input));
    }

    /// {@summary 層の配列か，配列の中の層が`null`なら，作るときに[NullPointerException]を投げる．}  
    @Test
    void constructorRejectsNull() {
        Assertions.assertThrows(NullPointerException.class, () -> new DenseNetwork((DenseLayer[]) null));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseNetwork(DenseNetworkTest.firstLayer(), null));
    }

    /// {@summary 層が1つも無ければ，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsNoLayers() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork());
    }

    /// {@summary ある層のノードの数とその次の層の入力の数が違えば，作るときに，2つの層の位置と2つの数をメッセージに含む[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsMismatchedLayers() {
        DenseNetworkTest.assertConstructorRejects(
                new DenseLayer[] {DenseNetworkTest.firstLayer(), DenseNetworkTest.thirdLayer()},
                "1番目の層のノードの数2",
                "2番目の層の入力の数4");
        DenseNetworkTest.assertConstructorRejects(
                new DenseLayer[] {
                    DenseNetworkTest.firstLayer(), DenseNetworkTest.secondLayer(), DenseNetworkTest.firstLayer()
                },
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
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(TestTensors.zeros(3)));
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(TestTensors.zeros(1, 3, 1)));
    }

    /// {@summary 入力の次元1の長さと先頭の層の入力の数が違えば，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsMismatchedInputLength() {
        DenseNetwork network = DenseNetworkTest.network();
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(TestTensors.zeros(3, 2)));
    }

    /// {@summary 最後でない層の出力の要素の数が`int`の範囲を超えれば，最後の層の出力の要素の数が範囲に収まっても，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsTooManyHiddenOutputElements() {
        int length = 1 << 16;
        DenseLayer hiddenLayer = new DenseLayer(
                TestTensors.zeros(length, 0), TestTensors.zeros(length), ActivationFunction.IDENTITY);
        DenseLayer outputLayer = new DenseLayer(
                TestTensors.zeros(0, length), TestTensors.zeros(0), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(hiddenLayer, outputLayer);
        Assertions.assertThrows(IllegalArgumentException.class, () -> network.forward(TestTensors.zeros(length, 0)));
    }

    /// {@summary 2番目の層の計算の途中で0と無限大の積が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsProductOfZeroAndInfinityInSecondLayer() {
        DenseLayer firstLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1}}), TestTensors.zeros(1), ActivationFunction.IDENTITY);
        DenseLayer secondLayer = new DenseLayer(
                TestTensors.zeros(1, 1), TestTensors.zeros(1), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(firstLayer, secondLayer);
        Tensor input = TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY}});

        // 1番目の層だけなら計算でき，2番目の層まで計算すると例外になることを確かめる
        TestTensors.assertTensor(
                new int[] {1, 1}, new float[] {Float.POSITIVE_INFINITY}, firstLayer.forward(input));
        Assertions.assertThrows(ArithmeticException.class, () -> network.forward(input));
    }

    /// {@summary 2番目の層の計算の途中で正の無限大と負の無限大の和が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsSumOfOppositeInfinitiesInSecondLayer() {
        DenseLayer firstLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1}, {-1}}), TestTensors.zeros(2), ActivationFunction.IDENTITY);
        DenseLayer secondLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1, 1}}), TestTensors.zeros(1), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(firstLayer, secondLayer);
        Tensor input = TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY}});

        // 1番目の層だけなら計算でき，2番目の層まで計算すると例外になることを確かめる
        TestTensors.assertTensor(
                new int[] {1, 2},
                new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY},
                firstLayer.forward(input));
        Assertions.assertThrows(ArithmeticException.class, () -> network.forward(input));
    }

    /// {@summary 層の配列から多層パーセプトロンを作ると，指定した文字列をすべてメッセージに含む[IllegalArgumentException]を投げることを確かめる．}  
    ///
    /// @param layers 層の配列  
    /// @param messageParts メッセージに含まれる文字列  
    private static void assertConstructorRejects(DenseLayer[] layers, String... messageParts) {
        IllegalArgumentException exception =
                Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseNetwork(layers));

        // 文字列ごとに，メッセージに含まれることを確かめる
        for (String part : messageParts) {
            Assertions.assertTrue(exception.getMessage().contains(part), exception.getMessage());
        }
    }

    /// {@summary 入力の数が3，ノードの数が2の層を作る．}  
    ///
    /// @return 作った層  
    private static DenseLayer firstLayer() {
        return new DenseLayer(
                TestTensors.matrix(new float[][] {{0.5f, -1, 0.25f}, {-0.75f, 0.5f, 1}}),
                TestTensors.vector(0.5f, -0.25f),
                ActivationFunction.TANH);
    }

    /// {@summary 入力の数が2，ノードの数が4の層を作る．}  
    ///
    /// @return 作った層  
    private static DenseLayer secondLayer() {
        return new DenseLayer(
                TestTensors.matrix(new float[][] {{1, -1}, {0.5f, 2}, {-1.5f, 0.25f}, {-0.5f, -1}}),
                TestTensors.vector(0.25f, -0.5f, 1, 0.75f),
                ActivationFunction.RELU);
    }

    /// {@summary 入力の数が4，ノードの数が1の層を作る．}  
    ///
    /// @return 作った層  
    private static DenseLayer thirdLayer() {
        return new DenseLayer(
                TestTensors.matrix(new float[][] {{1, -0.5f, 0.75f, -1.25f}}),
                TestTensors.vector(0.5f),
                ActivationFunction.SIGMOID);
    }

    /// {@summary [#firstLayer()]・[#secondLayer()]・[#thirdLayer()]の層を順に重ねた多層パーセプトロンを作る．}  
    ///
    /// @return 作った多層パーセプトロン  
    private static DenseNetwork network() {
        return new DenseNetwork(
                DenseNetworkTest.firstLayer(), DenseNetworkTest.secondLayer(), DenseNetworkTest.thirdLayer());
    }
}
