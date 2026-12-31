package tetranous.nn;

import java.util.function.DoubleUnaryOperator;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [DenseLayer]のテスト．}  
class DenseLayerTest {

    /// {@summary `double`で計算した正解の値との差として許す絶対誤差．}  
    private static final double TOLERANCE = 1e-6;

    /// {@summary 論理演算の値(0か1)との差として許す絶対誤差．}  
    private static final float LOGIC_TOLERANCE = 1e-4f;

    /// {@summary 入力の数が3，ノードの数が2の層の重み．}  
    private static final float[][] WEIGHT = {{0.5f, -1, 0.25f}, {-0.75f, 0.5f, 1}};

    /// {@summary [#WEIGHT]と組み合わせるバイアス．}  
    private static final float[] BIAS = {0.5f, -0.25f};

    /// {@summary [#WEIGHT]の層に渡す，データの数が4の入力．}  
    private static final float[][] INPUT = {{1, 2, 3}, {-1, 0.5f, 0}, {0, 0, 0}, {2, -1, -0.5f}};

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 初期化前はノードの数だけを取得でき，順伝播はできない．}  
    @Test
    void requiresInitialization() {
        DenseLayer layer = new DenseLayer(2, ActivationFunction.TANH);
        Assertions.assertEquals(2, layer.nodeCount());
        Assertions.assertThrows(IllegalStateException.class, layer::inputCount);
        Assertions.assertThrows(IllegalStateException.class, layer::getWeight);
        Assertions.assertThrows(IllegalStateException.class, layer::getBias);
        Assertions.assertThrows(IllegalStateException.class, () -> layer.forward(TestTensors.zeros(1, 3)));
    }

    /// {@summary ノードの数が負の場合や，活性化関数か初期化方法が`null`の場合は層を作れない．}  
    @Test
    void rejectsInvalidLayerSettings() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> new DenseLayer(-1, ActivationFunction.TANH));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseLayer(2, null));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseLayer(2, ActivationFunction.TANH, null));
    }

    /// {@summary 入力の数・ノードの数・データの数がすべて違うとき，出力が手で計算した値と一致する．}  
    @Test
    void matchesHandCalculation() {
        Tensor weight = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor input = Tensor.of(new int[] {4, 3}, new float[] {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, -1, 2});
        DenseLayer layer = new DenseLayer(
                weight, TestTensors.vector(10, -20), ActivationFunction.IDENTITY);
        TestTensors.assertTensor(
                new int[] {4, 2}, new float[] {11, -16, 12, -15, 13, -14, 15, -9}, layer.forward(input));
    }

    /// {@summary ノードの数が1の層で，出力が手で計算した値と一致する．}  
    @Test
    void singleNodeMatchesHandCalculation() {
        DenseLayer layer = new DenseLayer(
                TestTensors.matrix(new float[][] {{2, -3}}),
                TestTensors.vector(1),
                ActivationFunction.RELU);
        Tensor input = TestTensors.matrix(new float[][] {{4, 1}, {1, 2}});
        TestTensors.assertTensor(new int[] {2, 1}, new float[] {6, 0}, layer.forward(input));
    }

    /// {@summary シグモイド関数を施す1つの層で，4つのデータそれぞれのANDとORを，まとめて計算できる．}  
    @Test
    void computesAndAndOr() {
        DenseLayer layer = new DenseLayer(
                TestTensors.matrix(new float[][] {{20, 20}, {20, 20}}),
                TestTensors.vector(-30, -10),
                ActivationFunction.SIGMOID);
        Tensor output = layer.forward(TestTensors.matrix(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}}));

        // 各行を，ANDの値とORの値の組と比べる
        float[] expected = {0, 0, 0, 1, 0, 1, 1, 1};
        Assertions.assertArrayEquals(new int[] {4, 2}, output.shape());
        Assertions.assertArrayEquals(expected, output.toArray(), DenseLayerTest.LOGIC_TOLERANCE);
    }

    /// {@summary 出力の`i`列目は，重みの`i`行目とバイアスの`i`番目の要素だけで作った層の出力と厳密に一致する(要素ごとに計算する全部の活性化関数)．}  
    @Test
    void eachOutputColumnMatchesSingleNodeLayer() {
        Tensor input = TestTensors.matrix(DenseLayerTest.INPUT);

        // 活性化関数と出力の列ごとに，ノードの数が1の層の出力と比べる
        for (ActivationFunction function : ActivationFunctionTest.ELEMENTWISE_FUNCTIONS) {
            Tensor output = DenseLayerTest.layer(function).forward(input);
            for (int i = 0; i < DenseLayerTest.BIAS.length; i++) {
                DenseLayer single = new DenseLayer(
                        TestTensors.matrix(new float[][] {DenseLayerTest.WEIGHT[i]}),
                        TestTensors.vector(DenseLayerTest.BIAS[i]),
                        function);
                Tensor singleOutput = single.forward(input);
                for (int row = 0; row < DenseLayerTest.INPUT.length; row++) {
                    Assertions.assertEquals(singleOutput.get(row, 0), output.get(row, i));
                }
            }
        }
    }

    /// {@summary 出力は，定義の式を`double`で計算した値と1e-6の誤差で一致する(要素ごとに計算する全部の活性化関数)．}  
    @Test
    void matchesDefinition() {
        Tensor input = TestTensors.matrix(DenseLayerTest.INPUT);

        // 活性化関数と出力の要素ごとに，重み付き和にバイアスを足して活性化関数を施した値と比べる
        for (ActivationFunction function : ActivationFunctionTest.ELEMENTWISE_FUNCTIONS) {
            Tensor output = DenseLayerTest.layer(function).forward(input);
            DoubleUnaryOperator definition = ActivationFunctionTest.definition(function);
            for (int row = 0; row < DenseLayerTest.INPUT.length; row++) {
                for (int i = 0; i < DenseLayerTest.BIAS.length; i++) {
                    double sum = DenseLayerTest.BIAS[i];
                    for (int j = 0; j < DenseLayerTest.WEIGHT[i].length; j++) {
                        sum += (double) DenseLayerTest.WEIGHT[i][j] * DenseLayerTest.INPUT[row][j];
                    }
                    Assertions.assertEquals(
                            definition.applyAsDouble(sum), output.get(row, i), DenseLayerTest.TOLERANCE);
                }
            }
        }
    }

    /// {@summary softmaxを使う層の出力の各行は，その行の重み付き和にバイアスを足した値の全体から計算したsoftmaxの値と1e-6の誤差で一致する．}  
    @Test
    void appliesSoftmaxToEachRow() {
        DenseLayer layer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1, 0}, {0, 1}, {1, -1}}),
                TestTensors.vector(0, 1, -1),
                ActivationFunction.SOFTMAX);
        Tensor output = layer.forward(TestTensors.matrix(new float[][] {{1, 2}, {3, -1}}));
        Assertions.assertArrayEquals(new int[] {2, 3}, output.shape());

        // 行ごとに，手で計算したsoftmaxの入力から求めた正解の値と比べる
        double[][] softmaxInputs = {{1, 3, -2}, {3, 0, 3}};
        for (int row = 0; row < softmaxInputs.length; row++) {
            double[] expected = ActivationFunctionTest.softmaxDefinition(softmaxInputs[row]);
            for (int i = 0; i < expected.length; i++) {
                Assertions.assertEquals(expected[i], output.get(row, i), DenseLayerTest.TOLERANCE);
            }
        }
    }

    /// {@summary ミニバッチの出力の各行は，その行のデータだけを渡した出力と一致する．}  
    @Test
    void eachRowMatchesSingleRowInput() {
        DenseLayer layer = DenseLayerTest.layer(ActivationFunction.TANH);
        Tensor output = layer.forward(TestTensors.matrix(DenseLayerTest.INPUT));

        // 行ごとに，1つのデータだけを渡した出力と比べる
        for (int row = 0; row < DenseLayerTest.INPUT.length; row++) {
            Tensor single = layer.forward(
                    TestTensors.matrix(new float[][] {DenseLayerTest.INPUT[row]}));
            TestTensors.assertTensor(
                    new int[] {1, 2}, new float[] {output.get(row, 0), output.get(row, 1)}, single);
        }
    }

    /// {@summary データの数が0なら，出力の行の数も0である．}  
    @Test
    void acceptsEmptyMiniBatch() {
        Tensor output = DenseLayerTest.layer(ActivationFunction.SIGMOID).forward(TestTensors.zeros(0, 3));
        TestTensors.assertTensor(new int[] {0, 2}, new float[0], output);
    }

    /// {@summary 入力の数が0なら，出力の各行はバイアスに活性化関数を施した値である．}  
    @Test
    void returnsActivatedBiasWithoutInputs() {
        DenseLayer layer = new DenseLayer(
                TestTensors.zeros(2, 0), TestTensors.vector(3, -4), ActivationFunction.RELU);
        TestTensors.assertTensor(
                new int[] {3, 2}, new float[] {3, 0, 3, 0, 3, 0}, layer.forward(TestTensors.zeros(3, 0)));
    }

    /// {@summary ノードの数が0なら，出力は，行の数がデータの数と同じで，要素を持たない．}  
    @Test
    void acceptsNoNodes() {
        DenseLayer layer = new DenseLayer(
                TestTensors.zeros(0, 3), TestTensors.vector(), ActivationFunction.SIGMOID);
        TestTensors.assertTensor(
                new int[] {4, 0}, new float[0], layer.forward(TestTensors.zeros(4, 3)));
    }

    /// {@summary 入力に無限大があっても，計算の途中でNaNが生じなければ，出力を計算する．}  
    @Test
    void acceptsInfinityWithoutNaN() {
        DenseLayer layer = new DenseLayer(
                TestTensors.matrix(new float[][] {{2, 1}, {-2, 1}}),
                TestTensors.zeros(2),
                ActivationFunction.SIGMOID);
        Tensor input = TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY, 0}});
        TestTensors.assertTensor(new int[] {1, 2}, new float[] {1, 0}, layer.forward(input));
    }

    /// {@summary 入力の数とノードの数は，重みの次元1の長さと次元0の長さである．}  
    @Test
    void returnsInputCountAndNodeCount() {
        DenseLayer layer = DenseLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertEquals(3, layer.inputCount());
        Assertions.assertEquals(2, layer.nodeCount());
    }

    /// {@summary 入力の数かノードの数が0の層でも，入力の数とノードの数を取得できる．}  
    @Test
    void returnsZeroInputCountAndZeroNodeCount() {
        DenseLayer noInputLayer = new DenseLayer(
                TestTensors.zeros(2, 0), TestTensors.zeros(2), ActivationFunction.IDENTITY);
        DenseLayer noNodeLayer = new DenseLayer(
                TestTensors.zeros(0, 3), TestTensors.zeros(0), ActivationFunction.IDENTITY);
        Assertions.assertEquals(0, noInputLayer.inputCount());
        Assertions.assertEquals(2, noInputLayer.nodeCount());
        Assertions.assertEquals(3, noNodeLayer.inputCount());
        Assertions.assertEquals(0, noNodeLayer.nodeCount());
    }

    /// {@summary 重み・バイアス・活性化関数のどれかが`null`なら，作るときに[NullPointerException]を投げる．}  
    @Test
    void constructorRejectsNull() {
        Tensor weight = TestTensors.zeros(2, 3);
        Tensor bias = TestTensors.zeros(2);
        Assertions.assertThrows(
                NullPointerException.class, () -> new DenseLayer(null, bias, ActivationFunction.IDENTITY));
        Assertions.assertThrows(
                NullPointerException.class, () -> new DenseLayer(weight, null, ActivationFunction.IDENTITY));
        Assertions.assertThrows(NullPointerException.class, () -> new DenseLayer(weight, bias, null));
    }

    /// {@summary 重みの次元数が2でなければ，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsWeightThatIsNotMatrix() {
        DenseLayerTest.assertConstructorRejects(
                TestTensors.zeros(2), TestTensors.zeros(2));
        DenseLayerTest.assertConstructorRejects(
                TestTensors.zeros(2, 3, 1), TestTensors.zeros(2));
    }

    /// {@summary バイアスの次元数が1でなければ，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsBiasThatIsNotVector() {
        DenseLayerTest.assertConstructorRejects(
                TestTensors.zeros(1, 3), TestTensors.zeros());
        DenseLayerTest.assertConstructorRejects(
                TestTensors.zeros(2, 3), TestTensors.zeros(2, 1));
    }

    /// {@summary 重みの次元0の長さとバイアスの長さが違えば，バイアスの長さが1でも，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsMismatchedBiasLength() {
        DenseLayerTest.assertConstructorRejects(
                TestTensors.zeros(2, 3), TestTensors.zeros(3));
        DenseLayerTest.assertConstructorRejects(
                TestTensors.zeros(2, 3), TestTensors.zeros(1));
    }

    /// {@summary 入力が`null`なら，[NullPointerException]を投げる．}  
    @Test
    void forwardRejectsNull() {
        DenseLayer layer = DenseLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertThrows(NullPointerException.class, () -> layer.forward(null));
    }

    /// {@summary 入力の次元数が2でなければ，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsInputThatIsNotMatrix() {
        DenseLayer layer = DenseLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(TestTensors.zeros(3)));
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(TestTensors.zeros(1, 3, 1)));
    }

    /// {@summary 入力の次元1の長さと入力の数が違えば，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsMismatchedInputLength() {
        DenseLayer layer = DenseLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(TestTensors.zeros(3, 2)));
    }

    /// {@summary 出力の要素の数が`int`の範囲を超えれば，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsTooManyOutputElements() {
        int length = 1 << 16;
        DenseLayer layer = new DenseLayer(
                TestTensors.zeros(length, 0),
                TestTensors.zeros(length),
                ActivationFunction.IDENTITY);
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(TestTensors.zeros(length, 0)));
    }

    /// {@summary 計算の途中で0と無限大の積が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsProductOfZeroAndInfinity() {
        DenseLayer layer = new DenseLayer(
                TestTensors.zeros(1, 1), TestTensors.zeros(1), ActivationFunction.SIGMOID);
        Tensor input = TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY}});
        Assertions.assertThrows(ArithmeticException.class, () -> layer.forward(input));
    }

    /// {@summary 重み付き和の途中か，バイアスを足すときに，正の無限大と負の無限大の和が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsSumOfOppositeInfinities() {
        Tensor weight = TestTensors.matrix(new float[][] {{1, 1}});
        DenseLayer layer = new DenseLayer(
                weight, TestTensors.zeros(1), ActivationFunction.SIGMOID);
        DenseLayer infiniteBiasLayer = new DenseLayer(
                weight, TestTensors.vector(Float.NEGATIVE_INFINITY), ActivationFunction.SIGMOID);
        Tensor oppositeInfinities =
                TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}});
        Tensor positiveInfinity = TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY, 0}});
        Assertions.assertThrows(ArithmeticException.class, () -> layer.forward(oppositeInfinities));
        Assertions.assertThrows(ArithmeticException.class, () -> infiniteBiasLayer.forward(positiveInfinity));
    }

    /// {@summary 重み付き和にバイアスを足した値が求まっても，softmaxに正の無限大が渡って値が定まらなければ，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsUndefinedSoftmax() {
        Tensor weight = TestTensors.matrix(new float[][] {{1}, {2}});
        Tensor bias = TestTensors.zeros(2);
        Tensor input = TestTensors.matrix(new float[][] {{Float.POSITIVE_INFINITY}});

        // 恒等関数の層の出力から，softmaxに渡る値が正の無限大であることを確かめる
        DenseLayer identityLayer = new DenseLayer(weight, bias, ActivationFunction.IDENTITY);
        TestTensors.assertTensor(
                new int[] {1, 2},
                new float[] {Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY},
                identityLayer.forward(input));

        DenseLayer softmaxLayer = new DenseLayer(weight, bias, ActivationFunction.SOFTMAX);
        Assertions.assertThrows(ArithmeticException.class, () -> softmaxLayer.forward(input));
    }

    /// {@summary 重みとバイアスから全結合層を作ると，[IllegalArgumentException]を投げることを確かめる．}  
    ///
    /// @param weight 重み  
    /// @param bias バイアス  
    private static void assertConstructorRejects(Tensor weight, Tensor bias) {
        Assertions.assertThrows(
                IllegalArgumentException.class,
                () -> new DenseLayer(weight, bias, ActivationFunction.IDENTITY));
    }

    /// {@summary [#WEIGHT]と[#BIAS]を持つ全結合層を作る．}  
    ///
    /// @param function 活性化関数  
    /// @return 作った全結合層  
    private static DenseLayer layer(ActivationFunction function) {
        return new DenseLayer(
                TestTensors.matrix(DenseLayerTest.WEIGHT),
                TestTensors.vector(DenseLayerTest.BIAS),
                function);
    }
}
