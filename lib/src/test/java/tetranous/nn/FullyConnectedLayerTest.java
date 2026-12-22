package tetranous.nn;

import java.util.Arrays;
import java.util.function.DoubleUnaryOperator;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [FullyConnectedLayer]のテスト．}  
class FullyConnectedLayerTest {

    /// {@summary `double`で計算した正解の値との差として許す絶対誤差．}  
    private static final double TOLERANCE = 1e-6;

    /// {@summary 論理演算の値(0か1)との差として許す絶対誤差．}  
    private static final float LOGIC_TOLERANCE = 1e-4f;

    /// {@summary 1件の入力に含まれる値が3個で，ノードが2個の層の重み．}  
    private static final float[][] WEIGHT = {{0.5f, -1, 0.25f}, {-0.75f, 0.5f, 1}};

    /// {@summary [#WEIGHT]と組み合わせるバイアス．}  
    private static final float[] BIAS = {0.5f, -0.25f};

    /// {@summary [#WEIGHT]の層に渡す4件の入力．}  
    private static final float[][] INPUT = {{1, 2, 3}, {-1, 0.5f, 0}, {0, 0, 0}, {2, -1, -0.5f}};

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 入力の件数と，1件の入力・出力に含まれる値の個数がすべて違うとき，出力が手で計算した値と一致する．}  
    @Test
    void matchesHandCalculation() {
        Tensor weight = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor input = Tensor.of(new int[] {4, 3}, new float[] {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, -1, 2});
        FullyConnectedLayer layer = new FullyConnectedLayer(
                weight, FullyConnectedLayerTest.vector(10, -20), ActivationFunction.IDENTITY);
        FullyConnectedLayerTest.assertTensor(
                new int[] {4, 2}, new float[] {11, -16, 12, -15, 13, -14, 15, -9}, layer.forward(input));
    }

    /// {@summary ノードが1個の層で，出力が手で計算した値と一致する．}  
    @Test
    void singleNodeMatchesHandCalculation() {
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.matrix(new float[][] {{2, -3}}),
                FullyConnectedLayerTest.vector(1),
                ActivationFunction.RELU);
        Tensor input = FullyConnectedLayerTest.matrix(new float[][] {{4, 1}, {1, 2}});
        FullyConnectedLayerTest.assertTensor(new int[] {2, 1}, new float[] {6, 0}, layer.forward(input));
    }

    /// {@summary シグモイド関数を施す1つの層で，4件の入力のANDとORをまとめて計算できる．}  
    @Test
    void computesAndAndOr() {
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.matrix(new float[][] {{20, 20}, {20, 20}}),
                FullyConnectedLayerTest.vector(-30, -10),
                ActivationFunction.SIGMOID);
        Tensor output = layer.forward(FullyConnectedLayerTest.matrix(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}}));

        // 各行を，ANDの値とORの値の組と比べる
        float[] expected = {0, 0, 0, 1, 0, 1, 1, 1};
        Assertions.assertArrayEquals(new int[] {4, 2}, output.shape());
        Assertions.assertArrayEquals(expected, output.toArray(), FullyConnectedLayerTest.LOGIC_TOLERANCE);
    }

    /// {@summary 出力の`i`列目は，重みの`i`行目とバイアスの`i`番目の要素だけで作った層の出力と厳密に一致する(全部の活性化関数)．}  
    @Test
    void eachOutputColumnMatchesSingleNodeLayer() {
        Tensor input = FullyConnectedLayerTest.matrix(FullyConnectedLayerTest.INPUT);

        // 活性化関数と出力の列ごとに，ノードが1個の層の出力と比べる
        for (ActivationFunction function : ActivationFunction.values()) {
            Tensor output = FullyConnectedLayerTest.layer(function).forward(input);
            for (int i = 0; i < FullyConnectedLayerTest.BIAS.length; i++) {
                FullyConnectedLayer single = new FullyConnectedLayer(
                        FullyConnectedLayerTest.matrix(new float[][] {FullyConnectedLayerTest.WEIGHT[i]}),
                        FullyConnectedLayerTest.vector(FullyConnectedLayerTest.BIAS[i]),
                        function);
                Tensor singleOutput = single.forward(input);
                for (int row = 0; row < FullyConnectedLayerTest.INPUT.length; row++) {
                    Assertions.assertEquals(singleOutput.get(row, 0), output.get(row, i));
                }
            }
        }
    }

    /// {@summary 出力は，定義の式を`double`で計算した値と1e-6の誤差で一致する(全部の活性化関数)．}  
    @Test
    void matchesDefinition() {
        Tensor input = FullyConnectedLayerTest.matrix(FullyConnectedLayerTest.INPUT);

        // 活性化関数と出力の要素ごとに，重み付き和にバイアスを足して活性化関数を施した値と比べる
        for (ActivationFunction function : ActivationFunction.values()) {
            Tensor output = FullyConnectedLayerTest.layer(function).forward(input);
            DoubleUnaryOperator definition = ActivationFunctionTest.definition(function);
            for (int row = 0; row < FullyConnectedLayerTest.INPUT.length; row++) {
                for (int i = 0; i < FullyConnectedLayerTest.BIAS.length; i++) {
                    double sum = FullyConnectedLayerTest.BIAS[i];
                    for (int j = 0; j < FullyConnectedLayerTest.WEIGHT[i].length; j++) {
                        sum += (double) FullyConnectedLayerTest.WEIGHT[i][j] * FullyConnectedLayerTest.INPUT[row][j];
                    }
                    Assertions.assertEquals(
                            definition.applyAsDouble(sum), output.get(row, i), FullyConnectedLayerTest.TOLERANCE);
                }
            }
        }
    }

    /// {@summary ミニバッチの出力の各行は，その行の入力だけを渡した出力と一致する．}  
    @Test
    void eachRowMatchesSingleInput() {
        FullyConnectedLayer layer = FullyConnectedLayerTest.layer(ActivationFunction.TANH);
        Tensor output = layer.forward(FullyConnectedLayerTest.matrix(FullyConnectedLayerTest.INPUT));

        // 行ごとに，1件だけを渡した出力と比べる
        for (int row = 0; row < FullyConnectedLayerTest.INPUT.length; row++) {
            Tensor single = layer.forward(
                    FullyConnectedLayerTest.matrix(new float[][] {FullyConnectedLayerTest.INPUT[row]}));
            FullyConnectedLayerTest.assertTensor(
                    new int[] {1, 2}, new float[] {output.get(row, 0), output.get(row, 1)}, single);
        }
    }

    /// {@summary 入力が0件なら，出力も0件である．}  
    @Test
    void acceptsNoInputs() {
        Tensor output = FullyConnectedLayerTest.layer(ActivationFunction.SIGMOID).forward(FullyConnectedLayerTest.zeros(0, 3));
        FullyConnectedLayerTest.assertTensor(new int[] {0, 2}, new float[0], output);
    }

    /// {@summary 1件の入力に含まれる値が0個なら，出力の各行はバイアスに活性化関数を施した値である．}  
    @Test
    void returnsActivatedBiasWithoutInputValues() {
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.zeros(2, 0), FullyConnectedLayerTest.vector(3, -4), ActivationFunction.RELU);
        FullyConnectedLayerTest.assertTensor(
                new int[] {3, 2}, new float[] {3, 0, 3, 0, 3, 0}, layer.forward(FullyConnectedLayerTest.zeros(3, 0)));
    }

    /// {@summary 1件の出力に含まれる値が0個なら，出力は入力と同じ件数で，要素を持たない．}  
    @Test
    void acceptsNoOutputValues() {
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.zeros(0, 3), FullyConnectedLayerTest.vector(), ActivationFunction.SIGMOID);
        FullyConnectedLayerTest.assertTensor(
                new int[] {4, 0}, new float[0], layer.forward(FullyConnectedLayerTest.zeros(4, 3)));
    }

    /// {@summary 入力に無限大があっても，計算の途中でNaNが生じなければ，出力を計算する．}  
    @Test
    void acceptsInfinityWithoutNaN() {
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.matrix(new float[][] {{2, 1}, {-2, 1}}),
                FullyConnectedLayerTest.zeros(2),
                ActivationFunction.SIGMOID);
        Tensor input = FullyConnectedLayerTest.matrix(new float[][] {{Float.POSITIVE_INFINITY, 0}});
        FullyConnectedLayerTest.assertTensor(new int[] {1, 2}, new float[] {1, 0}, layer.forward(input));
    }

    /// {@summary 重み・バイアス・活性化関数のどれかが`null`なら，作るときに[NullPointerException]を投げる．}  
    @Test
    void constructorRejectsNull() {
        Tensor weight = FullyConnectedLayerTest.zeros(2, 3);
        Tensor bias = FullyConnectedLayerTest.zeros(2);
        Assertions.assertThrows(
                NullPointerException.class, () -> new FullyConnectedLayer(null, bias, ActivationFunction.IDENTITY));
        Assertions.assertThrows(
                NullPointerException.class, () -> new FullyConnectedLayer(weight, null, ActivationFunction.IDENTITY));
        Assertions.assertThrows(NullPointerException.class, () -> new FullyConnectedLayer(weight, bias, null));
    }

    /// {@summary 重みの次元数が2でなければ，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsWeightThatIsNotMatrix() {
        FullyConnectedLayerTest.assertConstructorRejects(
                FullyConnectedLayerTest.zeros(2), FullyConnectedLayerTest.zeros(2));
        FullyConnectedLayerTest.assertConstructorRejects(
                FullyConnectedLayerTest.zeros(2, 3, 1), FullyConnectedLayerTest.zeros(2));
    }

    /// {@summary バイアスの次元数が1でなければ，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsBiasThatIsNotVector() {
        FullyConnectedLayerTest.assertConstructorRejects(
                FullyConnectedLayerTest.zeros(1, 3), FullyConnectedLayerTest.zeros());
        FullyConnectedLayerTest.assertConstructorRejects(
                FullyConnectedLayerTest.zeros(2, 3), FullyConnectedLayerTest.zeros(2, 1));
    }

    /// {@summary 重みの次元0の長さとバイアスの長さが違えば，バイアスの長さが1でも，作るときに[IllegalArgumentException]を投げる．}  
    @Test
    void constructorRejectsMismatchedBiasLength() {
        FullyConnectedLayerTest.assertConstructorRejects(
                FullyConnectedLayerTest.zeros(2, 3), FullyConnectedLayerTest.zeros(3));
        FullyConnectedLayerTest.assertConstructorRejects(
                FullyConnectedLayerTest.zeros(2, 3), FullyConnectedLayerTest.zeros(1));
    }

    /// {@summary 入力が`null`なら，[NullPointerException]を投げる．}  
    @Test
    void forwardRejectsNull() {
        FullyConnectedLayer layer = FullyConnectedLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertThrows(NullPointerException.class, () -> layer.forward(null));
    }

    /// {@summary 入力の次元数が2でなければ，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsInputThatIsNotMatrix() {
        FullyConnectedLayer layer = FullyConnectedLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(FullyConnectedLayerTest.zeros(3)));
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(FullyConnectedLayerTest.zeros(1, 3, 1)));
    }

    /// {@summary 入力の次元1の長さと重みの次元1の長さが違えば，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsMismatchedInputLength() {
        FullyConnectedLayer layer = FullyConnectedLayerTest.layer(ActivationFunction.IDENTITY);
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(FullyConnectedLayerTest.zeros(3, 2)));
    }

    /// {@summary 出力の要素の数が`int`の範囲を超えれば，[IllegalArgumentException]を投げる．}  
    @Test
    void forwardRejectsTooManyOutputElements() {
        int length = 1 << 16;
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.zeros(length, 0),
                FullyConnectedLayerTest.zeros(length),
                ActivationFunction.IDENTITY);
        Assertions.assertThrows(
                IllegalArgumentException.class, () -> layer.forward(FullyConnectedLayerTest.zeros(length, 0)));
    }

    /// {@summary 計算の途中で0と無限大の積が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsProductOfZeroAndInfinity() {
        FullyConnectedLayer layer = new FullyConnectedLayer(
                FullyConnectedLayerTest.zeros(1, 1), FullyConnectedLayerTest.zeros(1), ActivationFunction.SIGMOID);
        Tensor input = FullyConnectedLayerTest.matrix(new float[][] {{Float.POSITIVE_INFINITY}});
        Assertions.assertThrows(ArithmeticException.class, () -> layer.forward(input));
    }

    /// {@summary 重み付き和の途中か，バイアスを足すときに，正の無限大と負の無限大の和が生じれば，[ArithmeticException]を投げる．}  
    @Test
    void forwardRejectsSumOfOppositeInfinities() {
        Tensor weight = FullyConnectedLayerTest.matrix(new float[][] {{1, 1}});
        FullyConnectedLayer layer = new FullyConnectedLayer(
                weight, FullyConnectedLayerTest.zeros(1), ActivationFunction.SIGMOID);
        FullyConnectedLayer infiniteBiasLayer = new FullyConnectedLayer(
                weight, FullyConnectedLayerTest.vector(Float.NEGATIVE_INFINITY), ActivationFunction.SIGMOID);
        Tensor oppositeInfinities =
                FullyConnectedLayerTest.matrix(new float[][] {{Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}});
        Tensor positiveInfinity = FullyConnectedLayerTest.matrix(new float[][] {{Float.POSITIVE_INFINITY, 0}});
        Assertions.assertThrows(ArithmeticException.class, () -> layer.forward(oppositeInfinities));
        Assertions.assertThrows(ArithmeticException.class, () -> infiniteBiasLayer.forward(positiveInfinity));
    }

    /// {@summary 重みとバイアスから全結合層を作ると，[IllegalArgumentException]を投げることを確かめる．}  
    ///
    /// @param weight 重み  
    /// @param bias バイアス  
    private static void assertConstructorRejects(Tensor weight, Tensor bias) {
        Assertions.assertThrows(
                IllegalArgumentException.class,
                () -> new FullyConnectedLayer(weight, bias, ActivationFunction.IDENTITY));
    }

    /// {@summary テンソルの形状と要素の値が，正解と厳密に一致することを確かめる．}  
    ///
    /// @param shape 正解の形状  
    /// @param values 正解の要素の値  
    /// @param actual 確かめるテンソル  
    private static void assertTensor(int[] shape, float[] values, Tensor actual) {
        Assertions.assertArrayEquals(shape, actual.shape());
        Assertions.assertArrayEquals(values, actual.toArray());
    }

    /// {@summary [#WEIGHT]と[#BIAS]を持つ全結合層を作る．}  
    ///
    /// @param function 活性化関数  
    /// @return 作った全結合層  
    private static FullyConnectedLayer layer(ActivationFunction function) {
        return new FullyConnectedLayer(
                FullyConnectedLayerTest.matrix(FullyConnectedLayerTest.WEIGHT),
                FullyConnectedLayerTest.vector(FullyConnectedLayerTest.BIAS),
                function);
    }

    /// {@summary 行を並べた次元数2のテンソルを作る．}  
    ///
    /// @param rows 長さが同じ1つ以上の行  
    /// @return 作ったテンソル  
    /// @throws IndexOutOfBoundsException `rows`が空の場合，1行目より短い行がある場合  
    private static Tensor matrix(float[][] rows) {
        int columns = rows[0].length;

        // 行を順につなげる
        float[] values = new float[rows.length * columns];
        for (int row = 0; row < rows.length; row++) {
            System.arraycopy(rows[row], 0, values, row * columns, columns);
        }

        return Tensor.of(new int[] {rows.length, columns}, values);
    }

    /// {@summary 値を並べた次元数1のテンソルを作る．}  
    ///
    /// @param values 要素の値  
    /// @return 作ったテンソル  
    private static Tensor vector(float... values) {
        return Tensor.of(new int[] {values.length}, values);
    }

    /// {@summary すべての要素が0のテンソルを作る．}  
    ///
    /// @param shape 形状  
    /// @return 作ったテンソル  
    private static Tensor zeros(int... shape) {
        int size = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        return Tensor.of(shape, new float[size]);
    }
}
