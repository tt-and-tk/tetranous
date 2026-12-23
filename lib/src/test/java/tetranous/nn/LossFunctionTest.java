package tetranous.nn;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [LossFunction]のテスト．}  
class LossFunctionTest {

    /// {@summary 結果と正解の値の差として許す絶対誤差．}  
    private static final double TOLERANCE = 1e-6;

    /// {@summary 端数のある値を並べた，データの数が2，1つのデータの出力の数が3の出力．}  
    private static final float[][] OUTPUT = {{0.1f, -0.7f, 1.3f}, {2.4f, 0.9f, -1.1f}};

    /// {@summary [#OUTPUT]と同じ形状の目的変数の値．}  
    private static final float[][] TARGET = {{0.3f, 0.2f, 1.1f}, {1.7f, -0.6f, -1.2f}};

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，ミニバッチのすべての要素の差の2乗の平均を，形状`()`で返す．}  
    @Test
    void meanSquaredErrorAveragesOverAllElements() {
        Tensor output = TestTensors.matrix(new float[][] {{1, 2, 3}, {4, 5, 6}});
        Tensor target = TestTensors.matrix(new float[][] {{0, 2, 1}, {4, 8, 4}});

        // 差の2乗は1, 0, 4, 0, 9, 4で，総和18を要素の数6で割ると3になる
        LossFunctionTest.assertMeanSquaredError(3, output, target);
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，端数のある値で，定義の式の`double`の計算と1e-6の誤差で一致する．}  
    @Test
    void meanSquaredErrorMatchesDefinition() {
        Tensor output = TestTensors.matrix(LossFunctionTest.OUTPUT);
        Tensor target = TestTensors.matrix(LossFunctionTest.TARGET);
        double expected = LossFunctionTest.meanSquaredError(output.toArray(), target.toArray());
        Tensor loss = LossFunction.MEAN_SQUARED_ERROR.calculate(output, target);
        Assertions.assertEquals(expected, loss.get(), LossFunctionTest.TOLERANCE);
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，出力と目的変数の値がすべて一致すれば0になる．}  
    @Test
    void meanSquaredErrorIsZeroForEqualValues() {
        Tensor output = TestTensors.matrix(LossFunctionTest.OUTPUT);
        Tensor target = TestTensors.matrix(LossFunctionTest.OUTPUT);
        LossFunctionTest.assertMeanSquaredError(0, output, target);
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，出力と目的変数の値を入れ替えても同じ値になる．}  
    @Test
    void meanSquaredErrorIsSymmetric() {
        Tensor output = TestTensors.matrix(LossFunctionTest.OUTPUT);
        Tensor target = TestTensors.matrix(LossFunctionTest.TARGET);
        float expected = LossFunction.MEAN_SQUARED_ERROR.calculate(output, target).get();
        LossFunctionTest.assertMeanSquaredError(expected, target, output);
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，要素が1つなら，その差の2乗になる．}  
    @Test
    void meanSquaredErrorAcceptsSingleElement() {
        Tensor output = TestTensors.matrix(new float[][] {{5}});
        Tensor target = TestTensors.matrix(new float[][] {{2}});
        LossFunctionTest.assertMeanSquaredError(9, output, target);
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，形状`()`のテンソルどうしでも計算できる．}  
    @Test
    void meanSquaredErrorAcceptsScalars() {
        LossFunctionTest.assertMeanSquaredError(9, Tensor.scalar(-1), Tensor.scalar(2));
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，次元数3のテンソルでも，すべての要素で平均する．}  
    @Test
    void meanSquaredErrorAcceptsThreeDimensions() {
        Tensor output = Tensor.of(new int[] {2, 1, 2}, new float[] {1, 2, 3, 4});
        Tensor target = TestTensors.zeros(2, 1, 2);
        LossFunctionTest.assertMeanSquaredError(7.5f, output, target);
    }

    /// {@summary 多層パーセプトロンの出力から損失を計算できる．}  
    @Test
    void acceptsDenseNetworkOutput() {
        DenseLayer hiddenLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1, 1}, {1, 1}}),
                TestTensors.vector(0, -1),
                ActivationFunction.RELU);
        DenseLayer outputLayer = new DenseLayer(
                TestTensors.matrix(new float[][] {{1, -2}}), TestTensors.vector(0), ActivationFunction.IDENTITY);
        DenseNetwork network = new DenseNetwork(hiddenLayer, outputLayer);
        Tensor output = network.forward(TestTensors.matrix(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}}));

        // 出力はXORの値0, 1, 1, 0なので，ORの値とは4つ目のデータだけが1だけ違う
        Tensor target = TestTensors.matrix(new float[][] {{0}, {1}, {1}, {1}});
        LossFunctionTest.assertMeanSquaredError(0.25f, output, target);
    }

    /// {@summary 出力か目的変数の値が`null`なら，[NullPointerException]を投げる(全定数)．}  
    @Test
    void rejectsNull() {
        Tensor tensor = TestTensors.vector(1, 2);

        // 定数ごとに，nullで例外を投げることを確かめる
        for (LossFunction function : LossFunction.values()) {
            Assertions.assertThrows(NullPointerException.class, () -> function.calculate(null, tensor));
            Assertions.assertThrows(NullPointerException.class, () -> function.calculate(tensor, null));
        }
    }

    /// {@summary 出力と目的変数の値の形状が違えば，要素の数が同じでも，ブロードキャストで広げられる形状でも，[IllegalArgumentException]を投げる(全定数)．}  
    @Test
    void rejectsDifferentShapes() {
        // 要素の数が違う形状
        LossFunctionTest.assertRejectsShapes(new int[] {2, 3}, new int[] {2, 2});

        // 要素の数が同じ形状
        LossFunctionTest.assertRejectsShapes(new int[] {2, 3}, new int[] {3, 2});
        LossFunctionTest.assertRejectsShapes(new int[] {3, 1}, new int[] {3});

        // ブロードキャストで広げられる形状
        LossFunctionTest.assertRejectsShapes(new int[] {2, 3}, new int[] {1, 3});
        LossFunctionTest.assertRejectsShapes(new int[] {2, 3}, new int[] {3});
        LossFunctionTest.assertRejectsShapes(new int[] {2, 3}, new int[0]);
    }

    /// {@summary 要素が無ければ，[IllegalArgumentException]を投げる(全定数)．}  
    @Test
    void rejectsEmptyTensors() {
        LossFunctionTest.assertRejectsShapes(new int[] {0, 3}, new int[] {0, 3});
        LossFunctionTest.assertRejectsShapes(new int[] {2, 0}, new int[] {2, 0});
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，同じ位置の出力と目的変数の値が同じ符号の無限大なら，[ArithmeticException]を投げる．}  
    @Test
    void meanSquaredErrorRejectsInfinitiesOfSameSign() {
        // 無限大の符号ごとに，例外を投げることを確かめる
        for (float infinity : new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}) {
            Tensor output = TestTensors.vector(1, infinity);
            Tensor target = TestTensors.vector(0, infinity);
            Assertions.assertThrows(
                    ArithmeticException.class, () -> LossFunction.MEAN_SQUARED_ERROR.calculate(output, target));
        }
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，同じ位置に同じ符号の無限大が無ければ，無限大の要素があるときに正の無限大になる．}  
    @Test
    void meanSquaredErrorIsInfiniteForOtherInfinities() {
        // 無限大の符号ごとに，出力だけ，目的変数の値だけ，両方が逆の符号の無限大の場合を確かめる
        for (float infinity : new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}) {
            Tensor finite = TestTensors.vector(1, 2);
            Tensor infinite = TestTensors.vector(0, infinity);
            Tensor opposite = TestTensors.vector(0, -infinity);
            LossFunctionTest.assertMeanSquaredError(Float.POSITIVE_INFINITY, infinite, finite);
            LossFunctionTest.assertMeanSquaredError(Float.POSITIVE_INFINITY, finite, infinite);
            LossFunctionTest.assertMeanSquaredError(Float.POSITIVE_INFINITY, infinite, opposite);
        }
    }

    /// {@summary `MEAN_SQUARED_ERROR`は，差・差の2乗・差の2乗の総和のどれかが`float`の範囲を超えれば，正の無限大になる．}  
    @Test
    void meanSquaredErrorIsInfiniteOnOverflow() {
        // 差が範囲を超える場合
        LossFunctionTest.assertMeanSquaredError(
                Float.POSITIVE_INFINITY, Tensor.scalar(Float.MAX_VALUE), Tensor.scalar(-Float.MAX_VALUE));

        // 差は範囲に収まり，差の2乗が範囲を超える場合
        LossFunctionTest.assertMeanSquaredError(Float.POSITIVE_INFINITY, Tensor.scalar(1e20f), Tensor.scalar(0));

        // 差の2乗は範囲に収まり，総和が範囲を超える場合
        LossFunctionTest.assertMeanSquaredError(1.5e19f * 1.5e19f, Tensor.scalar(1.5e19f), Tensor.scalar(0));
        LossFunctionTest.assertMeanSquaredError(
                Float.POSITIVE_INFINITY, TestTensors.vector(1.5e19f, 1.5e19f), TestTensors.zeros(2));
    }

    /// {@summary `MEAN_SQUARED_ERROR`では，差の絶対値が約2.6e-23未満の要素の差の2乗が0になる．}  
    @Test
    void meanSquaredErrorIgnoresTinyDifferences() {
        // 境界より小さい差(2.6e-23)では0になり，大きい差(2.7e-23)では0にならない
        LossFunctionTest.assertMeanSquaredError(0, Tensor.scalar(2.6e-23f), Tensor.scalar(0));
        LossFunctionTest.assertMeanSquaredError(0, Tensor.scalar(-2.6e-23f), Tensor.scalar(0));
        Tensor loss = LossFunction.MEAN_SQUARED_ERROR.calculate(Tensor.scalar(2.7e-23f), Tensor.scalar(0));
        Assertions.assertTrue(loss.get() > 0);
    }

    /// {@summary 平均二乗誤差が，形状`()`で，正解の値と厳密に一致することを確かめる．}  
    ///
    /// @param expected 正解の値  
    /// @param output 出力  
    /// @param target 目的変数の値  
    private static void assertMeanSquaredError(float expected, Tensor output, Tensor target) {
        TestTensors.assertTensor(
                new int[0], new float[] {expected}, LossFunction.MEAN_SQUARED_ERROR.calculate(output, target));
    }

    /// {@summary どの損失関数も，指定した形状の出力と目的変数の値に，[IllegalArgumentException]を投げることを確かめる．}  
    ///
    /// @param outputShape 出力の形状  
    /// @param targetShape 目的変数の値の形状  
    private static void assertRejectsShapes(int[] outputShape, int[] targetShape) {
        Tensor output = TestTensors.zeros(outputShape);
        Tensor target = TestTensors.zeros(targetShape);

        // 定数ごとに，例外を投げることを確かめる
        for (LossFunction function : LossFunction.values()) {
            Assertions.assertThrows(IllegalArgumentException.class, () -> function.calculate(output, target));
        }
    }

    /// {@summary 平均二乗誤差の正解の値を，定義の式の`double`の計算で求める．}  
    ///
    /// @param outputs 出力の要素の値  
    /// @param targets 目的変数の値の要素の値  
    /// @return 差の2乗の総和を要素の数で割った値  
    private static double meanSquaredError(float[] outputs, float[] targets) {
        double sum = 0;

        // 要素ごとに，差の2乗を足す
        for (int i = 0; i < outputs.length; i++) {
            double difference = (double) outputs[i] - targets[i];
            sum += difference * difference;
        }

        return sum / outputs.length;
    }
}
