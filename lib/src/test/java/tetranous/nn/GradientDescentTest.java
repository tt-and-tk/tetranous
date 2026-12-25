package tetranous.nn;

import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [GradientDescent]のテスト．}  
class GradientDescentTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 形状の違う複数の組を，組ごとに`パラメータ - 学習率 * 勾配`で更新し，渡した順に返す．}  
    @Test
    void updatesEachPairInOrder() {
        List<Tensor> parameters = List.of(
                Tensor.of(new int[] {2, 1, 2}, new float[] {1, 2, 3, 4}),
                TestTensors.matrix(new float[][] {{1, 2, 3}, {4, 5, 6}}),
                TestTensors.vector(1, -1),
                Tensor.scalar(3),
                TestTensors.zeros(0, 3));
        List<Tensor> gradients = List.of(
                Tensor.of(new int[] {2, 1, 2}, new float[] {2, 0, -2, 4}),
                TestTensors.matrix(new float[][] {{2, 4, 6}, {8, 2, 4}}),
                TestTensors.vector(4, 6),
                Tensor.scalar(1),
                TestTensors.zeros(0, 3));
        List<Tensor> updated = new GradientDescent(0.5f).update(parameters, gradients);

        // 組の数と，組ごとの値を確かめる
        Assertions.assertEquals(5, updated.size());
        TestTensors.assertTensor(new int[] {2, 1, 2}, new float[] {0, 2, 4, 2}, updated.get(0));
        TestTensors.assertTensor(new int[] {2, 3}, new float[] {0, 0, 0, 0, 4, 4}, updated.get(1));
        TestTensors.assertTensor(new int[] {2}, new float[] {-1, -4}, updated.get(2));
        TestTensors.assertTensor(new int[0], new float[] {2.5f}, updated.get(3));
        TestTensors.assertTensor(new int[] {0, 3}, new float[0], updated.get(4));
    }

    /// {@summary 負の勾配では値が増え，0の勾配では値が変わらない．}  
    @Test
    void movesAgainstGradientSign() {
        GradientDescentTest.assertUpdate(
                new float[] {3, 1, -1}, 0.5f, TestTensors.vector(1, 1, -1), TestTensors.vector(-4, 0, 0));
    }

    /// {@summary 一覧が空なら，空の一覧を返す．}  
    @Test
    void returnsEmptyListForEmptyLists() {
        Assertions.assertEquals(List.of(), new GradientDescent(0.5f).update(List.of(), List.of()));
    }

    /// {@summary 返す一覧は変更できない．}  
    @Test
    void returnsUnmodifiableList() {
        Tensor tensor = TestTensors.vector(1, 2);
        List<Tensor> updated = new GradientDescent(0.5f).update(List.of(tensor), List.of(tensor));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> updated.set(0, tensor));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> updated.add(tensor));
    }

    /// {@summary `f(x, y) = x^2 + 4y^2`を，始点`(4, 2)`から学習率0.1で100回更新すると，各要素の絶対値が1e-6以下になる．}  
    @Test
    void convergesToMinimumByRepeatedUpdates() {
        Optimizer optimizer = new GradientDescent(0.1f);
        Tensor coefficients = TestTensors.vector(2, 8);
        List<Tensor> parameters = List.of(TestTensors.vector(4, 2));

        // 勾配(2x, 8y)を求めて更新することを繰り返す
        for (int i = 0; i < 100; i++) {
            Tensor gradient = parameters.get(0).multiply(coefficients);
            parameters = optimizer.update(parameters, List.of(gradient));
        }

        Assertions.assertArrayEquals(new float[2], parameters.get(0).toArray(), 1e-6f);
    }

    /// {@summary 学習率が0以下・無限大・NaNのどれかなら，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsInvalidLearningRate() {
        float[] invalidLearningRates = {
            0, -0.0f, -Float.MIN_VALUE, -1, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN
        };

        // 学習率ごとに，例外を投げることを確かめる
        for (float learningRate : invalidLearningRates) {
            Assertions.assertThrows(IllegalArgumentException.class, () -> new GradientDescent(learningRate));
        }
    }

    /// {@summary 0より大きい有限の学習率は，最も小さい値と最も大きい値でも受け付ける．}  
    @Test
    void acceptsExtremeLearningRates() {
        GradientDescentTest.assertUpdate(
                new float[] {-Float.MIN_VALUE}, Float.MIN_VALUE, TestTensors.vector(0), TestTensors.vector(1));
        GradientDescentTest.assertUpdate(
                new float[] {-Float.MAX_VALUE}, Float.MAX_VALUE, TestTensors.vector(0), TestTensors.vector(1));
    }

    /// {@summary 一覧か，一覧の中のテンソルが`null`なら，[NullPointerException]を投げる．}  
    @Test
    void rejectsNull() {
        Optimizer optimizer = new GradientDescent(0.5f);
        Tensor tensor = TestTensors.vector(1, 2);
        List<Tensor> tensors = List.of(tensor, tensor);
        List<Tensor> containingNull = Arrays.asList(tensor, null);
        Assertions.assertThrows(NullPointerException.class, () -> optimizer.update(null, tensors));
        Assertions.assertThrows(NullPointerException.class, () -> optimizer.update(tensors, null));
        Assertions.assertThrows(NullPointerException.class, () -> optimizer.update(containingNull, tensors));
        Assertions.assertThrows(NullPointerException.class, () -> optimizer.update(tensors, containingNull));
    }

    /// {@summary 2つの一覧の長さが違えば，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsDifferentListLengths() {
        Tensor tensor = TestTensors.vector(1, 2);
        GradientDescentTest.assertRejects(
                IllegalArgumentException.class, 0.5f, List.of(tensor, tensor), List.of(tensor));
        GradientDescentTest.assertRejects(
                IllegalArgumentException.class, 0.5f, List.of(tensor), List.of(tensor, tensor));
        GradientDescentTest.assertRejects(IllegalArgumentException.class, 0.5f, List.of(), List.of(tensor));
    }

    /// {@summary 組になるパラメータと勾配の形状が違えば，要素の数が同じでも，ブロードキャストで広げられる形状でも，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsDifferentShapes() {
        // 要素の数が違う形状
        GradientDescentTest.assertRejectsShapes(new int[] {2, 3}, new int[] {2, 2});

        // 要素の数が同じ形状
        GradientDescentTest.assertRejectsShapes(new int[] {2, 3}, new int[] {3, 2});

        // 要素を持たない形状どうし
        GradientDescentTest.assertRejectsShapes(new int[] {0, 3}, new int[] {3, 0});

        // ブロードキャストで広げられる形状
        GradientDescentTest.assertRejectsShapes(new int[] {2, 3}, new int[] {1, 3});
        GradientDescentTest.assertRejectsShapes(new int[] {2, 3}, new int[] {3});
        GradientDescentTest.assertRejectsShapes(new int[] {2, 3}, new int[0]);
        GradientDescentTest.assertRejectsShapes(new int[0], new int[] {2, 3});
    }

    /// {@summary パラメータと`学習率 * 勾配`が同じ符号の無限大なら，[ArithmeticException]を投げる．}  
    @Test
    void rejectsInfinitiesOfSameSign() {
        // 符号ごとに，勾配が無限大の場合と，学習率と勾配の積が範囲を超える場合を確かめる
        for (float sign : new float[] {1, -1}) {
            List<Tensor> parameters = List.of(TestTensors.vector(1, sign * Float.POSITIVE_INFINITY));
            GradientDescentTest.assertRejects(ArithmeticException.class, 0.5f, parameters, parameters);
            GradientDescentTest.assertRejects(
                    ArithmeticException.class, Float.MAX_VALUE, parameters, List.of(TestTensors.vector(0, sign * 2)));
        }
    }

    /// {@summary パラメータか勾配が無限大の要素と，計算の途中の値か結果が`float`の範囲を超える要素は，パラメータと`学習率 * 勾配`が同じ符号の無限大でなければ，無限大になる．}  
    @Test
    void becomesInfiniteForOtherInfinitiesAndOverflow() {
        // 符号ごとに確かめる
        for (float sign : new float[] {1, -1}) {
            float infinity = sign * Float.POSITIVE_INFINITY;
            Tensor finite = TestTensors.vector(1);
            Tensor infinite = TestTensors.vector(infinity);
            Tensor opposite = TestTensors.vector(-infinity);

            // パラメータだけが無限大の場合
            GradientDescentTest.assertUpdate(new float[] {infinity}, 0.5f, infinite, finite);

            // 勾配だけが無限大の場合
            GradientDescentTest.assertUpdate(new float[] {-infinity}, 0.5f, finite, infinite);

            // パラメータと勾配の両方が無限大で，符号が互いに逆の場合
            GradientDescentTest.assertUpdate(new float[] {infinity}, 0.5f, infinite, opposite);

            // 学習率と勾配の積が範囲を超える場合
            GradientDescentTest.assertUpdate(
                    new float[] {-infinity}, Float.MAX_VALUE, finite, TestTensors.vector(sign * 2));

            // 積は範囲に収まり，差が範囲を超える場合
            GradientDescentTest.assertUpdate(
                    new float[] {-infinity},
                    1,
                    TestTensors.vector(-sign * Float.MAX_VALUE),
                    TestTensors.vector(sign * Float.MAX_VALUE));
        }
    }

    /// {@summary 1組のパラメータと勾配で1回更新した値が，正解の値と厳密に一致することを確かめる．}  
    ///
    /// @param expected 正解の値  
    /// @param learningRate 学習率  
    /// @param parameter 次元数1のパラメータ  
    /// @param gradient 勾配  
    private static void assertUpdate(float[] expected, float learningRate, Tensor parameter, Tensor gradient) {
        List<Tensor> updated = new GradientDescent(learningRate).update(List.of(parameter), List.of(gradient));
        Assertions.assertEquals(1, updated.size());
        TestTensors.assertTensor(new int[] {expected.length}, expected, updated.get(0));
    }

    /// {@summary 更新のときに，指定した例外を投げることを確かめる．}  
    ///
    /// @param exception 例外の型  
    /// @param learningRate 学習率  
    /// @param parameters パラメータの一覧  
    /// @param gradients 勾配の一覧  
    private static void assertRejects(
            Class<? extends Exception> exception,
            float learningRate,
            List<Tensor> parameters,
            List<Tensor> gradients) {
        Optimizer optimizer = new GradientDescent(learningRate);
        Assertions.assertThrows(exception, () -> optimizer.update(parameters, gradients));
    }

    /// {@summary 指定した形状のパラメータと勾配の組が2番目にあるときに，[IllegalArgumentException]を投げることを確かめる．}  
    ///
    /// @param parameterShape パラメータの形状  
    /// @param gradientShape 勾配の形状  
    private static void assertRejectsShapes(int[] parameterShape, int[] gradientShape) {
        Tensor tensor = TestTensors.vector(1, 2);
        GradientDescentTest.assertRejects(
                IllegalArgumentException.class,
                0.5f,
                List.of(tensor, TestTensors.zeros(parameterShape)),
                List.of(tensor, TestTensors.zeros(gradientShape)));
    }
}
