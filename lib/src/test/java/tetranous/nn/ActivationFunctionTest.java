package tetranous.nn;

import java.util.Arrays;
import java.util.List;
import java.util.function.DoubleUnaryOperator;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [ActivationFunction]のテスト．}  
class ActivationFunctionTest {

    /// {@summary 要素ごとに計算する活性化関数の一覧．[#definition(ActivationFunction)]で正解の値を求められる．}  
    static final List<ActivationFunction> ELEMENTWISE_FUNCTIONS = List.of(
            ActivationFunction.IDENTITY, ActivationFunction.SIGMOID, ActivationFunction.TANH, ActivationFunction.RELU);

    /// {@summary 結果と正解の値の差として許す絶対誤差．}  
    private static final double TOLERANCE = 1e-6;

    /// {@summary 代表的な値として使う，負・0・正の入力．}  
    private static final float[] TYPICAL_INPUTS = {-3, -1, -0.5f, 0, 0.5f, 1, 3};

    /// {@summary 絶対値の大きい値と無限大として使う，負の側と正の側の入力．}  
    private static final float[] LARGE_INPUTS = {
        Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, -100, 100, Float.MAX_VALUE, Float.POSITIVE_INFINITY
    };

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary `IDENTITY`は，代表的な値をそのまま返す．}  
    @Test
    void identityMatchesDefinition() {
        ActivationFunctionTest.assertMatches(ActivationFunction.IDENTITY, ActivationFunctionTest.TYPICAL_INPUTS);
    }

    /// {@summary `SIGMOID`は，代表的な値で`1 / (1 + exp(-x))`の`double`の計算と1e-6の誤差で一致する．}  
    @Test
    void sigmoidMatchesDefinition() {
        ActivationFunctionTest.assertMatches(ActivationFunction.SIGMOID, ActivationFunctionTest.TYPICAL_INPUTS);
    }

    /// {@summary `TANH`は，代表的な値で[Math#tanh(double)]と1e-6の誤差で一致する．}  
    @Test
    void tanhMatchesDefinition() {
        ActivationFunctionTest.assertMatches(ActivationFunction.TANH, ActivationFunctionTest.TYPICAL_INPUTS);
    }

    /// {@summary `RELU`は，代表的な値で`max(x, 0)`の`double`の計算と一致する．}  
    @Test
    void reluMatchesDefinition() {
        ActivationFunctionTest.assertMatches(ActivationFunction.RELU, ActivationFunctionTest.TYPICAL_INPUTS);
    }

    /// {@summary `TANH`は，0の近くの値でも[Math#tanh(double)]と1e-6の誤差で一致する．}  
    @Test
    void tanhMatchesNearZero() {
        ActivationFunctionTest.assertMatches(ActivationFunction.TANH, new float[] {-1e-3f, -1e-4f, 1e-4f, 1e-3f});
    }

    /// {@summary `TANH`は，絶対値が約3e-8未満の入力(±1e-8)で，結果が0になる．}  
    @Test
    void tanhIsZeroForTinyValues() {
        Tensor output = ActivationFunction.TANH.apply(TestTensors.vector(-1e-8f, 1e-8f));
        Assertions.assertArrayEquals(new float[] {0, 0}, output.toArray());
    }

    /// {@summary 次元数2のテンソルに施すと，形状が保たれ，要素ごとに計算される(要素ごとに計算する全定数)．}  
    @Test
    void appliesElementwiseToMatrix() {
        Tensor input = Tensor.of(new int[] {2, 3}, new float[] {-2, -1, 0, 1, 2, 3});

        // 定数ごとに，形状と各要素の値を正解と比べる
        for (ActivationFunction function : ActivationFunctionTest.ELEMENTWISE_FUNCTIONS) {
            Tensor output = function.apply(input);
            Assertions.assertArrayEquals(new int[] {2, 3}, output.shape());
            DoubleUnaryOperator definition = ActivationFunctionTest.definition(function);
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 3; column++) {
                    double expected = definition.applyAsDouble(input.get(row, column));
                    Assertions.assertEquals(expected, output.get(row, column), ActivationFunctionTest.TOLERANCE);
                }
            }
        }
    }

    /// {@summary `IDENTITY`は，絶対値の大きい値と無限大をそのまま返す．}  
    @Test
    void identityKeepsLargeValues() {
        Tensor output = ActivationFunction.IDENTITY.apply(TestTensors.vector(ActivationFunctionTest.LARGE_INPUTS));
        Assertions.assertArrayEquals(ActivationFunctionTest.LARGE_INPUTS, output.toArray());
    }

    /// {@summary `SIGMOID`は，絶対値の大きい値と無限大で，例外を投げずに負の側は0，正の側は1になる．}  
    @Test
    void sigmoidSaturatesForLargeValues() {
        float[] expected = {0, 0, 0, 1, 1, 1};
        Tensor output = ActivationFunction.SIGMOID.apply(TestTensors.vector(ActivationFunctionTest.LARGE_INPUTS));
        Assertions.assertArrayEquals(expected, output.toArray(), (float) ActivationFunctionTest.TOLERANCE);
    }

    /// {@summary `SIGMOID`は，`exp(-x)`が`float`で無限大になる境界の前後(-88と-89)で，例外を投げずに0の近くの値になる．}  
    @Test
    void sigmoidStaysNearZeroAroundOverflow() {
        Tensor output = ActivationFunction.SIGMOID.apply(TestTensors.vector(-88, -89));
        Assertions.assertArrayEquals(new float[] {0, 0}, output.toArray(), (float) ActivationFunctionTest.TOLERANCE);
    }

    /// {@summary `TANH`は，絶対値の大きい値と無限大で，例外を投げずに負の側は-1，正の側は1になる．}  
    @Test
    void tanhSaturatesForLargeValues() {
        float[] expected = {-1, -1, -1, 1, 1, 1};
        Tensor output = ActivationFunction.TANH.apply(TestTensors.vector(ActivationFunctionTest.LARGE_INPUTS));
        Assertions.assertArrayEquals(expected, output.toArray(), (float) ActivationFunctionTest.TOLERANCE);
    }

    /// {@summary `RELU`は，絶対値の大きい値と無限大で，例外を投げずに負の側は0，正の側はそのままの値になる．}  
    @Test
    void reluHandlesLargeValues() {
        float[] expected = {0, 0, 0, 100, Float.MAX_VALUE, Float.POSITIVE_INFINITY};
        Tensor output = ActivationFunction.RELU.apply(TestTensors.vector(ActivationFunctionTest.LARGE_INPUTS));
        Assertions.assertArrayEquals(expected, output.toArray());
    }

    /// {@summary `IDENTITY`は，入力と同じインスタンスを返す．}  
    @Test
    void identityReturnsSameInstance() {
        Tensor input = TestTensors.vector(1, 2);
        Assertions.assertSame(input, ActivationFunction.IDENTITY.apply(input));
    }

    /// {@summary `RELU`は，`-0`を`0`にする．}  
    @Test
    void reluTurnsNegativeZeroIntoZero() {
        Tensor output = ActivationFunction.RELU.apply(Tensor.scalar(-0.0f));
        Assertions.assertEquals(Float.floatToRawIntBits(0.0f), Float.floatToRawIntBits(output.get()));
    }

    /// {@summary 要素を持たないテンソルには，同じ形状の要素を持たないテンソルを返す(全定数)．}  
    @Test
    void emptyTensorKeepsShape() {
        Tensor input = Tensor.of(new int[] {2, 0, 3}, new float[0]);

        // 定数ごとに，結果の形状と要素を確かめる
        for (ActivationFunction function : ActivationFunction.values()) {
            Tensor output = function.apply(input);
            Assertions.assertArrayEquals(new int[] {2, 0, 3}, output.shape());
            Assertions.assertArrayEquals(new float[0], output.toArray());
        }
    }

    /// {@summary シグモイド関数とtanhの出力が値域の端に丸められても，入力についての勾配を求められる．}  
    @Test
    void preservesGradientsNearSaturation() {
        Tensor scale = Tensor.scalar(1e8f);

        // 導関数は正負の入力で同じ値になる
        for (int sign : new int[] {-1, 1}) {
            Tensor x = Tensor.scalar(sign * 20).withGradient();
            Tensor y = Tensor.scalar(sign * 10).withGradient();
            Tensor sigmoidLoss = ActivationFunction.SIGMOID.apply(x).multiply(scale);
            Tensor tanhLoss = ActivationFunction.TANH.apply(y).multiply(scale);
            Assertions.assertEquals(0.20611536f, sigmoidLoss.backward(List.of(x)).getFirst().get(), 1e-7f);
            Assertions.assertEquals(0.82446146f, tanhLoss.backward(List.of(y)).getFirst().get(), 1e-7f);
        }
    }

    /// {@summary シグモイド関数とtanhでは，正負の無限大と`-Float.MAX_VALUE`の入力に対する勾配が0になる．}  
    @Test
    void differentiatesSaturatedActivations() {
        Tensor x = Tensor.of(new int[] {4}, new float[] {Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, 0, Float.POSITIVE_INFINITY})
                .withGradient();
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0.0625f, 0}, ActivationFunction.SIGMOID.apply(x).mean().backward(List.of(x)).getFirst().toArray());
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0.25f, 0}, ActivationFunction.TANH.apply(x).mean().backward(List.of(x)).getFirst().toArray());
    }

    /// {@summary ReLUの逆伝播では入力が正の要素だけに勾配が届く．}  
    @Test
    void reluBlocksGradientsAtBothZeros() {
        Tensor x = Tensor.of(new int[] {4}, new float[] {-1, -0.0f, 0, 2}).withGradient();
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0, 0.25f}, ActivationFunction.RELU.apply(x).mean().backward(List.of(x)).getFirst().toArray());
    }

    /// {@summary ReLUの入力が0以下なら，出力についての勾配が無限大でも入力についての勾配は0になる．}  
    @Test
    void reluBlocksInfiniteGradient() {
        // 負の値と正負の0について，逆伝播の途中で勾配が無限大になる場合を確かめる
        for (float input : new float[] {-1, -0.0f, 0.0f}) {
            Tensor x = Tensor.scalar(input).withGradient();
            Tensor output = ActivationFunction.RELU.apply(x);
            Tensor loss = output.multiply(Tensor.scalar(Float.MAX_VALUE)).multiply(Tensor.scalar(2));
            Assertions.assertEquals(0, loss.backward(List.of(x)).getFirst().get(), "入力" + input);
        }
    }

    /// {@summary 導関数の値がfloatで0に丸められると，出力についての勾配が大きくても入力についての勾配は0になる．}  
    @Test
    void roundsDerivativeBeforeMultiplyingGradient() {
        Tensor x = Tensor.scalar(110).withGradient();
        Tensor y = Tensor.scalar(55).withGradient();
        Tensor scale = Tensor.scalar(1e30f);

        // どちらの導関数の計算でも，exp(-110)の値がfloatで0になる
        Tensor sigmoidLoss = ActivationFunction.SIGMOID.apply(x).multiply(scale);
        Tensor tanhLoss = ActivationFunction.TANH.apply(y).multiply(scale);
        Assertions.assertEquals(0, sigmoidLoss.backward(List.of(x)).getFirst().get());
        Assertions.assertEquals(0, tanhLoss.backward(List.of(y)).getFirst().get());
    }

    /// {@summary `SOFTMAX`は，次元数2のテンソルの行ごとに，定義の式の`double`の計算と1e-6の誤差で一致する．}  
    @Test
    void softmaxMatchesDefinitionForEachRow() {
        Tensor input = TestTensors.matrix(new float[][] {{1, 2, 3}, {-0.5f, 0, 2}});
        ActivationFunctionTest.assertSoftmaxMatches(input, new double[] {1, 2, 3}, new double[] {-0.5, 0, 2});
    }

    /// {@summary `SOFTMAX`では，ある行の入力を変えても，ほかの行の結果は変わらない．}  
    @Test
    void softmaxComputesRowsIndependently() {
        Tensor output = ActivationFunction.SOFTMAX.apply(TestTensors.matrix(new float[][] {{1, 2, 3}, {0, 1, 0}}));
        Tensor changed = ActivationFunction.SOFTMAX.apply(TestTensors.matrix(new float[][] {{1, 2, 3}, {50, -7, 9}}));

        // 変えていない1行目の結果を比べる
        for (int column = 0; column < 3; column++) {
            Assertions.assertEquals(output.get(0, column), changed.get(0, column));
        }
    }

    /// {@summary `SOFTMAX`は，次元数1と次元数3のテンソルでも，最後の次元に並ぶ値の組ごとに計算する．}  
    @Test
    void softmaxUsesLastDimension() {
        ActivationFunctionTest.assertSoftmaxMatches(TestTensors.vector(1, 2, 3), new double[] {1, 2, 3});
        Tensor input = Tensor.of(new int[] {2, 2, 2}, new float[] {1, 2, 3, 5, -1, 0, 4, 1});
        ActivationFunctionTest.assertSoftmaxMatches(
                input, new double[] {1, 2}, new double[] {3, 5}, new double[] {-1, 0}, new double[] {4, 1});
    }

    /// {@summary `SOFTMAX`の結果は，組のすべての要素に同じ値を足しても変わらない．}  
    @Test
    void softmaxIgnoresCommonShift() {
        Tensor output = ActivationFunction.SOFTMAX.apply(TestTensors.vector(1, 2, 3));
        Tensor shifted = ActivationFunction.SOFTMAX.apply(TestTensors.vector(101, 102, 103));
        Assertions.assertArrayEquals(output.toArray(), shifted.toArray());
    }

    /// {@summary `SOFTMAX`は，指数関数の値が`float`の範囲を超える大きい値でも，例外を投げずに値を求める．}  
    @Test
    void softmaxHandlesLargeValues() {
        // 差が同じ(2, 1, 0)の値と一致する
        Tensor large = ActivationFunction.SOFTMAX.apply(TestTensors.vector(1000, 999, 998));
        Tensor small = ActivationFunction.SOFTMAX.apply(TestTensors.vector(2, 1, 0));
        Assertions.assertArrayEquals(small.toArray(), large.toArray());

        // floatの有限の値の両端
        float max = Float.MAX_VALUE;
        TestTensors.assertTensor(
                new int[] {3, 2},
                new float[] {1, 0, 0.5f, 0.5f, 0.5f, 0.5f},
                ActivationFunction.SOFTMAX.apply(TestTensors.matrix(new float[][] {{max, -max}, {max, max}, {-max, -max}})));
    }

    /// {@summary `SOFTMAX`では，組の最大値より104小さい要素の結果は0に丸められ，103小さい要素の結果は0にならない．}  
    @Test
    void softmaxRoundsSmallProbabilitiesToZero() {
        Assertions.assertTrue(ActivationFunction.SOFTMAX.apply(TestTensors.vector(0, -103)).get(1) > 0);
        Assertions.assertEquals(0, ActivationFunction.SOFTMAX.apply(TestTensors.vector(0, -104)).get(1));
    }

    /// {@summary `SOFTMAX`では，負の無限大の要素の結果は0になり，ほかの要素だけで計算した値と一致する．}  
    @Test
    void softmaxGivesZeroForNegativeInfinity() {
        Tensor output = ActivationFunction.SOFTMAX.apply(TestTensors.vector(1, Float.NEGATIVE_INFINITY, 2));
        Tensor finite = ActivationFunction.SOFTMAX.apply(TestTensors.vector(1, 2));
        Assertions.assertArrayEquals(new float[] {finite.get(0), 0, finite.get(1)}, output.toArray());
    }

    /// {@summary `SOFTMAX`の逆伝播では，負の無限大の要素についての勾配は0になり，ほかの要素についての勾配は，その要素だけで計算した値と一致する．}  
    @Test
    void softmaxGivesZeroGradientForNegativeInfinity() {
        Tensor x = TestTensors.vector(1, Float.NEGATIVE_INFINITY, 2).withGradient();
        Tensor finite = TestTensors.vector(1, 2).withGradient();
        Tensor loss = ActivationFunction.SOFTMAX.apply(x).multiply(TestTensors.vector(3, 5, -1)).sum();
        Tensor finiteLoss = ActivationFunction.SOFTMAX.apply(finite).multiply(TestTensors.vector(3, -1)).sum();
        Tensor finiteGradient = finiteLoss.backward(List.of(finite)).getFirst();
        Assertions.assertArrayEquals(
                new float[] {finiteGradient.get(0), 0, finiteGradient.get(1)},
                loss.backward(List.of(x)).getFirst().toArray(),
                (float) ActivationFunctionTest.TOLERANCE);
    }

    /// {@summary `SOFTMAX`は，正の無限大の要素がある組か，すべての要素が負の無限大の組があれば，[ArithmeticException]を投げる．}  
    @Test
    void softmaxRejectsUndefinedInfinities() {
        float infinity = Float.POSITIVE_INFINITY;
        Tensor positive = TestTensors.matrix(new float[][] {{1, 2}, {infinity, 0}});
        Tensor negative = TestTensors.matrix(new float[][] {{1, 2}, {-infinity, -infinity}});
        Assertions.assertThrows(ArithmeticException.class, () -> ActivationFunction.SOFTMAX.apply(positive));
        Assertions.assertThrows(ArithmeticException.class, () -> ActivationFunction.SOFTMAX.apply(negative));
    }

    /// {@summary `SOFTMAX`は，最後の次元の長さが0のテンソルに，同じ形状の要素を持たないテンソルを返す．}  
    @Test
    void softmaxAcceptsEmptyLastDimension() {
        TestTensors.assertTensor(
                new int[] {2, 0}, new float[0], ActivationFunction.SOFTMAX.apply(TestTensors.zeros(2, 0)));
        TestTensors.assertTensor(
                new int[] {0}, new float[0], ActivationFunction.SOFTMAX.apply(TestTensors.zeros(0)));
    }

    /// {@summary `SOFTMAX`は，形状`()`のテンソルに[IllegalArgumentException]を投げる．}  
    @Test
    void softmaxRejectsScalar() {
        Tensor scalar = Tensor.scalar(1);
        Assertions.assertThrows(IllegalArgumentException.class, () -> ActivationFunction.SOFTMAX.apply(scalar));
    }

    /// {@summary `SOFTMAX`の入力についての勾配は，定義の式の`double`の計算の中央差分と1e-6の誤差で一致する．}  
    @Test
    void softmaxGradientMatchesCentralDifferences() {
        float[][] inputs = {{0.5f, -1, 2}, {1, 1, -0.5f}};
        float[][] weights = {{1, -2, 3}, {0.5f, 4, -1}};
        Tensor x = TestTensors.matrix(inputs).withGradient();
        Tensor loss = ActivationFunction.SOFTMAX.apply(x).multiply(TestTensors.matrix(weights)).sum();
        Tensor gradient = loss.backward(List.of(x)).getFirst();

        // 入力の要素を1つずつ変えて，同じ行の重み付き和の変化を求める
        double step = 1e-4;
        for (int row = 0; row < inputs.length; row++) {
            for (int column = 0; column < inputs[row].length; column++) {
                double[] upper = {inputs[row][0], inputs[row][1], inputs[row][2]};
                double[] lower = upper.clone();
                upper[column] += step;
                lower[column] -= step;
                double[] upperOutput = ActivationFunctionTest.softmaxDefinition(upper);
                double[] lowerOutput = ActivationFunctionTest.softmaxDefinition(lower);
                double difference = 0;
                for (int i = 0; i < upper.length; i++) {
                    difference += weights[row][i] * (upperOutput[i] - lowerOutput[i]);
                }
                Assertions.assertEquals(
                        difference / (2 * step), gradient.get(row, column), ActivationFunctionTest.TOLERANCE);
            }
        }
    }

    /// {@summary `null`を渡すと，[NullPointerException]を投げる(全定数)．}  
    @Test
    void rejectsNull() {
        // 定数ごとに，nullで例外を投げることを確かめる
        for (ActivationFunction function : ActivationFunction.values()) {
            Assertions.assertThrows(NullPointerException.class, () -> function.apply(null));
        }
    }

    /// {@summary 入力の値ごとに，結果が正解の値と1e-6の誤差で一致することを確かめる．}  
    ///
    /// @param function 確かめる活性化関数  
    /// @param inputs 入力の値  
    private static void assertMatches(ActivationFunction function, float[] inputs) {
        float[] outputs = function.apply(TestTensors.vector(inputs)).toArray();
        DoubleUnaryOperator definition = ActivationFunctionTest.definition(function);

        // 入力の値ごとに，結果を正解の値と比べる
        for (int i = 0; i < inputs.length; i++) {
            Assertions.assertEquals(
                    definition.applyAsDouble(inputs[i]), outputs[i], ActivationFunctionTest.TOLERANCE, "入力" + inputs[i]);
        }
    }

    /// {@summary 活性化関数の正解の値を`double`で求める関数を返す．}  
    ///
    /// @param function 正解の値を求める活性化関数．[#ELEMENTWISE_FUNCTIONS]のどれか  
    /// @return `function`の定義の式の値を，[Math]の`double`の計算で求める関数  
    /// @throws IllegalArgumentException `function`が要素ごとに計算する関数でない場合  
    static DoubleUnaryOperator definition(ActivationFunction function) {
        return switch (function) {
            case IDENTITY -> x -> x;
            case SIGMOID -> x -> 1 / (1 + Math.exp(-x));
            case TANH -> Math::tanh;
            case RELU -> x -> Math.max(x, 0);
            case SOFTMAX -> throw new IllegalArgumentException(function + "は要素ごとに計算する関数でない");
        };
    }

    /// {@summary 1組の値のsoftmaxの正解の値を，定義の式の`double`の計算で求める．}  
    ///
    /// @param group 1組の値  
    /// @return 各要素の指数関数の値を，組の全要素の指数関数の値の和で割った値  
    static double[] softmaxDefinition(double... group) {
        double sum = Arrays.stream(group).map(Math::exp).sum();
        return Arrays.stream(group).map(x -> Math.exp(x) / sum).toArray();
    }

    /// {@summary softmaxの結果の形状が入力と同じで，各組が正解の値と1e-6の誤差で一致することを確かめる．}  
    ///
    /// @param input 入力のテンソル  
    /// @param groups 入力の最後の次元に並ぶ値の組を，行優先の順に並べたもの  
    private static void assertSoftmaxMatches(Tensor input, double[]... groups) {
        Tensor output = ActivationFunction.SOFTMAX.apply(input);
        Assertions.assertArrayEquals(input.shape(), output.shape());
        float[] outputs = output.toArray();

        // 組ごとに，結果を正解の値と比べる
        int position = 0;
        for (double[] group : groups) {
            for (double expected : ActivationFunctionTest.softmaxDefinition(group)) {
                Assertions.assertEquals(expected, outputs[position], ActivationFunctionTest.TOLERANCE);
                position++;
            }
        }

        Assertions.assertEquals(outputs.length, position);
    }
}
