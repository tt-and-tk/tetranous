package tetranous.nn;

import java.util.List;
import java.util.function.DoubleUnaryOperator;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [ActivationFunction]のテスト．}  
class ActivationFunctionTest {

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

    /// {@summary 次元数2のテンソルに施すと，形状が保たれ，要素ごとに計算される(全定数)．}  
    @Test
    void appliesElementwiseToMatrix() {
        Tensor input = Tensor.of(new int[] {2, 3}, new float[] {-2, -1, 0, 1, 2, 3});

        // 定数ごとに，形状と各要素の値を正解と比べる
        for (ActivationFunction function : ActivationFunction.values()) {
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
    /// @param function 正解の値を求める活性化関数  
    /// @return `function`の定義の式の値を，[Math]の`double`の計算で求める関数  
    static DoubleUnaryOperator definition(ActivationFunction function) {
        return switch (function) {
            case IDENTITY -> x -> x;
            case SIGMOID -> x -> 1 / (1 + Math.exp(-x));
            case TANH -> Math::tanh;
            case RELU -> x -> Math.max(x, 0);
        };
    }
}
