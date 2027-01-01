package tetranous.tensor;

import java.util.Collections;
import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/// {@summary [Tensor]の自動微分のテスト．}  
class TensorGradientTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 同じ値から作った独立変数を区別し，同じ独立変数を複数回指定しても，指定順に勾配を返す．}  
    @Test
    void returnsGradientsInRequestedOrder() {
        Tensor x = Tensor.scalar(3).withGradient();
        Tensor y = x.withGradient();
        Tensor loss = x.subtract(y);
        Assertions.assertEquals(0, x.backward(List.of(y)).getFirst().get());
        List<Tensor> gradients = loss.backward(List.of(y, x, y));
        Assertions.assertEquals(3, gradients.size());
        Assertions.assertEquals(-1, gradients.get(0).get());
        Assertions.assertEquals(1, gradients.get(1).get());
        Assertions.assertEquals(-1, gradients.get(2).get());
        Assertions.assertThrows(UnsupportedOperationException.class, gradients::clear);
        Assertions.assertTrue(loss.backward(List.of()).isEmpty());
    }

    /// {@summary 同じ中間値を通る経路の勾配を足し，逆伝播を繰り返しても結果は変わらない．}  
    @Test
    void accumulatesPathsWithinEachCall() {
        Tensor x = Tensor.scalar(2).withGradient();
        Tensor square = x.multiply(x);
        Tensor loss = square.add(square.multiply(square));

        // xの2乗と4乗の和の導関数は，xが2のとき4 + 32になる
        Assertions.assertEquals(36, loss.backward(List.of(x)).getFirst().get());
        Assertions.assertEquals(36, loss.backward(List.of(x)).getFirst().get());
        Assertions.assertEquals(4, square.backward(List.of(x)).getFirst().get());
        Assertions.assertEquals(1, x.backward(List.of(x)).getFirst().get());
    }

    /// {@summary 計算が深くても，独立変数まで勾配が届く．}  
    @Test
    void propagatesThroughDeepGraph() {
        Tensor x = Tensor.scalar(1).withGradient();
        Tensor loss = x;

        // 1を繰り返し足す
        Tensor one = Tensor.scalar(1);
        for (int i = 0; i < 20000; i++) {
            loss = loss.add(one);
        }

        Assertions.assertEquals(1, loss.backward(List.of(x)).getFirst().get());
    }

    /// {@summary detachは値と形状を保ち，計算の記録を外す．勾配にも記録は無い．}  
    @Test
    void detachesValuesAndGradients() {
        Tensor x = Tensor.of(new int[] {2}, new float[] {2, 4}).withGradient();
        Tensor detached = x.multiply(x).detach();
        Assertions.assertArrayEquals(x.shape(), detached.shape());
        Assertions.assertArrayEquals(new float[] {4, 16}, detached.toArray());
        Tensor unused = detached.sum().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(x.shape(), unused.shape());
        Assertions.assertArrayEquals(new float[2], unused.toArray());

        // 積の片方だけが独立変数なので，勾配はもう片方の値を要素数で割った値になる
        Tensor gradient = x.multiply(detached).mean().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(new float[] {2, 8}, gradient.toArray());
        Assertions.assertEquals(10, gradient.sum().get());
    }

    /// {@summary 形状の変更と転置の逆伝播では，勾配の各要素を入力の位置に戻す．}  
    @Test
    void restoresShapeAndOrder() {
        Tensor x = Tensor.of(new int[] {4}, new float[] {1, 2, 3, 4}).withGradient();
        Tensor weights = Tensor.of(new int[] {2, 2}, new float[] {4, 8, 12, 16});
        Tensor loss = x.reshape(2, 2).transpose().multiply(weights).mean();
        Tensor gradient = loss.backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(x.shape(), gradient.shape());
        Assertions.assertArrayEquals(new float[] {1, 3, 2, 4}, gradient.toArray());
    }

    /// {@summary ブロードキャストの逆伝播では，追加した次元と長さ1から広げた次元に沿って勾配を足す．}  
    @Test
    void sumsOverBroadcastDimensions() {
        Tensor x = Tensor.of(new int[] {2, 1}, new float[] {1, 2}).withGradient();
        Tensor weights = Tensor.of(new int[] {2, 2, 2}, new float[] {1, 2, 3, 4, 5, 6, 7, 8});
        Tensor loss = weights.multiply(x.broadcastTo(2, 2, 2)).mean();
        Tensor gradient = loss.backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(x.shape(), gradient.shape());
        Assertions.assertArrayEquals(new float[] {1.75f, 2.75f}, gradient.toArray());
    }

    /// {@summary 商の逆伝播では，割られる側に`1 / b`倍，割る側に`-a / b^2`倍の勾配を伝える．}  
    @Test
    void differentiatesQuotient() {
        Tensor a = Tensor.of(new int[] {2}, new float[] {6, -2}).withGradient();
        Tensor b = Tensor.of(new int[] {2}, new float[] {2, 4}).withGradient();
        Tensor weights = Tensor.of(new int[] {2}, new float[] {2, 8});
        List<Tensor> gradients = a.divide(b).multiply(weights).sum().backward(List.of(a, b));
        Assertions.assertArrayEquals(new float[] {1, 2}, gradients.get(0).toArray());
        Assertions.assertArrayEquals(new float[] {-3, 1}, gradients.get(1).toArray());

        // 片方だけが独立変数の場合も，同じ勾配を求める
        Tensor numeratorLoss = a.divide(b.detach()).multiply(weights).sum();
        Tensor denominatorLoss = a.detach().divide(b).multiply(weights).sum();
        Assertions.assertArrayEquals(new float[] {1, 2}, numeratorLoss.backward(List.of(a)).getFirst().toArray());
        Assertions.assertArrayEquals(new float[] {-3, 1}, denominatorLoss.backward(List.of(b)).getFirst().toArray());
    }

    /// {@summary 商の左右に同じ独立変数を使うと，左右からの勾配を足して0になる．}  
    @Test
    void differentiatesQuotientOfSameVariable() {
        Tensor x = Tensor.of(new int[] {2}, new float[] {2, 4}).withGradient();
        Tensor gradient = x.divide(x).sum().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(new float[] {0, 0}, gradient.toArray());
    }

    /// {@summary 割る側の2乗が`float`で0になる小さい値でも，割る側についての勾配を求められる．}  
    @Test
    void differentiatesQuotientOfTinyValues() {
        Tensor a = Tensor.scalar(1e-30f);
        Tensor b = Tensor.scalar(1e-30f).withGradient();
        Assertions.assertEquals(-1e30f, a.divide(b).backward(List.of(b)).getFirst().get(), 1e24f);
    }

    /// {@summary 符号の反転の逆伝播では，勾配の符号を反転する．}  
    @Test
    void differentiatesNegation() {
        Tensor x = Tensor.of(new int[] {2}, new float[] {1, -2}).withGradient();
        Tensor weights = Tensor.of(new int[] {2}, new float[] {3, -4});
        Tensor gradient = x.negate().multiply(weights).sum().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(new float[] {-3, 4}, gradient.toArray());
    }

    /// {@summary 指数関数の逆伝播では，勾配に指数関数の値を掛ける．}  
    @Test
    void differentiatesExponential() {
        Tensor x = Tensor.of(new int[] {3}, new float[] {0, 1, -1}).withGradient();
        Tensor weights = Tensor.of(new int[] {3}, new float[] {2, 3, 4});
        Tensor gradient = x.exp().multiply(weights).sum().backward(List.of(x)).getFirst();
        float[] expected = {2, (float) (3 * Math.E), (float) (4 / Math.E)};
        Assertions.assertArrayEquals(expected, gradient.toArray(), 1e-6f);
    }

    /// {@summary 自然対数の逆伝播では，勾配を入力の値で割る．}  
    @Test
    void differentiatesLogarithm() {
        Tensor x = Tensor.of(new int[] {2}, new float[] {2, 0.5f}).withGradient();
        Tensor weights = Tensor.of(new int[] {2}, new float[] {3, 4});
        Tensor gradient = x.log().multiply(weights).sum().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(new float[] {1.5f, 8}, gradient.toArray());
    }

    /// {@summary すべての要素の和と平均の逆伝播では，全要素に同じ勾配を配り，平均では要素の数で割る．}  
    @Test
    void differentiatesSumAndMeanOfAllElements() {
        Tensor x = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4}).withGradient();
        Tensor sumGradient = x.sum().backward(List.of(x)).getFirst();
        Tensor meanGradient = x.mean().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(x.shape(), sumGradient.shape());
        Assertions.assertArrayEquals(new float[] {1, 1, 1, 1}, sumGradient.toArray());
        Assertions.assertArrayEquals(x.shape(), meanGradient.shape());
        Assertions.assertArrayEquals(new float[] {0.25f, 0.25f, 0.25f, 0.25f}, meanGradient.toArray());
    }

    /// {@summary 指定した次元の和と平均の逆伝播では，結果の各要素の勾配を，その要素を求めるのに使った要素に配る．}  
    @Test
    void differentiatesSumAndMeanAlongDimension() {
        Tensor x = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6}).withGradient();

        // 次元0では，結果の各列の勾配を，その列の2つの要素に配る
        Tensor columnWeights = Tensor.of(new int[] {1, 3}, new float[] {2, 4, 6});
        Tensor columnSum = x.sum(0).multiply(columnWeights).sum();
        Tensor columnMean = x.mean(0).multiply(columnWeights).sum();
        Assertions.assertArrayEquals(
                new float[] {2, 4, 6, 2, 4, 6}, columnSum.backward(List.of(x)).getFirst().toArray());
        Assertions.assertArrayEquals(
                new float[] {1, 2, 3, 1, 2, 3}, columnMean.backward(List.of(x)).getFirst().toArray());

        // 次元1では，結果の各行の勾配を，その行の3つの要素に配る
        Tensor rowWeights = Tensor.of(new int[] {2, 1}, new float[] {3, 6});
        Tensor rowSum = x.sum(1).multiply(rowWeights).sum();
        Tensor rowMean = x.mean(1).multiply(rowWeights).sum();
        Assertions.assertArrayEquals(
                new float[] {3, 3, 3, 6, 6, 6}, rowSum.backward(List.of(x)).getFirst().toArray());
        Assertions.assertArrayEquals(
                new float[] {1, 1, 1, 2, 2, 2}, rowMean.backward(List.of(x)).getFirst().toArray());
    }

    /// {@summary 要素を持たない独立変数の和を逆伝播すると，同じ形状の要素を持たない勾配になる．}  
    @Test
    void differentiatesSumOfEmptyTensor() {
        Tensor x = Tensor.of(new int[] {2, 0}, new float[0]).withGradient();

        // 指定した次元の和を経由する場合と，すべての要素の和を直接求める場合を確かめる
        for (Tensor loss : List.of(x.sum(1).sum(), x.sum())) {
            Tensor gradient = loss.backward(List.of(x)).getFirst();
            Assertions.assertArrayEquals(new int[] {2, 0}, gradient.shape());
            Assertions.assertArrayEquals(new float[0], gradient.toArray());
        }
    }

    /// {@summary ブロードキャストで要素が無くなれば，行列積から逆伝播した勾配は元の形状で全要素が0になる．}  
    @Test
    void propagatesThroughEmptyMatrices() {
        Tensor x = Tensor.scalar(2).withGradient();
        Tensor y = Tensor.of(new int[] {0, 3}, new float[0]).withGradient();
        Tensor loss = x.broadcastTo(2, 0).matrixMultiply(y).mean();
        List<Tensor> gradients = loss.backward(List.of(x, y));
        Assertions.assertEquals(0, gradients.get(0).get());
        Assertions.assertArrayEquals(y.shape(), gradients.get(1).shape());
        Assertions.assertArrayEquals(new float[0], gradients.get(1).toArray());
        Assertions.assertThrows(IllegalArgumentException.class, y::mean);
    }

    /// {@summary mapは入力の各要素と同じ位置の出力についての勾配を逆伝播の関数に渡す．}  
    @Test
    void mapsValuesAndGradientsElementwise() {
        Tensor x = Tensor.of(new int[] {2}, new float[] {-2, 3}).withGradient();
        Tensor cube = x.map(value -> value * value * value, (value, gradient) -> 3 * value * value * gradient);
        Assertions.assertArrayEquals(x.shape(), cube.shape());
        Assertions.assertArrayEquals(new float[] {-8, 27}, cube.toArray());

        // 平均をとるので，3乗の導関数の値にそれぞれ1/2を掛ける
        Tensor gradient = cube.mean().backward(List.of(x)).getFirst();
        Assertions.assertArrayEquals(x.shape(), gradient.shape());
        Assertions.assertArrayEquals(new float[] {6, 13.5f}, gradient.toArray());
    }

    /// {@summary mapは要素が無い場合も関数の指定を検査する．}  
    @Test
    void requiresBothFunctionsForEmptyInput() {
        Tensor empty = Tensor.of(new int[] {2, 0}, new float[0]);
        Assertions.assertThrows(NullPointerException.class, () -> empty.map(null, (x, gradient) -> gradient));
        Assertions.assertThrows(NullPointerException.class, () -> empty.map(x -> x, null));
        Tensor result = empty.map(x -> x, (x, gradient) -> gradient);
        Assertions.assertArrayEquals(empty.shape(), result.shape());
    }

    /// {@summary mapで指定した関数がNaNを返すと，その関数を使うときに例外を投げる．}  
    @Test
    void rejectsNaNFromEitherFunction() {
        Tensor x = Tensor.scalar(2).withGradient();
        Assertions.assertThrows(ArithmeticException.class, () -> x.map(value -> Float.NaN, (value, gradient) -> gradient));
        Tensor loss = x.map(value -> value, (value, gradient) -> Float.NaN);
        Assertions.assertThrows(ArithmeticException.class, () -> loss.backward(List.of(x)));
    }

    /// {@summary 逆伝播で正の無限大と負の無限大の勾配が合流すると，[ArithmeticException]を投げる．}  
    @Test
    void rejectsOppositeInfiniteGradients() {
        Tensor x = Tensor.scalar(0).withGradient();
        Tensor scale = Tensor.scalar(Float.MAX_VALUE);
        Tensor doubled = x.multiply(scale).multiply(Tensor.scalar(2));
        Tensor loss = doubled.subtract(x.multiply(scale).multiply(Tensor.scalar(2)));
        Assertions.assertThrows(ArithmeticException.class, () -> loss.backward(List.of(x)));
    }

    /// {@summary 損失がスカラーでない場合と，独立変数以外の値を指定した場合に例外を投げる．}  
    @Test
    void rejectsInvalidLossAndIndependentVariables() {
        Tensor x = Tensor.scalar(2).withGradient();
        Tensor loss = x.multiply(x);
        Assertions.assertThrows(IllegalArgumentException.class, () -> loss.reshape(1).backward(List.of(x)));
        Assertions.assertThrows(IllegalArgumentException.class, () -> loss.backward(List.of(x.detach())));
        Assertions.assertThrows(IllegalArgumentException.class, () -> loss.backward(List.of(loss)));
        Assertions.assertThrows(NullPointerException.class, () -> loss.backward(null));
        Assertions.assertThrows(NullPointerException.class, () -> loss.backward(Collections.singletonList(null)));
    }

    /// {@summary 記録のある値を自動微分に対応していない演算に使うと，[UnsupportedOperationException]を投げる．}  
    @Test
    void rejectsUnsupportedOperations() {
        Tensor constant = Tensor.scalar(2).reshape(1);
        Tensor x = constant.withGradient().add(constant);
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.maximum(constant));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> constant.maximum(x));
        Assertions.assertThrows(UnsupportedOperationException.class, x::max);
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.max(0));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.argmax(0));
    }
}
