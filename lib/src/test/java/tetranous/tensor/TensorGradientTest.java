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

    /// {@summary 同じ値から作った変数を区別し，同じ変数を複数回指定しても，指定順に勾配を返す．}  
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

    /// {@summary 計算が深くても，変数まで勾配が届く．}  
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

        // 積の片方だけが変数なので，勾配はもう片方の値を要素数で割った値になる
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

    /// {@summary シグモイド関数とtanhの出力が値域の端に丸められても，入力についての勾配を求められる．}  
    @Test
    void preservesGradientsNearSaturation() {
        Tensor scale = Tensor.scalar(1e8f);

        // 導関数は正負の入力で同じ値になる
        for (int sign : new int[] {-1, 1}) {
            Tensor x = Tensor.scalar(sign * 20).withGradient();
            Tensor y = Tensor.scalar(sign * 10).withGradient();
            Tensor sigmoidLoss = x.sigmoid().multiply(scale);
            Tensor tanhLoss = y.tanh().multiply(scale);
            Assertions.assertEquals(0.20611536f, sigmoidLoss.backward(List.of(x)).getFirst().get(), 1e-7f);
            Assertions.assertEquals(0.82446146f, tanhLoss.backward(List.of(y)).getFirst().get(), 1e-7f);
        }
    }

    /// {@summary シグモイド関数とtanhでは，無限大と負の最大絶対値の入力に対する勾配が0になる．}  
    @Test
    void differentiatesSaturatedActivations() {
        Tensor x = Tensor.of(new int[] {4}, new float[] {Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, 0, Float.POSITIVE_INFINITY})
                .withGradient();
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0.0625f, 0}, x.sigmoid().mean().backward(List.of(x)).getFirst().toArray());
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0.25f, 0}, x.tanh().mean().backward(List.of(x)).getFirst().toArray());
    }

    /// {@summary ReLUの逆伝播では入力が正の要素だけに勾配が届く．}  
    @Test
    void reluBlocksGradientsAtBothZeros() {
        Tensor x = Tensor.of(new int[] {4}, new float[] {-1, -0.0f, 0, 2}).withGradient();
        Assertions.assertArrayEquals(
                new float[] {0, 0, 0, 0.25f}, x.relu().mean().backward(List.of(x)).getFirst().toArray());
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

    /// {@summary 損失がスカラーでない場合と，変数以外の値を指定した場合に例外を投げる．}  
    @Test
    void rejectsInvalidLossAndVariables() {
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
        Tensor x = constant.withGradient().relu();
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.divide(constant));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> constant.divide(x));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.maximum(constant));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> constant.maximum(x));
        Assertions.assertThrows(UnsupportedOperationException.class, x::negate);
        Assertions.assertThrows(UnsupportedOperationException.class, x::exp);
        Assertions.assertThrows(UnsupportedOperationException.class, x::log);
        Assertions.assertThrows(UnsupportedOperationException.class, x::sum);
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.sum(0));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.mean(0));
        Assertions.assertThrows(UnsupportedOperationException.class, x::max);
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.max(0));
        Assertions.assertThrows(UnsupportedOperationException.class, () -> x.argmax(0));
    }
}
