package tetranous.tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/// {@summary [Tensor]のテスト．}
class TensorTest {

    /// {@summary このクラスのテストを実行する前に，デバイスをCPUに設定する．}
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary `of`で作ったテンソルが，指定した形状と値を持つことを確かめる．}
    @Test
    void ofKeepsShapeAndValues() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        assertArrayEquals(new int[] {2, 3}, t.shape());
        assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, t.toArray());
    }

    /// {@summary `get`が，行優先の順に並べた値から指定した位置の要素を返すことを確かめる．}
    @Test
    void getReadsInRowMajorOrder() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        assertEquals(1, t.get(0, 0));
        assertEquals(3, t.get(0, 2));
        assertEquals(4, t.get(1, 0));
        assertEquals(6, t.get(1, 2));
    }

    /// {@summary 次元数3のテンソルで，`get`が指定した位置の要素を返すことを確かめる．}
    @Test
    void getReadsThreeDimensionalTensor() {
        Tensor t = Tensor.of(new int[] {2, 2, 2}, new float[] {0, 1, 2, 3, 4, 5, 6, 7});
        assertEquals(5, t.get(1, 0, 1));
        assertEquals(6, t.get(1, 1, 0));
    }

    /// {@summary `scalar`で作ったテンソルが，形状`()`と指定した値を持つことを確かめる．}
    @Test
    void scalarHasEmptyShape() {
        Tensor t = Tensor.scalar(2.5f);
        assertArrayEquals(new int[0], t.shape());
        assertEquals(2.5f, t.get());
        assertArrayEquals(new float[] {2.5f}, t.toArray());
    }

    /// {@summary 空の形状を`of`に渡すと，スカラーができることを確かめる．}
    @Test
    void ofWithEmptyShapeIsScalar() {
        Tensor t = Tensor.of(new int[0], new float[] {7});
        assertEquals(7, t.get());
    }

    /// {@summary 長さ0の次元を持つテンソルが，要素を持たないことを確かめる．}
    @Test
    void zeroLengthDimensionHasNoElements() {
        Tensor t = Tensor.of(new int[] {2, 0, 3}, new float[0]);
        assertArrayEquals(new int[] {2, 0, 3}, t.shape());
        assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary 長さを掛けると`int`の範囲を超える形状でも，長さ0の次元があれば要素の数が0になることを確かめる．}
    @Test
    void zeroLengthDimensionDoesNotOverflow() {
        Tensor t = Tensor.of(new int[] {Integer.MAX_VALUE, Integer.MAX_VALUE, 0}, new float[0]);
        assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary `of`に渡した配列を後から書き換えても，テンソルが変わらないことを確かめる．}
    @Test
    void ofCopiesArguments() {
        int[] shape = {2};
        float[] values = {1, 2};
        Tensor t = Tensor.of(shape, values);
        shape[0] = 5;
        values[0] = 9;
        assertArrayEquals(new int[] {2}, t.shape());
        assertArrayEquals(new float[] {1, 2}, t.toArray());
    }

    /// {@summary `shape`と`toArray`が返した配列を書き換えても，テンソルが変わらないことを確かめる．}
    @Test
    void gettersReturnCopies() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {1, 2});
        t.shape()[0] = 5;
        t.toArray()[0] = 9;
        assertArrayEquals(new int[] {2}, t.shape());
        assertArrayEquals(new float[] {1, 2}, t.toArray());
    }

    /// {@summary `of`が，不正な引数に対して例外を投げることを確かめる．}
    @Test
    void ofRejectsInvalidArguments() {
        assertThrows(NullPointerException.class, () -> Tensor.of(null, new float[0]));
        assertThrows(NullPointerException.class, () -> Tensor.of(new int[] {0}, null));
        assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {-1}, new float[0]));
        assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3}));
        assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {65536, 65536}, new float[0]));
        IllegalArgumentException negativeAfterOverflow = assertThrows(
                IllegalArgumentException.class, () -> Tensor.of(new int[] {65536, 65536, -1}, new float[0]));
        assertTrue(negativeAfterOverflow.getMessage().contains("負の長さ"));
    }

    /// {@summary `get`が，不正な添字に対して例外を投げることを確かめる．}
    @Test
    void getRejectsInvalidIndex() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        assertThrows(NullPointerException.class, () -> t.get((int[]) null));
        assertThrows(IllegalArgumentException.class, () -> t.get(0));
        assertThrows(IllegalArgumentException.class, () -> t.get(0, 0, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> t.get(2, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> t.get(0, 3));
        assertThrows(IndexOutOfBoundsException.class, () -> t.get(-1, 0));
    }

    /// {@summary 次元数1のテンソルを，次元数2のテンソルの各行に繰り返して広げられることを確かめる．}
    @Test
    void broadcastVectorToRows() {
        Tensor t = Tensor.of(new int[] {3}, new float[] {1, 2, 3}).broadcastTo(2, 3);
        assertArrayEquals(new int[] {2, 3}, t.shape());
        assertArrayEquals(new float[] {1, 2, 3, 1, 2, 3}, t.toArray());
    }

    /// {@summary 長さ1の列を，各列に繰り返して広げられることを確かめる．}
    @Test
    void broadcastColumnToColumns() {
        Tensor t = Tensor.of(new int[] {2, 1}, new float[] {1, 2}).broadcastTo(2, 3);
        assertArrayEquals(new float[] {1, 1, 1, 2, 2, 2}, t.toArray());
    }

    /// {@summary スカラーを次元数2のテンソルに広げられることを確かめる．}
    @Test
    void broadcastScalar() {
        Tensor t = Tensor.scalar(4).broadcastTo(2, 2);
        assertArrayEquals(new int[] {2, 2}, t.shape());
        assertArrayEquals(new float[] {4, 4, 4, 4}, t.toArray());
    }

    /// {@summary 先頭に次元を補うことと，長さ1の次元を広げることを同時に行えることを確かめる．}
    @Test
    void broadcastAddsLeadingDimensionsAndExpandsInnerDimensions() {
        Tensor t = Tensor.of(new int[] {2, 1}, new float[] {1, 2}).broadcastTo(4, 2, 3);
        assertArrayEquals(new int[] {4, 2, 3}, t.shape());
        float[] block = {1, 1, 1, 2, 2, 2};
        float[] expected = new float[24];
        for (int i = 0; i < 4; i++) {
            System.arraycopy(block, 0, expected, i * 6, 6);
        }
        assertArrayEquals(expected, t.toArray());
    }

    /// {@summary 同じ形状に広げると，値が変わらないことを確かめる．}
    @Test
    void broadcastToSameShapeKeepsValues() {
        Tensor t = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4}).broadcastTo(2, 2);
        assertArrayEquals(new float[] {1, 2, 3, 4}, t.toArray());
    }

    /// {@summary 長さ1の次元を長さ0に広げると，要素を持たないテンソルになることを確かめる．}
    @Test
    void broadcastToZeroLengthDimension() {
        Tensor t = Tensor.of(new int[] {1, 3}, new float[] {1, 2, 3}).broadcastTo(0, 3);
        assertArrayEquals(new int[] {0, 3}, t.shape());
        assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary 2つのテンソルをそれぞれ広げてから，要素ごとの演算を行えることを確かめる．}
    @Test
    void broadcastBothOperandsBeforeElementwiseOperation() {
        Tensor a = Tensor.of(new int[] {2, 1}, new float[] {10, 20}).broadcastTo(2, 3);
        Tensor b = Tensor.of(new int[] {1, 3}, new float[] {1, 2, 3}).broadcastTo(2, 3);
        assertArrayEquals(new float[] {9, 8, 7, 19, 18, 17}, a.subtract(b).toArray());
    }

    /// {@summary 規則に従って広げられない形状に対して，例外を投げることを確かめる．}
    @Test
    void broadcastRejectsIncompatibleShapes() {
        assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {3}, new float[] {1, 2, 3}).broadcastTo(4));
        assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6}).broadcastTo(3));
        assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2, 1}, new float[] {1, 2}).broadcastTo(3, 3));
    }

    /// {@summary 不正な形状に対して，例外を投げることを確かめる．}
    @Test
    void broadcastRejectsInvalidShapes() {
        Tensor t = Tensor.scalar(1);
        assertThrows(NullPointerException.class, () -> t.broadcastTo((int[]) null));
        assertThrows(IllegalArgumentException.class, () -> t.broadcastTo(-1));
        assertThrows(IllegalArgumentException.class, () -> t.broadcastTo(65536, 65536));
    }

    /// {@summary `add`が要素ごとの和を返すことを確かめる．}
    @Test
    void add() {
        Tensor a = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4});
        Tensor b = Tensor.of(new int[] {2, 2}, new float[] {10, 20, 30, 40});
        assertArrayEquals(new int[] {2, 2}, a.add(b).shape());
        assertArrayEquals(new float[] {11, 22, 33, 44}, a.add(b).toArray());
    }

    /// {@summary `subtract`が，左から右を引いた差を返すことを確かめる．}
    @Test
    void subtractKeepsOperandOrder() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {5, 6, 7});
        Tensor b = Tensor.of(new int[] {3}, new float[] {1, 1, 10});
        assertArrayEquals(new float[] {4, 5, -3}, a.subtract(b).toArray());
    }

    /// {@summary `multiply`が要素ごとの積を返すことを確かめる．}
    @Test
    void multiply() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {1, -2, 3});
        Tensor b = Tensor.of(new int[] {3}, new float[] {4, 5, 0.5f});
        assertArrayEquals(new float[] {4, -10, 1.5f}, a.multiply(b).toArray());
    }

    /// {@summary `divide`が，左を右で割った商を返すことを確かめる．}
    @Test
    void divideKeepsOperandOrder() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {6, 1, -9});
        Tensor b = Tensor.of(new int[] {3}, new float[] {3, 4, 3});
        assertArrayEquals(new float[] {2, 0.25f, -3}, a.divide(b).toArray());
    }

    /// {@summary 0で割った要素が，IEEE 754の規則に従って無限大かNaNになることを確かめる．}
    @Test
    void divideByZeroFollowsIeee754() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {1, -1, 0});
        Tensor b = Tensor.of(new int[] {3}, new float[] {0, 0, 0});
        assertArrayEquals(
                new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN}, a.divide(b).toArray());
    }

    /// {@summary `maximum`が要素ごとの大きいほうの値を返すことを確かめる．}
    @Test
    void maximum() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {1, 5, -2});
        Tensor b = Tensor.of(new int[] {3}, new float[] {3, 4, -2});
        assertArrayEquals(new float[] {3, 5, -2}, a.maximum(b).toArray());
    }

    /// {@summary `maximum`で，どちらかの要素がNaNなら結果がNaNになることを確かめる．}
    @Test
    void maximumPropagatesNaN() {
        Tensor a = Tensor.of(new int[] {2}, new float[] {Float.NaN, 1});
        Tensor b = Tensor.of(new int[] {2}, new float[] {1, Float.NaN});
        assertArrayEquals(new float[] {Float.NaN, Float.NaN}, a.maximum(b).toArray());
    }

    /// {@summary スカラーを広げてから，テンソルとの演算を行えることを確かめる．}
    @Test
    void scalarOperationAfterBroadcast() {
        Tensor a = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4});
        Tensor two = Tensor.scalar(2).broadcastTo(a.shape());
        assertArrayEquals(new float[] {2, 4, 6, 8}, a.multiply(two).toArray());
        assertArrayEquals(new float[] {1, 0, -1, -2}, two.subtract(a).toArray());
        assertArrayEquals(new float[] {2, 1, 2f / 3, 0.5f}, two.divide(a).toArray());
    }

    /// {@summary スカラーどうしの演算の結果が，スカラーになることを確かめる．}
    @Test
    void operationOnScalars() {
        Tensor result = Tensor.scalar(3).add(Tensor.scalar(4));
        assertArrayEquals(new int[0], result.shape());
        assertEquals(7, result.get());
    }

    /// {@summary 要素を持たないテンソルどうしの演算が，要素を持たないテンソルを返すことを確かめる．}
    @Test
    void operationOnZeroLengthDimension() {
        Tensor a = Tensor.of(new int[] {0, 2}, new float[0]);
        assertArrayEquals(new int[] {0, 2}, a.add(a).shape());
    }

    /// {@summary 演算が，元のテンソルを書き換えないことを確かめる．}
    @Test
    void operationsDoNotChangeOperands() {
        Tensor a = Tensor.of(new int[] {2}, new float[] {1, 2});
        Tensor b = Tensor.of(new int[] {2}, new float[] {3, 4});
        a.add(b);
        a.negate();
        assertArrayEquals(new float[] {1, 2}, a.toArray());
        assertArrayEquals(new float[] {3, 4}, b.toArray());
    }

    /// {@summary 二項演算が，形状の違うテンソルに対して例外を投げることを確かめる．}
    @Test
    void binaryOperationsRejectDifferentShapes() {
        Tensor a = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor row = Tensor.of(new int[] {3}, new float[] {1, 2, 3});
        Tensor transposed = Tensor.of(new int[] {3, 2}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor scalar = Tensor.scalar(1);
        assertThrows(IllegalArgumentException.class, () -> a.add(row));
        assertThrows(IllegalArgumentException.class, () -> a.subtract(transposed));
        assertThrows(IllegalArgumentException.class, () -> a.multiply(scalar));
        assertThrows(IllegalArgumentException.class, () -> a.divide(row));
        assertThrows(IllegalArgumentException.class, () -> a.maximum(row));
        assertThrows(NullPointerException.class, () -> a.add(null));
    }

    /// {@summary `negate`が要素ごとに符号を反転することを確かめる．}
    @Test
    void negate() {
        Tensor t = Tensor.of(new int[] {3}, new float[] {1, -2, 0});
        assertArrayEquals(new float[] {-1, 2, -0f}, t.negate().toArray());
    }

    /// {@summary `exp`が要素ごとの指数関数の値を返すことを確かめる．}
    @Test
    void exp() {
        Tensor t = Tensor.of(new int[] {4}, new float[] {0, 1, -1, 2}).exp();
        assertArrayEquals(new int[] {4}, t.shape());
        assertEquals(1, t.get(0));
        assertEquals((float) Math.E, t.get(1), 1e-6f);
        assertEquals((float) (1 / Math.E), t.get(2), 1e-6f);
        assertEquals((float) (Math.E * Math.E), t.get(3), 1e-5f);
    }

    /// {@summary `exp`が，無限大に対してIEEE 754の規則どおりの値を返すことを確かめる．}
    @Test
    void expOfInfinities() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}).exp();
        assertArrayEquals(new float[] {Float.POSITIVE_INFINITY, 0}, t.toArray());
    }

    /// {@summary `log`が要素ごとの自然対数を返すことを確かめる．}
    @Test
    void log() {
        Tensor t = Tensor.of(new int[] {3}, new float[] {1, (float) Math.E, 10}).log();
        assertEquals(0, t.get(0));
        assertEquals(1, t.get(1), 1e-6f);
        assertEquals((float) Math.log(10), t.get(2), 1e-6f);
    }

    /// {@summary `log`が，0に対して負の無限大を，負の値に対してNaNを返すことを確かめる．}
    @Test
    void logOfZeroAndNegative() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {0, -1}).log();
        assertArrayEquals(new float[] {Float.NEGATIVE_INFINITY, Float.NaN}, t.toArray());
    }
}
