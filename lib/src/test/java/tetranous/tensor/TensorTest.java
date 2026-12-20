package tetranous.tensor;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/// {@summary [Tensor]のテスト．}  
class TensorTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary `of`で作ったテンソルは，指定した形状と値を持つ．}  
    @Test
    void ofKeepsShapeAndValues() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Assertions.assertArrayEquals(new int[] {2, 3}, t.shape());
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, t.toArray());
    }

    /// {@summary `get`は，`of`に行優先の順で渡した値のうち，指定した位置の要素を返す．}  
    @Test
    void getReadsInRowMajorOrder() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Assertions.assertEquals(1, t.get(0, 0));
        Assertions.assertEquals(3, t.get(0, 2));
        Assertions.assertEquals(4, t.get(1, 0));
        Assertions.assertEquals(6, t.get(1, 2));
    }

    /// {@summary 次元数3のテンソルでも，`get`は指定した位置の要素を返す．}  
    @Test
    void getReadsThreeDimensionalTensor() {
        Tensor t = Tensor.of(new int[] {2, 2, 2}, new float[] {0, 1, 2, 3, 4, 5, 6, 7});
        Assertions.assertEquals(5, t.get(1, 0, 1));
        Assertions.assertEquals(6, t.get(1, 1, 0));
    }

    /// {@summary `scalar`で作ったテンソルは，形状`()`と指定した値を持つ．}  
    @Test
    void scalarHasEmptyShape() {
        Tensor t = Tensor.scalar(2.5f);
        Assertions.assertArrayEquals(new int[0], t.shape());
        Assertions.assertEquals(2.5f, t.get());
        Assertions.assertArrayEquals(new float[] {2.5f}, t.toArray());
    }

    /// {@summary `of`に空の形状を渡すと，スカラーができる．}  
    @Test
    void ofWithEmptyShapeIsScalar() {
        Tensor t = Tensor.of(new int[0], new float[] {7});
        Assertions.assertEquals(7, t.get());
    }

    /// {@summary 長さ0の次元を持つテンソルは，要素を持たない．}  
    @Test
    void zeroLengthDimensionHasNoElements() {
        Tensor t = Tensor.of(new int[] {2, 0, 3}, new float[0]);
        Assertions.assertArrayEquals(new int[] {2, 0, 3}, t.shape());
        Assertions.assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary 長さ0の次元を持つ形状は，ほかの次元の長さの積が`int`の範囲を超えても，要素を持たないテンソルになる．}  
    @Test
    void zeroLengthDimensionDoesNotOverflow() {
        Tensor t = Tensor.of(new int[] {Integer.MAX_VALUE, Integer.MAX_VALUE, 0}, new float[0]);
        Assertions.assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary `of`で作ったテンソルは，渡した配列を後から書き換えても変わらない．}  
    @Test
    void ofCopiesArguments() {
        int[] shape = {2};
        float[] values = {1, 2};
        Tensor t = Tensor.of(shape, values);
        shape[0] = 5;
        values[0] = 9;
        Assertions.assertArrayEquals(new int[] {2}, t.shape());
        Assertions.assertArrayEquals(new float[] {1, 2}, t.toArray());
    }

    /// {@summary テンソルは，`shape`と`toArray`が返した配列を書き換えても変わらない．}  
    @Test
    void gettersReturnCopies() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {1, 2});
        t.shape()[0] = 5;
        t.toArray()[0] = 9;
        Assertions.assertArrayEquals(new int[] {2}, t.shape());
        Assertions.assertArrayEquals(new float[] {1, 2}, t.toArray());
    }

    /// {@summary `of`は，`null`の引数，負の長さ，`int`の範囲を超える要素の数，形状に合わない値の個数，NaNの値に対して，例外を投げる．}  
    @Test
    void ofRejectsInvalidArguments() {
        Assertions.assertThrows(NullPointerException.class, () -> Tensor.of(null, new float[0]));
        Assertions.assertThrows(NullPointerException.class, () -> Tensor.of(new int[] {0}, null));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {-1}, new float[0]));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3}));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {65536, 65536}, new float[0]));
        IllegalArgumentException negativeAfterOverflow = Assertions.assertThrows(
                IllegalArgumentException.class, () -> Tensor.of(new int[] {65536, 65536, -1}, new float[0]));
        Assertions.assertTrue(negativeAfterOverflow.getMessage().contains("負の長さ"));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2}, new float[] {1, Float.NaN}));
    }

    /// {@summary `scalar`は，NaNの値に対して例外を投げる．}  
    @Test
    void scalarRejectsNaN() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.scalar(Float.NaN));
    }

    /// {@summary 無限大は，要素として持てる．}  
    @Test
    void infinitiesAreAllowed() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY});
        Assertions.assertArrayEquals(new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}, t.toArray());
        Assertions.assertEquals(Float.NEGATIVE_INFINITY, Tensor.scalar(Float.NEGATIVE_INFINITY).get());
    }

    /// {@summary `get`は，`null`，次元数と違う個数の添字，範囲外の添字に対して，例外を投げる．}  
    @Test
    void getRejectsInvalidIndex() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Assertions.assertThrows(NullPointerException.class, () -> t.get((int[]) null));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.get(0));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.get(0, 0, 0));
        Assertions.assertThrows(IndexOutOfBoundsException.class, () -> t.get(2, 0));
        Assertions.assertThrows(IndexOutOfBoundsException.class, () -> t.get(0, 3));
        Assertions.assertThrows(IndexOutOfBoundsException.class, () -> t.get(-1, 0));
    }

    /// {@summary `reshape`したテンソルは，指定した形状を持ち，要素を元と同じ順に並べる．}  
    @Test
    void reshapeKeepsValuesInOrder() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor reshaped = t.reshape(3, 2);
        Assertions.assertArrayEquals(new int[] {3, 2}, reshaped.shape());
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, reshaped.toArray());
        Assertions.assertEquals(3, reshaped.get(1, 0));
        Tensor flattened = t.reshape(6);
        Assertions.assertArrayEquals(new int[] {6}, flattened.shape());
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, flattened.toArray());
    }

    /// {@summary 次元数3のテンソルを`reshape`で次元数2にすると，後ろの2つの次元が1つにまとまる．}  
    @Test
    void reshapeMergesTrailingDimensions() {
        Tensor t = Tensor.of(new int[] {2, 2, 2}, new float[] {0, 1, 2, 3, 4, 5, 6, 7}).reshape(2, 4);
        Assertions.assertArrayEquals(new int[] {2, 4}, t.shape());
        Assertions.assertEquals(6, t.get(1, 2));
    }

    /// {@summary 要素が1個のテンソルは，`reshape`でスカラーにでき，スカラーからも戻せる．}  
    @Test
    void reshapeBetweenScalarAndSingleElement() {
        Tensor scalar = Tensor.of(new int[] {1, 1}, new float[] {7}).reshape();
        Assertions.assertArrayEquals(new int[0], scalar.shape());
        Assertions.assertEquals(7, scalar.get());
        Tensor single = Tensor.scalar(7).reshape(1);
        Assertions.assertArrayEquals(new int[] {1}, single.shape());
        Assertions.assertEquals(7, single.get(0));
    }

    /// {@summary 要素を持たないテンソルは，長さ0の次元を持つほかの形状に，ほかの次元の長さの積が`int`の範囲を超えても`reshape`できる．}  
    @Test
    void reshapeEmptyTensor() {
        Tensor t = Tensor.of(new int[] {0, 3}, new float[0]).reshape(Integer.MAX_VALUE, Integer.MAX_VALUE, 0);
        Assertions.assertArrayEquals(new int[] {Integer.MAX_VALUE, Integer.MAX_VALUE, 0}, t.shape());
        Assertions.assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary `reshape`は，元のテンソルを変えず，渡した配列を後から書き換えても結果を変えない．}  
    @Test
    void reshapeLeavesOriginalAndCopiesArgument() {
        Tensor t = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4});
        int[] targetShape = {4};
        Tensor reshaped = t.reshape(targetShape);
        targetShape[0] = 9;
        Assertions.assertArrayEquals(new int[] {4}, reshaped.shape());
        Assertions.assertArrayEquals(new int[] {2, 2}, t.shape());
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4}, t.toArray());
    }

    /// {@summary `reshape`は，`null`，負の長さ，`int`の範囲を超える要素の数，元と違う要素の数に対して，例外を投げる．}  
    @Test
    void reshapeRejectsInvalidShapes() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Assertions.assertThrows(NullPointerException.class, () -> t.reshape((int[]) null));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.reshape(-1, 3));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.reshape(-2, -3));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {0, 3}, new float[0]).reshape(-1, 0));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.reshape(65536, 65536));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.reshape(4));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.reshape(2, 2, 2));
    }

    /// {@summary `transpose`したテンソルは，形状`(m, n)`を`(n, m)`にし，添字`(j, i)`に元の添字`(i, j)`の要素を持つ．}  
    @Test
    void transposeSwapsIndices() {
        Tensor t = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor transposed = t.transpose();
        Assertions.assertArrayEquals(new int[] {3, 2}, transposed.shape());
        Assertions.assertArrayEquals(new float[] {1, 4, 2, 5, 3, 6}, transposed.toArray());
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                Assertions.assertEquals(t.get(i, j), transposed.get(j, i));
            }
        }
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, t.toArray());
    }

    /// {@summary 2回`transpose`したテンソルは，元と同じ形状と値を持つ．}  
    @Test
    void transposeTwiceRestoresOriginal() {
        Tensor t = Tensor.of(new int[] {3, 2}, new float[] {1, 2, 3, 4, 5, 6}).transpose().transpose();
        Assertions.assertArrayEquals(new int[] {3, 2}, t.shape());
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, t.toArray());
    }

    /// {@summary 長さ0の次元を持つテンソルを`transpose`すると，もう一方の次元の長さが`int`の上限でも，2つの次元の長さが入れ替わり，要素を持たない．}  
    @Test
    void transposeEmptyTensor() {
        Tensor rowsEmpty = Tensor.of(new int[] {0, 3}, new float[0]).transpose();
        Assertions.assertArrayEquals(new int[] {3, 0}, rowsEmpty.shape());
        Assertions.assertArrayEquals(new float[0], rowsEmpty.toArray());
        Tensor columnsEmpty = Tensor.of(new int[] {3, 0}, new float[0]).transpose();
        Assertions.assertArrayEquals(new int[] {0, 3}, columnsEmpty.shape());
        Assertions.assertArrayEquals(new float[0], columnsEmpty.toArray());
        Tensor large = Tensor.of(new int[] {Integer.MAX_VALUE, 0}, new float[0]).transpose();
        Assertions.assertArrayEquals(new int[] {0, Integer.MAX_VALUE}, large.shape());
    }

    /// {@summary `transpose`は，次元数が2でないテンソルに対して，例外を投げる．}  
    @Test
    void transposeRejectsNonTwoDimensionalTensors() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.scalar(1).transpose());
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {3}, new float[] {1, 2, 3}).transpose());
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {1, 1, 1}, new float[] {1}).transpose());
    }

    /// {@summary 形状`(3)`のテンソルを`(2, 3)`に広げると，同じ行が2回並ぶ．}  
    @Test
    void broadcastVectorToRows() {
        Tensor t = Tensor.of(new int[] {3}, new float[] {1, 2, 3}).broadcastTo(2, 3);
        Assertions.assertArrayEquals(new int[] {2, 3}, t.shape());
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 1, 2, 3}, t.toArray());
    }

    /// {@summary 形状`(2, 1)`のテンソルを`(2, 3)`に広げると，各行の要素が3回ずつ並ぶ．}  
    @Test
    void broadcastColumnToColumns() {
        Tensor t = Tensor.of(new int[] {2, 1}, new float[] {1, 2}).broadcastTo(2, 3);
        Assertions.assertArrayEquals(new float[] {1, 1, 1, 2, 2, 2}, t.toArray());
    }

    /// {@summary スカラーを形状`(2, 2)`に広げると，すべての要素がスカラーの値になる．}  
    @Test
    void broadcastScalar() {
        Tensor t = Tensor.scalar(4).broadcastTo(2, 2);
        Assertions.assertArrayEquals(new int[] {2, 2}, t.shape());
        Assertions.assertArrayEquals(new float[] {4, 4, 4, 4}, t.toArray());
    }

    /// {@summary 形状`(2, 1)`のテンソルを`(4, 2, 3)`に広げると，先頭に次元が補われ，長さ1の次元が広がる．}  
    @Test
    void broadcastAddsLeadingDimensionsAndExpandsInnerDimensions() {
        Tensor t = Tensor.of(new int[] {2, 1}, new float[] {1, 2}).broadcastTo(4, 2, 3);
        Assertions.assertArrayEquals(new int[] {4, 2, 3}, t.shape());
        float[] block = {1, 1, 1, 2, 2, 2};
        float[] expected = new float[24];
        for (int i = 0; i < 4; i++) {
            System.arraycopy(block, 0, expected, i * 6, 6);
        }
        Assertions.assertArrayEquals(expected, t.toArray());
    }

    /// {@summary 元と同じ形状に広げたテンソルは，元と同じ値を持つ．}  
    @Test
    void broadcastToSameShapeKeepsValues() {
        Tensor t = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4}).broadcastTo(2, 2);
        Assertions.assertArrayEquals(new float[] {1, 2, 3, 4}, t.toArray());
    }

    /// {@summary 長さ1の次元を長さ0に広げたテンソルは，要素を持たない．}  
    @Test
    void broadcastToZeroLengthDimension() {
        Tensor t = Tensor.of(new int[] {1, 3}, new float[] {1, 2, 3}).broadcastTo(0, 3);
        Assertions.assertArrayEquals(new int[] {0, 3}, t.shape());
        Assertions.assertArrayEquals(new float[0], t.toArray());
    }

    /// {@summary 形状の違う2つのテンソルも，それぞれ同じ形状に広げれば，要素ごとに演算できる．}  
    @Test
    void broadcastBothOperandsBeforeElementwiseOperation() {
        Tensor a = Tensor.of(new int[] {2, 1}, new float[] {10, 20}).broadcastTo(2, 3);
        Tensor b = Tensor.of(new int[] {1, 3}, new float[] {1, 2, 3}).broadcastTo(2, 3);
        Assertions.assertArrayEquals(new float[] {9, 8, 7, 19, 18, 17}, a.subtract(b).toArray());
    }

    /// {@summary `broadcastTo`は，元より次元数が少ない形状と，元の長さと等しくも1でもない長さの次元を持つ形状に対して，例外を投げる．}  
    @Test
    void broadcastRejectsIncompatibleShapes() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {3}, new float[] {1, 2, 3}).broadcastTo(4));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6}).broadcastTo(3));
        Assertions.assertThrows(IllegalArgumentException.class, () -> Tensor.of(new int[] {2, 1}, new float[] {1, 2}).broadcastTo(3, 3));
    }

    /// {@summary `broadcastTo`は，`null`，負の長さ，`int`の範囲を超える要素の数に対して，例外を投げる．}  
    @Test
    void broadcastRejectsInvalidShapes() {
        Tensor t = Tensor.scalar(1);
        Assertions.assertThrows(NullPointerException.class, () -> t.broadcastTo((int[]) null));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.broadcastTo(-1));
        Assertions.assertThrows(IllegalArgumentException.class, () -> t.broadcastTo(65536, 65536));
    }

    /// {@summary `add`は，要素ごとの和を返す．}  
    @Test
    void add() {
        Tensor a = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4});
        Tensor b = Tensor.of(new int[] {2, 2}, new float[] {10, 20, 30, 40});
        Assertions.assertArrayEquals(new int[] {2, 2}, a.add(b).shape());
        Assertions.assertArrayEquals(new float[] {11, 22, 33, 44}, a.add(b).toArray());
    }

    /// {@summary `subtract`は，このテンソルから引数のテンソルを引いた差を返す．}  
    @Test
    void subtractKeepsOperandOrder() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {5, 6, 7});
        Tensor b = Tensor.of(new int[] {3}, new float[] {1, 1, 10});
        Assertions.assertArrayEquals(new float[] {4, 5, -3}, a.subtract(b).toArray());
    }

    /// {@summary `multiply`は，要素ごとの積を返す．}  
    @Test
    void multiply() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {1, -2, 3});
        Tensor b = Tensor.of(new int[] {3}, new float[] {4, 5, 0.5f});
        Assertions.assertArrayEquals(new float[] {4, -10, 1.5f}, a.multiply(b).toArray());
    }

    /// {@summary `divide`は，このテンソルを引数のテンソルで割った商を返す．}  
    @Test
    void divideKeepsOperandOrder() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {6, 1, -9});
        Tensor b = Tensor.of(new int[] {3}, new float[] {3, 4, 3});
        Assertions.assertArrayEquals(new float[] {2, 0.25f, -3}, a.divide(b).toArray());
    }

    /// {@summary `divide`で0でない値を0で割った要素は，IEEE 754の規則に従って無限大になる．}  
    @Test
    void divideNonZeroByZeroIsInfinity() {
        Tensor a = Tensor.of(new int[] {2}, new float[] {1, -1});
        Tensor b = Tensor.of(new int[] {2}, new float[] {0, 0});
        Assertions.assertArrayEquals(
                new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}, a.divide(b).toArray());
    }

    /// {@summary 二項演算は，結果の要素にNaNが生じる場合に例外を投げる．}  
    @Test
    void binaryOperationsRejectNaNResults() {
        Tensor infinity = Tensor.of(new int[] {1}, new float[] {Float.POSITIVE_INFINITY});
        Tensor negativeInfinity = Tensor.of(new int[] {1}, new float[] {Float.NEGATIVE_INFINITY});
        Tensor zero = Tensor.of(new int[] {1}, new float[] {0});
        Assertions.assertThrows(ArithmeticException.class, () -> infinity.add(negativeInfinity));
        Assertions.assertThrows(ArithmeticException.class, () -> infinity.subtract(infinity));
        Assertions.assertThrows(ArithmeticException.class, () -> negativeInfinity.subtract(negativeInfinity));
        Assertions.assertThrows(ArithmeticException.class, () -> zero.multiply(infinity));
        Assertions.assertThrows(ArithmeticException.class, () -> zero.divide(zero));
        Assertions.assertThrows(ArithmeticException.class, () -> infinity.divide(negativeInfinity));
    }

    /// {@summary `maximum`は，要素ごとの大きいほうの値を返す．}  
    @Test
    void maximum() {
        Tensor a = Tensor.of(new int[] {3}, new float[] {1, 5, -2});
        Tensor b = Tensor.of(new int[] {3}, new float[] {3, 4, -2});
        Assertions.assertArrayEquals(new float[] {3, 5, -2}, a.maximum(b).toArray());
    }

    /// {@summary スカラーを広げたテンソルとの演算は，各要素とスカラーの演算になる．}  
    @Test
    void scalarOperationAfterBroadcast() {
        Tensor a = Tensor.of(new int[] {2, 2}, new float[] {1, 2, 3, 4});
        Tensor two = Tensor.scalar(2).broadcastTo(a.shape());
        Assertions.assertArrayEquals(new float[] {2, 4, 6, 8}, a.multiply(two).toArray());
        Assertions.assertArrayEquals(new float[] {1, 0, -1, -2}, two.subtract(a).toArray());
        Assertions.assertArrayEquals(new float[] {2, 1, 2f / 3, 0.5f}, two.divide(a).toArray());
    }

    /// {@summary スカラーどうしの演算の結果は，スカラーになる．}  
    @Test
    void operationOnScalars() {
        Tensor result = Tensor.scalar(3).add(Tensor.scalar(4));
        Assertions.assertArrayEquals(new int[0], result.shape());
        Assertions.assertEquals(7, result.get());
    }

    /// {@summary 要素を持たないテンソルどうしの演算は，同じ形状の，要素を持たないテンソルを返す．}  
    @Test
    void operationOnZeroLengthDimension() {
        Tensor a = Tensor.of(new int[] {0, 2}, new float[0]);
        Assertions.assertArrayEquals(new int[] {0, 2}, a.add(a).shape());
    }

    /// {@summary 演算は，元のテンソルを書き換えない．}  
    @Test
    void operationsDoNotChangeOperands() {
        Tensor a = Tensor.of(new int[] {2}, new float[] {1, 2});
        Tensor b = Tensor.of(new int[] {2}, new float[] {3, 4});
        a.add(b);
        a.negate();
        Assertions.assertArrayEquals(new float[] {1, 2}, a.toArray());
        Assertions.assertArrayEquals(new float[] {3, 4}, b.toArray());
    }

    /// {@summary 二項演算は，形状の違うテンソルと`null`に対して，例外を投げる．}  
    @Test
    void binaryOperationsRejectDifferentShapes() {
        Tensor a = Tensor.of(new int[] {2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor row = Tensor.of(new int[] {3}, new float[] {1, 2, 3});
        Tensor tall = Tensor.of(new int[] {3, 2}, new float[] {1, 2, 3, 4, 5, 6});
        Tensor scalar = Tensor.scalar(1);
        Assertions.assertThrows(IllegalArgumentException.class, () -> a.add(row));
        Assertions.assertThrows(IllegalArgumentException.class, () -> a.subtract(tall));
        Assertions.assertThrows(IllegalArgumentException.class, () -> a.multiply(scalar));
        Assertions.assertThrows(IllegalArgumentException.class, () -> a.divide(row));
        Assertions.assertThrows(IllegalArgumentException.class, () -> a.maximum(row));
        Assertions.assertThrows(NullPointerException.class, () -> a.add(null));
    }

    /// {@summary `negate`は，要素ごとに符号を反転した値を返す．}  
    @Test
    void negate() {
        Tensor t = Tensor.of(new int[] {3}, new float[] {1, -2, 0});
        Assertions.assertArrayEquals(new float[] {-1, 2, -0f}, t.negate().toArray());
    }

    /// {@summary `exp`は，要素ごとの指数関数の値を返す．}  
    @Test
    void exp() {
        Tensor t = Tensor.of(new int[] {4}, new float[] {0, 1, -1, 2}).exp();
        Assertions.assertArrayEquals(new int[] {4}, t.shape());
        Assertions.assertEquals(1, t.get(0));
        Assertions.assertEquals((float) Math.E, t.get(1), 1e-6f);
        Assertions.assertEquals((float) (1 / Math.E), t.get(2), 1e-6f);
        Assertions.assertEquals((float) (Math.E * Math.E), t.get(3), 1e-5f);
    }

    /// {@summary `exp`は，正の無限大に対して正の無限大を，負の無限大に対して0を返す．}  
    @Test
    void expOfInfinities() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}).exp();
        Assertions.assertArrayEquals(new float[] {Float.POSITIVE_INFINITY, 0}, t.toArray());
    }

    /// {@summary `log`は，要素ごとの自然対数を返す．}  
    @Test
    void log() {
        Tensor t = Tensor.of(new int[] {3}, new float[] {1, (float) Math.E, 10}).log();
        Assertions.assertEquals(0, t.get(0));
        Assertions.assertEquals(1, t.get(1), 1e-6f);
        Assertions.assertEquals((float) Math.log(10), t.get(2), 1e-6f);
    }

    /// {@summary `log`は，0に対して負の無限大を返す．}  
    @Test
    void logOfZero() {
        Tensor t = Tensor.of(new int[] {1}, new float[] {0}).log();
        Assertions.assertArrayEquals(new float[] {Float.NEGATIVE_INFINITY}, t.toArray());
    }

    /// {@summary `log`は，負の要素に対して例外を投げる．}  
    @Test
    void logRejectsNegative() {
        Tensor t = Tensor.of(new int[] {2}, new float[] {1, -1});
        Assertions.assertThrows(ArithmeticException.class, t::log);
    }
}
