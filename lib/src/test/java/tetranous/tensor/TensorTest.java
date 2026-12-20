package tetranous.tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class TensorTest {

    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    private static Tensor tensor(int[] shape, float... values) {
        return Tensor.of(shape, values);
    }

    private static int[] shape(int... lengths) {
        return lengths;
    }

    // 作成と取得

    @Test
    void ofKeepsShapeAndValues() {
        Tensor t = tensor(shape(2, 3), 1, 2, 3, 4, 5, 6);
        assertArrayEquals(shape(2, 3), t.shape());
        assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, t.toArray());
    }

    @Test
    void getReadsInRowMajorOrder() {
        Tensor t = tensor(shape(2, 3), 1, 2, 3, 4, 5, 6);
        assertEquals(1, t.get(0, 0));
        assertEquals(3, t.get(0, 2));
        assertEquals(4, t.get(1, 0));
        assertEquals(6, t.get(1, 2));
    }

    @Test
    void getReadsThreeDimensionalTensor() {
        Tensor t = tensor(shape(2, 2, 2), 0, 1, 2, 3, 4, 5, 6, 7);
        assertEquals(5, t.get(1, 0, 1));
        assertEquals(6, t.get(1, 1, 0));
    }

    @Test
    void scalarHasEmptyShape() {
        Tensor t = Tensor.scalar(2.5f);
        assertArrayEquals(shape(), t.shape());
        assertEquals(2.5f, t.get());
        assertArrayEquals(new float[] {2.5f}, t.toArray());
    }

    @Test
    void ofWithEmptyShapeIsScalar() {
        Tensor t = tensor(shape(), 7);
        assertEquals(7, t.get());
    }

    @Test
    void zeroLengthAxisHasNoElements() {
        Tensor t = tensor(shape(2, 0, 3));
        assertArrayEquals(shape(2, 0, 3), t.shape());
        assertArrayEquals(new float[0], t.toArray());
    }

    @Test
    void zeroLengthAxisDoesNotOverflow() {
        Tensor t = tensor(shape(Integer.MAX_VALUE, Integer.MAX_VALUE, 0));
        assertArrayEquals(new float[0], t.toArray());
    }

    @Test
    void ofCopiesArguments() {
        int[] shape = shape(2);
        float[] values = {1, 2};
        Tensor t = Tensor.of(shape, values);
        shape[0] = 5;
        values[0] = 9;
        assertArrayEquals(shape(2), t.shape());
        assertArrayEquals(new float[] {1, 2}, t.toArray());
    }

    @Test
    void gettersReturnCopies() {
        Tensor t = tensor(shape(2), 1, 2);
        t.shape()[0] = 5;
        t.toArray()[0] = 9;
        assertArrayEquals(shape(2), t.shape());
        assertArrayEquals(new float[] {1, 2}, t.toArray());
    }

    @Test
    void ofRejectsInvalidArguments() {
        assertThrows(NullPointerException.class, () -> Tensor.of(null, new float[0]));
        assertThrows(NullPointerException.class, () -> Tensor.of(shape(0), null));
        assertThrows(IllegalArgumentException.class, () -> tensor(shape(-1)));
        assertThrows(IllegalArgumentException.class, () -> tensor(shape(2, 2), 1, 2, 3));
        assertThrows(IllegalArgumentException.class, () -> tensor(shape(65536, 65536)));
    }

    @Test
    void getRejectsInvalidIndex() {
        Tensor t = tensor(shape(2, 3), 1, 2, 3, 4, 5, 6);
        assertThrows(NullPointerException.class, () -> t.get((int[]) null));
        assertThrows(IllegalArgumentException.class, () -> t.get(0));
        assertThrows(IllegalArgumentException.class, () -> t.get(0, 0, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> t.get(2, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> t.get(0, 3));
        assertThrows(IndexOutOfBoundsException.class, () -> t.get(-1, 0));
    }

    // ブロードキャスト

    @Test
    void broadcastVectorToRows() {
        Tensor t = tensor(shape(3), 1, 2, 3).broadcastTo(2, 3);
        assertArrayEquals(shape(2, 3), t.shape());
        assertArrayEquals(new float[] {1, 2, 3, 1, 2, 3}, t.toArray());
    }

    @Test
    void broadcastColumnToColumns() {
        Tensor t = tensor(shape(2, 1), 1, 2).broadcastTo(2, 3);
        assertArrayEquals(new float[] {1, 1, 1, 2, 2, 2}, t.toArray());
    }

    @Test
    void broadcastScalar() {
        Tensor t = Tensor.scalar(4).broadcastTo(2, 2);
        assertArrayEquals(shape(2, 2), t.shape());
        assertArrayEquals(new float[] {4, 4, 4, 4}, t.toArray());
    }

    @Test
    void broadcastAddsLeadingAxesAndExpandsInnerAxes() {
        Tensor t = tensor(shape(2, 1), 1, 2).broadcastTo(4, 2, 3);
        assertArrayEquals(shape(4, 2, 3), t.shape());
        float[] block = {1, 1, 1, 2, 2, 2};
        float[] expected = new float[24];
        for (int i = 0; i < 4; i++) {
            System.arraycopy(block, 0, expected, i * 6, 6);
        }
        assertArrayEquals(expected, t.toArray());
    }

    @Test
    void broadcastToSameShapeKeepsValues() {
        Tensor t = tensor(shape(2, 2), 1, 2, 3, 4).broadcastTo(2, 2);
        assertArrayEquals(new float[] {1, 2, 3, 4}, t.toArray());
    }

    @Test
    void broadcastToZeroLengthAxis() {
        Tensor t = tensor(shape(1, 3), 1, 2, 3).broadcastTo(0, 3);
        assertArrayEquals(shape(0, 3), t.shape());
        assertArrayEquals(new float[0], t.toArray());
    }

    @Test
    void broadcastBothOperandsBeforeElementwiseOperation() {
        Tensor a = tensor(shape(2, 1), 10, 20).broadcastTo(2, 3);
        Tensor b = tensor(shape(1, 3), 1, 2, 3).broadcastTo(2, 3);
        assertArrayEquals(new float[] {9, 8, 7, 19, 18, 17}, a.subtract(b).toArray());
    }

    @Test
    void broadcastRejectsIncompatibleShapes() {
        assertThrows(IllegalArgumentException.class, () -> tensor(shape(3), 1, 2, 3).broadcastTo(4));
        assertThrows(IllegalArgumentException.class, () -> tensor(shape(2, 3), 1, 2, 3, 4, 5, 6).broadcastTo(3));
        assertThrows(IllegalArgumentException.class, () -> tensor(shape(2, 1), 1, 2).broadcastTo(3, 3));
    }

    @Test
    void broadcastRejectsInvalidShapes() {
        Tensor t = Tensor.scalar(1);
        assertThrows(NullPointerException.class, () -> t.broadcastTo((int[]) null));
        assertThrows(IllegalArgumentException.class, () -> t.broadcastTo(-1));
        assertThrows(IllegalArgumentException.class, () -> t.broadcastTo(65536, 65536));
    }

    // 要素ごとの二項演算

    @Test
    void add() {
        Tensor a = tensor(shape(2, 2), 1, 2, 3, 4);
        Tensor b = tensor(shape(2, 2), 10, 20, 30, 40);
        assertArrayEquals(shape(2, 2), a.add(b).shape());
        assertArrayEquals(new float[] {11, 22, 33, 44}, a.add(b).toArray());
    }

    @Test
    void subtractKeepsOperandOrder() {
        Tensor a = tensor(shape(3), 5, 6, 7);
        Tensor b = tensor(shape(3), 1, 1, 10);
        assertArrayEquals(new float[] {4, 5, -3}, a.subtract(b).toArray());
    }

    @Test
    void multiply() {
        Tensor a = tensor(shape(3), 1, -2, 3);
        Tensor b = tensor(shape(3), 4, 5, 0.5f);
        assertArrayEquals(new float[] {4, -10, 1.5f}, a.multiply(b).toArray());
    }

    @Test
    void divideKeepsOperandOrder() {
        Tensor a = tensor(shape(3), 6, 1, -9);
        Tensor b = tensor(shape(3), 3, 4, 3);
        assertArrayEquals(new float[] {2, 0.25f, -3}, a.divide(b).toArray());
    }

    @Test
    void divideByZeroFollowsIeee754() {
        Tensor a = tensor(shape(3), 1, -1, 0);
        Tensor b = tensor(shape(3), 0, 0, 0);
        assertArrayEquals(
                new float[] {Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN}, a.divide(b).toArray());
    }

    @Test
    void maximum() {
        Tensor a = tensor(shape(3), 1, 5, -2);
        Tensor b = tensor(shape(3), 3, 4, -2);
        assertArrayEquals(new float[] {3, 5, -2}, a.maximum(b).toArray());
    }

    @Test
    void maximumPropagatesNaN() {
        Tensor a = tensor(shape(2), Float.NaN, 1);
        Tensor b = tensor(shape(2), 1, Float.NaN);
        assertArrayEquals(new float[] {Float.NaN, Float.NaN}, a.maximum(b).toArray());
    }

    @Test
    void scalarOperationAfterBroadcast() {
        Tensor a = tensor(shape(2, 2), 1, 2, 3, 4);
        Tensor two = Tensor.scalar(2).broadcastTo(a.shape());
        assertArrayEquals(new float[] {2, 4, 6, 8}, a.multiply(two).toArray());
        assertArrayEquals(new float[] {1, 0, -1, -2}, two.subtract(a).toArray());
        assertArrayEquals(new float[] {2, 1, 2f / 3, 0.5f}, two.divide(a).toArray());
    }

    @Test
    void operationOnScalars() {
        Tensor result = Tensor.scalar(3).add(Tensor.scalar(4));
        assertArrayEquals(shape(), result.shape());
        assertEquals(7, result.get());
    }

    @Test
    void operationOnZeroLengthAxis() {
        Tensor a = tensor(shape(0, 2));
        assertArrayEquals(shape(0, 2), a.add(a).shape());
    }

    @Test
    void operationsDoNotChangeOperands() {
        Tensor a = tensor(shape(2), 1, 2);
        Tensor b = tensor(shape(2), 3, 4);
        a.add(b);
        a.negate();
        assertArrayEquals(new float[] {1, 2}, a.toArray());
        assertArrayEquals(new float[] {3, 4}, b.toArray());
    }

    @Test
    void binaryOperationsRejectDifferentShapes() {
        Tensor a = tensor(shape(2, 3), 1, 2, 3, 4, 5, 6);
        Tensor row = tensor(shape(3), 1, 2, 3);
        Tensor transposed = tensor(shape(3, 2), 1, 2, 3, 4, 5, 6);
        Tensor scalar = Tensor.scalar(1);
        assertThrows(IllegalArgumentException.class, () -> a.add(row));
        assertThrows(IllegalArgumentException.class, () -> a.subtract(transposed));
        assertThrows(IllegalArgumentException.class, () -> a.multiply(scalar));
        assertThrows(IllegalArgumentException.class, () -> a.divide(row));
        assertThrows(IllegalArgumentException.class, () -> a.maximum(row));
        assertThrows(NullPointerException.class, () -> a.add(null));
    }

    // 要素ごとの単項演算

    @Test
    void negate() {
        Tensor t = tensor(shape(3), 1, -2, 0);
        assertArrayEquals(new float[] {-1, 2, -0f}, t.negate().toArray());
    }

    @Test
    void exp() {
        Tensor t = tensor(shape(4), 0, 1, -1, 2).exp();
        assertArrayEquals(shape(4), t.shape());
        assertEquals(1, t.get(0));
        assertEquals((float) Math.E, t.get(1), 1e-6f);
        assertEquals((float) (1 / Math.E), t.get(2), 1e-6f);
        assertEquals((float) (Math.E * Math.E), t.get(3), 1e-5f);
    }

    @Test
    void expOfInfinities() {
        Tensor t = tensor(shape(2), Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY).exp();
        assertArrayEquals(new float[] {Float.POSITIVE_INFINITY, 0}, t.toArray());
    }

    @Test
    void log() {
        Tensor t = tensor(shape(3), 1, (float) Math.E, 10).log();
        assertEquals(0, t.get(0));
        assertEquals(1, t.get(1), 1e-6f);
        assertEquals((float) Math.log(10), t.get(2), 1e-6f);
    }

    @Test
    void logOfZeroAndNegative() {
        Tensor t = tensor(shape(2), 0, -1).log();
        assertArrayEquals(new float[] {Float.NEGATIVE_INFINITY, Float.NaN}, t.toArray());
    }
}
