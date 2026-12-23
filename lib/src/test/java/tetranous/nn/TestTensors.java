package tetranous.nn;

import java.util.Arrays;
import org.junit.jupiter.api.Assertions;
import tetranous.tensor.Tensor;

/// {@summary テストで使うテンソルを作るメソッドと，テンソルを正解と比べるメソッド．}  
final class TestTensors {

    /// {@summary インスタンスを作らせない．}  
    private TestTensors() {
    }

    /// {@summary テンソルの形状と要素の値が，正解と厳密に一致することを確かめる．}  
    ///
    /// @param shape 正解の形状  
    /// @param values 正解の要素の値  
    /// @param actual 確かめるテンソル  
    static void assertTensor(int[] shape, float[] values, Tensor actual) {
        Assertions.assertArrayEquals(shape, actual.shape());
        Assertions.assertArrayEquals(values, actual.toArray());
    }

    /// {@summary 行を並べた次元数2のテンソルを作る．}  
    ///
    /// @param rows 長さが同じ1つ以上の行  
    /// @return 作ったテンソル  
    /// @throws IndexOutOfBoundsException `rows`が空の場合，1行目より短い行がある場合  
    static Tensor matrix(float[][] rows) {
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
    static Tensor vector(float... values) {
        return Tensor.of(new int[] {values.length}, values);
    }

    /// {@summary すべての要素が0のテンソルを作る．}  
    ///
    /// @param shape 形状  
    /// @return 作ったテンソル  
    static Tensor zeros(int... shape) {
        int size = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        return Tensor.of(shape, new float[size]);
    }
}
