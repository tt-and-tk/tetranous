package tetranous.random;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

/// {@summary [RandomSource]のテスト．}  
class RandomSourceTest {

    /// {@summary 同じシード値を設定すると，乱数列を先頭から再現できる．}  
    @Test
    void replaysSequence() {
        RandomSource.setSeed(42);
        float first = RandomSource.uniform(0.5f);
        float second = RandomSource.uniform(0.5f);
        Assertions.assertNotEquals(first, second);

        // 同じ順に乱数を取り出す
        RandomSource.setSeed(42);
        Assertions.assertEquals(first, RandomSource.uniform(0.5f));
        Assertions.assertEquals(second, RandomSource.uniform(0.5f));
    }

    /// {@summary 乱数の絶対値は上限を超えず，同じ乱数列で上限を2倍にすると値も2倍になる．}  
    @Test
    void scalesUniformValues() {
        RandomSource.setSeed(42);
        float[] values = new float[100];
        for (int i = 0; i < values.length; i++) {
            values[i] = RandomSource.uniform(1);
            Assertions.assertTrue(Math.abs(values[i]) <= 1);
        }

        // 上限だけを変えて同じ位置の値を比べる
        RandomSource.setSeed(42);
        for (float value : values) {
            Assertions.assertEquals(2 * value, RandomSource.uniform(2));
        }
    }

    /// {@summary 上限が正の有限の値でなければ，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsInvalidBound() {
        for (float bound : new float[] {0, -1, Float.NaN, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY}) {
            Assertions.assertThrows(IllegalArgumentException.class, () -> RandomSource.uniform(bound));
        }
    }
}
