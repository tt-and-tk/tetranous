package tetranous.random;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.IntStream;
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

    /// {@summary 無作為な並びには，0以上`n`未満の整数が1回ずつ現れる．}  
    @Test
    void permutationContainsEachValueOnce() {
        RandomSource.setSeed(42);
        int[] values = RandomSource.permutation(100);

        // 小さい順に並べ直すと，0から99までの整数になる
        Arrays.sort(values);
        Assertions.assertArrayEquals(IntStream.range(0, 100).toArray(), values);
    }

    /// {@summary 3つの整数の6通りの並びは，どれも同じ確率で現れる．}  
    @Test
    void permutationsAreEquallyLikely() {
        // 並びごとに，現れた回数を数える
        RandomSource.setSeed(42);
        Map<String, Integer> counts = new HashMap<>();
        for (int i = 0; i < 60000; i++) {
            counts.merge(Arrays.toString(RandomSource.permutation(3)), 1, Integer::sum);
        }

        // 6通りのどれも，平均の1万回から5%以内の回数になる
        Assertions.assertEquals(6, counts.size());
        for (int count : counts.values()) {
            Assertions.assertEquals(10000, count, 500);
        }
    }

    /// {@summary 続けて作った並びは互いに違い，同じシード値を設定すると同じ並びを再現できる．}  
    @Test
    void replaysPermutations() {
        RandomSource.setSeed(42);
        int[] first = RandomSource.permutation(100);
        int[] second = RandomSource.permutation(100);
        Assertions.assertFalse(Arrays.equals(first, second));

        // 同じ順に並びを作る
        RandomSource.setSeed(42);
        Assertions.assertArrayEquals(first, RandomSource.permutation(100));
        Assertions.assertArrayEquals(second, RandomSource.permutation(100));
    }

    /// {@summary 整数の数が0なら空の配列を，1なら0だけの配列を返す．}  
    @Test
    void createsSmallPermutations() {
        Assertions.assertArrayEquals(new int[] {}, RandomSource.permutation(0));
        Assertions.assertArrayEquals(new int[] {0}, RandomSource.permutation(1));
    }

    /// {@summary 整数の数が負なら，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsNegativeCount() {
        Assertions.assertThrows(IllegalArgumentException.class, () -> RandomSource.permutation(-1));
    }
}
