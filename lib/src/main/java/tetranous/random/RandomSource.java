package tetranous.random;

import java.util.Random;

/// {@summary ライブラリ全体で共有する乱数列．}  
public final class RandomSource {

    /// {@summary 乱数列を作る乱数生成器．}  
    private static final Random RANDOM = new Random();

    /// {@summary インスタンスを作らせない．}  
    private RandomSource() {
    }

    /// {@summary シード値を設定し，乱数列を先頭から生成し直す．}  
    ///
    /// 同じシード値を設定して同じ順に乱数を使うと，同じ値を再現できる．設定を省くと[Random]がシード値を決める．  
    ///
    /// @param seed シード値  
    public static void setSeed(long seed) {
        RandomSource.RANDOM.setSeed(seed);
    }

    /// {@summary 0を中心とする一様分布から乱数を1つ取り出す．}  
    ///
    /// @param bound 分布の上限．正の有限の値を指定する  
    /// @return `-bound`から`bound`までの乱数  
    /// @throws IllegalArgumentException `bound`が正の有限の値でない場合  
    public static float uniform(float bound) {
        // 分布の上限が正の有限の値でなければ，例外を投げる
        if (bound <= 0 || !Float.isFinite(bound)) {
            throw new IllegalArgumentException("一様分布の上限" + bound + "が正の有限の値でない");
        }

        // 0以上1未満の乱数を，指定した範囲に移す
        return (2 * RandomSource.RANDOM.nextFloat() - 1) * bound;
    }

    /// {@summary 0から始まる連続した整数を無作為な順に並べる．}  
    ///
    /// どの順も同じ確率で現れる．  
    ///
    /// @param count 並べる整数の数`n`(0以上)  
    /// @return 0以上`n`未満の整数を1つずつ無作為な順に並べた長さ`n`の配列．`n`が0なら空の配列  
    /// @throws IllegalArgumentException `count`が負の場合  
    public static int[] permutation(int count) {
        // 整数の数が負なら，例外を投げる
        if (count < 0) {
            throw new IllegalArgumentException("並べる整数の数" + count + "が負である");
        }

        // 整数を小さい順に並べる
        int[] values = new int[count];
        for (int i = 0; i < count; i++) {
            values[i] = i;
        }

        // 位置を後ろから順にたどり，各位置の要素をその位置以前から無作為に選んだ要素と交換する(Fisher–Yatesのシャッフル)
        for (int i = count - 1; i > 0; i--) {
            int selected = RandomSource.RANDOM.nextInt(i + 1);
            int value = values[i];
            values[i] = values[selected];
            values[selected] = value;
        }

        return values;
    }
}
