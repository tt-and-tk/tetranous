package tetranous.tensor;

import java.util.Arrays;
import java.util.Objects;

/**
 * {@summary 任意の次元数を持つ，{@code float}の要素の多次元配列．}
 *
 * <p>テンソルは不変である．作った後に形状と要素の値は変わらず，演算は常に新しいテンソルを返す．
 *
 * <p>形状は，各軸の長さを並べたものである．長さ0の形状{@code ()}は，要素を1個持つスカラーを表す．長さ0の軸を持つ形状は，要素を持たない．
 *
 * <p>要素は行優先の順，つまり最後の軸の添字が最も速く変わる順に並ぶ．形状{@code (2, 3)}のテンソルでは，{@code (0, 0)}，{@code (0, 1)}，{@code (0, 2)}，{@code (1, 0)}，{@code (1, 1)}，{@code (1, 2)}の順である．
 *
 * <p>テンソルは，{@link #of(int[], float[])}か{@link #scalar(float)}で作る．作る前に，{@link #setDevice(Device)}でデバイスを設定しておく．
 */
public final class Tensor {

    private static final DeviceSetting DEVICE_SETTING = new DeviceSetting();

    private final int[] shape;

    private final float[] values;

    /**
     * {@summary 形状と，行優先に並べた要素の配列をそのまま持つテンソルを作る．}
     *
     * <p>引数の配列は複製せずに持つので，呼び出し側は渡した後に配列を書き換えない．
     *
     * @param shape 検査済みの形状
     * @param values 要素の数が{@code shape}に合う配列
     */
    private Tensor(int[] shape, float[] values) {
        this.shape = shape;
        this.values = values;
    }

    /**
     * {@summary プログラム全体で使うデバイスを設定する．}
     *
     * <p>テンソルを作る前に1回呼ぶ．同じデバイスでの再設定はできるが，別のデバイスには変えられない．
     *
     * @param device 使うデバイス
     * @throws NullPointerException {@code device}が{@code null}の場合
     * @throws IllegalStateException 既に別のデバイスが設定されている場合
     */
    public static void setDevice(Device device) {
        DEVICE_SETTING.set(device);
    }

    /**
     * {@summary 形状と要素の値を指定してテンソルを作る．}
     *
     * @param shape 各軸の長さ．長さ0の配列は形状{@code ()}を表す．引数の配列は複製される
     * @param values 行優先に並べた要素の値．引数の配列は複製される
     * @return 作ったテンソル
     * @throws NullPointerException {@code shape}か{@code values}が{@code null}の場合
     * @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が{@code int}の範囲を超える場合，{@code values}の長さが形状の要素の数と違う場合
     * @throws IllegalStateException デバイスが設定されていない場合
     */
    public static Tensor of(int[] shape, float[] values) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(values, "values");
        DEVICE_SETTING.get();
        int size = sizeOf(shape);
        if (values.length != size) {
            throw new IllegalArgumentException(
                    "valuesの長さ" + values.length + "が，形状" + Arrays.toString(shape) + "の要素の数" + size + "と違う");
        }
        return new Tensor(shape.clone(), values.clone());
    }

    /**
     * {@summary 形状{@code ()}のテンソル(スカラー)を作る．}
     *
     * @param value 要素の値
     * @return 作ったテンソル
     * @throws IllegalStateException デバイスが設定されていない場合
     */
    public static Tensor scalar(float value) {
        DEVICE_SETTING.get();
        return new Tensor(new int[0], new float[] {value});
    }

    /**
     * {@summary 形状を返す．}
     *
     * @return 各軸の長さを並べた配列の複製
     */
    public int[] shape() {
        return shape.clone();
    }

    /**
     * {@summary 指定した位置の要素の値を返す．}
     *
     * @param index 各軸の添字．形状{@code ()}では何も指定しない
     * @return 要素の値
     * @throws NullPointerException {@code index}が{@code null}の場合
     * @throws IllegalArgumentException 添字の個数が次元数と違う場合
     * @throws IndexOutOfBoundsException 添字が0未満か，その軸の長さ以上の場合
     */
    public float get(int... index) {
        Objects.requireNonNull(index, "index");
        if (index.length != shape.length) {
            throw new IllegalArgumentException(
                    "添字の個数" + index.length + "が，形状" + Arrays.toString(shape) + "の次元数と違う");
        }

        // 各軸の添字を確かめながら，行優先の並びでの位置を求める
        int position = 0;
        for (int axis = 0; axis < shape.length; axis++) {
            Objects.checkIndex(index[axis], shape[axis]);
            position = position * shape[axis] + index[axis];
        }

        return values[position];
    }

    /**
     * {@summary すべての要素の値を，行優先に並べた配列で返す．}
     *
     * @return 要素の値の配列の複製
     */
    public float[] toArray() {
        return values.clone();
    }

    /**
     * {@summary 指定した形状に広げたテンソルを返す(ブロードキャスト)．}
     *
     * <p>広げられるかは，NumPyの{@code broadcast_to}と同じ規則で決まる．元の形状の先頭に長さ1の軸を補って，指定した形状と次元数をそろえる．そのうえで，各軸の元の長さが，指定した長さと等しいか1であれば広げられる．長さ1の軸は，その要素を繰り返して指定した長さに広げる．
     *
     * <p>返すテンソルは，広げた後のすべての要素を持つ．
     *
     * @param shape 広げた後の形状
     * @return 広げたテンソル
     * @throws NullPointerException {@code shape}が{@code null}の場合
     * @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が{@code int}の範囲を超える場合，指定した形状の次元数が元の次元数より少ない場合，規則に従って広げられない軸がある場合
     */
    public Tensor broadcastTo(int... shape) {
        Objects.requireNonNull(shape, "shape");
        int size = sizeOf(shape);
        if (shape.length < this.shape.length) {
            throw cannotBroadcast(shape);
        }

        // 末尾の軸をそろえて，元の各軸の長さが指定した長さと等しいか1であることを確かめる
        int offset = shape.length - this.shape.length;
        for (int axis = 0; axis < this.shape.length; axis++) {
            int length = this.shape[axis];
            if (length != shape[axis + offset] && length != 1) {
                throw cannotBroadcast(shape);
            }
        }

        // 広げた後の各軸で1つ進んだときに，元の要素の位置がいくつ進むかを求める．補った軸と長さ1の軸では進まない
        int[] steps = new int[shape.length];
        int step = 1;
        for (int axis = this.shape.length - 1; axis >= 0; axis--) {
            steps[axis + offset] = this.shape[axis] == 1 ? 0 : step;
            step *= this.shape[axis];
        }

        // 広げた後の要素を行優先に1つずつ埋め，各軸の添字を数えながら元の要素の位置を進める
        float[] result = new float[size];
        int[] index = new int[shape.length];
        int source = 0;
        for (int position = 0; position < size; position++) {
            result[position] = values[source];
            for (int axis = shape.length - 1; axis >= 0; axis--) {
                index[axis]++;
                source += steps[axis];
                if (index[axis] < shape[axis]) {
                    break;
                }
                source -= steps[axis] * shape[axis];
                index[axis] = 0;
            }
        }

        return new Tensor(shape.clone(), result);
    }

    /**
     * {@summary 要素ごとの和を返す．}
     *
     * @param other 足すテンソル．形状がこのテンソルと同じであること
     * @return 要素ごとに{@code this + other}を計算したテンソル
     * @throws NullPointerException {@code other}が{@code null}の場合
     * @throws IllegalArgumentException 形状が違う場合
     */
    public Tensor add(Tensor other) {
        return combine(other, (a, b) -> a + b);
    }

    /**
     * {@summary 要素ごとの差を返す．}
     *
     * @param other 引くテンソル．形状がこのテンソルと同じであること
     * @return 要素ごとに{@code this - other}を計算したテンソル
     * @throws NullPointerException {@code other}が{@code null}の場合
     * @throws IllegalArgumentException 形状が違う場合
     */
    public Tensor subtract(Tensor other) {
        return combine(other, (a, b) -> a - b);
    }

    /**
     * {@summary 要素ごとの積を返す．}
     *
     * @param other 掛けるテンソル．形状がこのテンソルと同じであること
     * @return 要素ごとに{@code this * other}を計算したテンソル
     * @throws NullPointerException {@code other}が{@code null}の場合
     * @throws IllegalArgumentException 形状が違う場合
     */
    public Tensor multiply(Tensor other) {
        return combine(other, (a, b) -> a * b);
    }

    /**
     * {@summary 要素ごとの商を返す．}
     *
     * <p>0で割った要素は，IEEE 754の規則に従って無限大かNaNになる．
     *
     * @param other 割るテンソル．形状がこのテンソルと同じであること
     * @return 要素ごとに{@code this / other}を計算したテンソル
     * @throws NullPointerException {@code other}が{@code null}の場合
     * @throws IllegalArgumentException 形状が違う場合
     */
    public Tensor divide(Tensor other) {
        return combine(other, (a, b) -> a / b);
    }

    /**
     * {@summary 要素ごとの大きいほうの値を返す．}
     *
     * <p>どちらかの要素がNaNであれば，結果の要素はNaNになる．
     *
     * @param other 比べるテンソル．形状がこのテンソルと同じであること
     * @return 要素ごとに{@code this}と{@code other}の大きいほうを並べたテンソル
     * @throws NullPointerException {@code other}が{@code null}の場合
     * @throws IllegalArgumentException 形状が違う場合
     */
    public Tensor maximum(Tensor other) {
        return combine(other, Math::max);
    }

    /**
     * {@summary 要素ごとに符号を反転したテンソルを返す．}
     *
     * @return 要素ごとに{@code -this}を計算したテンソル
     */
    public Tensor negate() {
        return map(a -> -a);
    }

    /**
     * {@summary 要素ごとの指数関数の値を返す．}
     *
     * @return 要素ごとにネイピア数の{@code this}乗を計算したテンソル
     */
    public Tensor exp() {
        return map(a -> (float) Math.exp(a));
    }

    /**
     * {@summary 要素ごとの自然対数を返す．}
     *
     * <p>0の要素は負の無限大に，負の要素はNaNになる．
     *
     * @return 要素ごとに{@code this}の自然対数を計算したテンソル
     */
    public Tensor log() {
        return map(a -> (float) Math.log(a));
    }

    /**
     * {@summary 形状を検査し，要素の数を返す．}
     *
     * @param shape 検査する形状
     * @return 要素の数．長さ0の軸があれば0
     * @throws IllegalArgumentException 負の長さがある場合，要素の数が{@code int}の範囲を超える場合
     */
    private static int sizeOf(int[] shape) {

        // 負の長さを探し，長さ0の軸があるかを調べる
        boolean empty = false;
        for (int length : shape) {
            if (length < 0) {
                throw new IllegalArgumentException("形状" + Arrays.toString(shape) + "に負の長さがある");
            }
            if (length == 0) {
                empty = true;
            }
        }

        if (empty) {
            return 0;
        }

        // 長さ0の軸が無い場合だけ，各軸の長さを掛けて要素の数を求める
        int size = 1;
        for (int length : shape) {
            try {
                size = Math.multiplyExact(size, length);
            } catch (ArithmeticException e) {
                throw new IllegalArgumentException("形状" + Arrays.toString(shape) + "の要素の数がintの範囲を超える", e);
            }
        }
        return size;
    }

    private IllegalArgumentException cannotBroadcast(int[] shape) {
        return new IllegalArgumentException(
                "形状" + Arrays.toString(this.shape) + "を" + Arrays.toString(shape) + "に広げられない");
    }

    private Tensor combine(Tensor other, FloatBinaryOperator operator) {
        Objects.requireNonNull(other, "other");
        if (!Arrays.equals(shape, other.shape)) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(shape) + "と" + Arrays.toString(other.shape) + "が違う");
        }
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = operator.apply(values[i], other.values[i]);
        }
        return new Tensor(shape, result);
    }

    private Tensor map(FloatUnaryOperator operator) {
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = operator.apply(values[i]);
        }
        return new Tensor(shape, result);
    }

    @FunctionalInterface
    private interface FloatBinaryOperator {
        float apply(float a, float b);
    }

    @FunctionalInterface
    private interface FloatUnaryOperator {
        float apply(float a);
    }
}
