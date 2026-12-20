package tetranous.tensor;

import java.util.Arrays;
import java.util.Objects;

/**
 * {@summary 任意の次元数を持つ，{@code float}の要素の多次元配列．}
 *
 * <p>テンソルは不変である．作った後に形状と要素の値は変わらず，演算は常に新しいテンソルを返す．
 *
 * <p>形状は，各軸の長さを並べたものである．次元数0の形状{@code ()}は，要素を1個持つスカラーを表す．長さ0の軸を持つ形状は，要素を持たない．
 *
 * <p>要素は行優先の順，つまり最後の軸の添字が最も速く変わる順に並ぶ．形状{@code (2, 3)}のテンソルでは，{@code (0, 0)}，{@code (0, 1)}，{@code (0, 2)}，{@code (1, 0)}，{@code (1, 1)}，{@code (1, 2)}の順である．
 *
 * <p>テンソルは，{@link #of(int[], float[])}か{@link #scalar(float)}で作る．作る前に要る設定は，{@link #setDevice(Device)}を参照．
 *
 * <p>要素ごとの二項演算({@link #add(Tensor)}など)は，形状が同じテンソルどうしにだけ使える．形状が違うテンソルとの演算では，先に{@link #broadcastTo(int...)}で形状をそろえる．スカラーとの演算では，{@link #scalar(float)}で作ったテンソルを広げて使う．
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
     * <p>デバイスは，プログラム全体で1つだけ使い，テンソルごとには選べない．このメソッドを呼ばずにテンソルを作ると，{@link IllegalStateException}が投げられる．このメソッドは何回呼んでもよいが，設定済みのデバイスと別のデバイスは指定できない．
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
     * @param shape 各軸の長さ．空の配列は形状{@code ()}を表す．引数の配列は複製される
     * @param values 行優先に並べた要素の値．引数の配列は複製される
     * @return 作ったテンソル
     * @throws NullPointerException {@code shape}か{@code values}が{@code null}の場合
     * @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が{@code int}の範囲を超える場合，{@code values}の長さが形状の要素の数と違う場合
     * @throws IllegalStateException デバイスが設定されていない場合
     */
    public static Tensor of(int[] shape, float[] values) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(values, "values");
        requireDevice();
        int size = sizeOf(shape);

        // 値の個数が形状の要素の数と違えば，例外を投げる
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
        requireDevice();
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

        // 添字の個数が次元数と違えば，例外を投げる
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
     * @param targetShape 広げた後の形状
     * @return 広げたテンソル
     * @throws NullPointerException {@code targetShape}が{@code null}の場合
     * @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が{@code int}の範囲を超える場合，指定した形状の次元数が元の次元数より少ない場合，規則に従って広げられない軸がある場合
     */
    public Tensor broadcastTo(int... targetShape) {
        Objects.requireNonNull(targetShape, "targetShape");
        int size = sizeOf(targetShape);

        // 指定した形状の次元数が元より少なければ，例外を投げる
        if (targetShape.length < this.shape.length) {
            throw cannotBroadcast(targetShape);
        }

        // 末尾の軸をそろえて，元の各軸の長さが指定した長さと等しいか1であることを確かめる
        int offset = targetShape.length - this.shape.length;
        for (int axis = 0; axis < this.shape.length; axis++) {
            int length = this.shape[axis];

            // 元の長さが指定した長さと等しくなく1でもなければ，例外を投げる
            if (length != targetShape[axis + offset] && length != 1) {
                throw cannotBroadcast(targetShape);
            }
        }

        // 広げた後の各軸で1つ進んだときに，元の要素の位置がいくつ進むかを求める．補った軸と長さ1の軸では進まない
        int[] steps = new int[targetShape.length];
        int step = 1;
        for (int axis = this.shape.length - 1; axis >= 0; axis--) {
            steps[axis + offset] = this.shape[axis] == 1 ? 0 : step;
            step *= this.shape[axis];
        }

        // 広げた後の要素を行優先に1つずつ埋め，各軸の添字を数えながら元の要素の位置を進める
        float[] result = new float[size];
        int[] index = new int[targetShape.length];
        int source = 0;
        for (int position = 0; position < size; position++) {
            result[position] = values[source];
            for (int axis = targetShape.length - 1; axis >= 0; axis--) {
                index[axis]++;
                source += steps[axis];

                // この軸で繰り上がらなければ次の要素へ進み，繰り上がれば添字を0に戻して1つ前の軸を進める
                if (index[axis] < targetShape[axis]) {
                    break;
                }
                source -= steps[axis] * targetShape[axis];
                index[axis] = 0;
            }
        }

        return new Tensor(targetShape.clone(), result);
    }

    /**
     * {@summary 要素ごとの和を返す．}
     *
     * @param other 足すテンソル．形状がこのテンソルと同じであること(クラスの説明を参照)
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
     * @param other 引くテンソル．形状がこのテンソルと同じであること(クラスの説明を参照)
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
     * @param other 掛けるテンソル．形状がこのテンソルと同じであること(クラスの説明を参照)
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
     * @param other 割るテンソル．形状がこのテンソルと同じであること(クラスの説明を参照)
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
     * @param other 比べるテンソル．形状がこのテンソルと同じであること(クラスの説明を参照)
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
     * {@summary デバイスが設定されていることを確かめる．}
     *
     * @throws IllegalStateException デバイスが設定されていない場合
     */
    private static void requireDevice() {
        DEVICE_SETTING.get();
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

            // 負の長さなら例外を投げ，長さ0なら記録する
            if (length < 0) {
                throw new IllegalArgumentException("形状" + Arrays.toString(shape) + "に負の長さがある");
            } else if (length == 0) {
                empty = true;
            }
        }

        // 長さ0の軸があれば，掛け算をせずに要素の数を0とする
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

    /**
     * {@summary このテンソルを指定した形状に広げられないことを表す例外を作る．}
     *
     * @param targetShape 広げようとした形状
     * @return 両方の形状をメッセージに含む例外
     */
    private IllegalArgumentException cannotBroadcast(int[] targetShape) {
        return new IllegalArgumentException(
                "形状" + Arrays.toString(shape) + "を" + Arrays.toString(targetShape) + "に広げられない");
    }

    /**
     * {@summary 形状が同じ2つのテンソルの，要素ごとの二項演算の結果を返す．}
     *
     * @param other 右側のテンソル
     * @param operator 要素に施す演算．第1引数がこのテンソルの要素，第2引数が{@code other}の要素
     * @return 要素ごとに{@code operator}を施したテンソル
     * @throws NullPointerException {@code other}が{@code null}の場合
     * @throws IllegalArgumentException 形状が違う場合
     */
    private Tensor combine(Tensor other, FloatBinaryOperator operator) {
        Objects.requireNonNull(other, "other");

        // 形状が違えば，例外を投げる
        if (!Arrays.equals(shape, other.shape)) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(shape) + "と" + Arrays.toString(other.shape) + "が違う");
        }

        // 同じ位置の要素どうしに演算を施す
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = operator.apply(values[i], other.values[i]);
        }

        return new Tensor(shape, result);
    }

    /**
     * {@summary 要素ごとの単項演算の結果を返す．}
     *
     * @param operator 要素に施す演算
     * @return 要素ごとに{@code operator}を施したテンソル
     */
    private Tensor map(FloatUnaryOperator operator) {

        // 各要素に演算を施す
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = operator.apply(values[i]);
        }

        return new Tensor(shape, result);
    }

    /** {@summary 2つの{@code float}から{@code float}を求める演算．} */
    @FunctionalInterface
    private interface FloatBinaryOperator {

        /**
         * {@summary 演算を施す．}
         *
         * @param a 第1の値
         * @param b 第2の値
         * @return 演算の結果
         */
        float apply(float a, float b);
    }

    /** {@summary 1つの{@code float}から{@code float}を求める演算．} */
    @FunctionalInterface
    private interface FloatUnaryOperator {

        /**
         * {@summary 演算を施す．}
         *
         * @param a 値
         * @return 演算の結果
         */
        float apply(float a);
    }
}
