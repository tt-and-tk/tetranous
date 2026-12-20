package tetranous.tensor;

import java.util.Arrays;
import java.util.Objects;

/// {@summary 任意の次元数を持つ，`float`の要素の多次元配列．}  
///
/// テンソルは不変である．作った後に形状と要素の値は変わらず，演算は常に新しいテンソルを返す．  
///
/// 形状は，各次元の長さを並べたものである．次元の個数を次元数と呼ぶ．次元は0から数える．次元数0の形状`()`は，要素を1個持つスカラーを表す．長さ0の次元を持つ形状は，要素を持たない．  
///
/// 要素はNaNにならない．NaNを指定してテンソルを作ることはできず，演算の結果にNaNが生じる場合は[ArithmeticException]が投げられる．正と負の無限大は，要素として持てる．  
public final class Tensor {

    /// {@summary プログラム全体で使うデバイスの設定．}  
    private static final DeviceSetting DEVICE_SETTING = new DeviceSetting();

    /// {@summary 各次元の長さ．}  
    ///
    /// このクラスは，作った後にこの配列を書き換えず，外へは複製だけを渡す．このため，演算の結果のテンソルとこの配列を共有してよい．  
    private final int[] shape;

    /// {@summary 要素の値．}  
    ///
    /// [#of(int\[\], float\[\])]の`values`と同じ順に並べる．このクラスは，作った後にこの配列を書き換えず，外へは複製だけを渡す．このため，演算の結果のテンソルとこの配列を共有してよい．  
    private final float[] values;

    /// {@summary 形状と要素の配列をそのまま持つテンソルを作る．}  
    ///
    /// 引数の配列は複製せずに持つので，呼び出し側は渡した後に配列を書き換えない．すべてのテンソルはこのコンストラクタで作るので，要素にNaNが無いことをここで確かめる．  
    ///
    /// @param shape 検査済みの形状  
    /// @param values 要素の数が`shape`に合う配列  
    /// @throws ArithmeticException `values`にNaNがある場合  
    private Tensor(int[] shape, float[] values) {

        // NaNの要素があれば，例外を投げる
        if (Tensor.containsNaN(values)) {
            throw new ArithmeticException("演算の結果にNaNが生じた");
        }

        this.shape = shape;
        this.values = values;
    }

    /// {@summary プログラム全体で使うデバイスを設定する．}  
    ///
    /// デバイスは，プログラム全体で1つだけ使い，テンソルごとには選べない．このメソッドを呼ばずにテンソルを作ると，[IllegalStateException]が投げられる．このメソッドは何回呼んでもよいが，設定済みのデバイスと別のデバイスは指定できない．  
    ///
    /// @param device 使うデバイス  
    /// @throws NullPointerException `device`が`null`の場合  
    /// @throws IllegalStateException 既に別のデバイスが設定されている場合  
    public static void setDevice(Device device) {
        Tensor.DEVICE_SETTING.set(device);
    }

    /// {@summary 形状と要素の値を指定してテンソルを作る．}  
    ///
    /// @param shape 各次元の長さ．空の配列は形状`()`を表す．引数の配列は複製される  
    /// @param values 要素の値．行優先の順，つまり最後の次元の添字が最も速く変わる順に並べる．形状`(2, 3)`では，添字`(0, 0)`，`(0, 1)`，`(0, 2)`，`(1, 0)`，`(1, 1)`，`(1, 2)`の要素の順である．引数の配列は複製される  
    /// @return 作ったテンソル  
    /// @throws NullPointerException `shape`か`values`が`null`の場合  
    /// @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が`int`の範囲を超える場合，`values`の長さが形状の要素の数と違う場合，`values`にNaNがある場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([#setDevice(Device)]を参照)  
    public static Tensor of(int[] shape, float[] values) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(values, "values");
        Tensor.requireDevice();
        int size = Tensor.sizeOf(shape);

        // 値の個数が形状の要素の数と違えば，例外を投げる
        if (values.length != size) {
            throw new IllegalArgumentException(
                    "valuesの長さ" + values.length + "が，形状" + Arrays.toString(shape) + "の要素の数" + size + "と違う");
        }

        // NaNの値があれば，例外を投げる
        if (Tensor.containsNaN(values)) {
            throw new IllegalArgumentException("valuesにNaNがある");
        }

        return new Tensor(shape.clone(), values.clone());
    }

    /// {@summary 形状`()`のテンソル(スカラー)を作る．}  
    ///
    /// @param value 要素の値  
    /// @return 作ったテンソル  
    /// @throws IllegalArgumentException `value`がNaNの場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([#setDevice(Device)]を参照)  
    public static Tensor scalar(float value) {
        Tensor.requireDevice();

        // NaNなら，例外を投げる
        if (Float.isNaN(value)) {
            throw new IllegalArgumentException("valueがNaNである");
        }

        return new Tensor(new int[0], new float[] {value});
    }

    /// {@summary 形状を返す．}  
    ///
    /// @return 各次元の長さを並べた配列の複製  
    public int[] shape() {
        return this.shape.clone();
    }

    /// {@summary 指定した位置の要素の値を返す．}  
    ///
    /// @param index 各次元の添字．形状`()`では何も指定しない  
    /// @return 要素の値  
    /// @throws NullPointerException `index`が`null`の場合  
    /// @throws IllegalArgumentException 添字の個数が次元数と違う場合  
    /// @throws IndexOutOfBoundsException 添字が0未満か，その次元の長さ以上の場合  
    public float get(int... index) {
        Objects.requireNonNull(index, "index");

        // 添字の個数が次元数と違えば，例外を投げる
        if (index.length != this.shape.length) {
            throw new IllegalArgumentException(
                    "添字の個数" + index.length + "が，形状" + Arrays.toString(this.shape) + "の次元数と違う");
        }

        // 各次元の添字を確かめながら，要素の配列での位置を求める
        int position = 0;
        for (int dimension = 0; dimension < this.shape.length; dimension++) {
            Objects.checkIndex(index[dimension], this.shape[dimension]);
            position = position * this.shape[dimension] + index[dimension];
        }

        return this.values[position];
    }

    /// {@summary すべての要素の値を並べた配列を返す．}  
    ///
    /// @return 要素の値の配列の複製．[#of(int\[\], float\[\])]の`values`と同じ順に並ぶ  
    public float[] toArray() {
        return this.values.clone();
    }

    /// {@summary 要素の値と並びを保ったまま，形状を変えたテンソルを返す．}  
    ///
    /// 返すテンソルの[#toArray()]は，このテンソルの[#toArray()]と同じ配列を返す．  
    ///
    /// @param targetShape 変えた後の形状．空の配列は形状`()`を表す  
    /// @return 形状を変えたテンソル  
    /// @throws NullPointerException `targetShape`が`null`の場合  
    /// @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が`int`の範囲を超える場合，要素の数がこのテンソルの要素の数と違う場合  
    public Tensor reshape(int... targetShape) {
        Objects.requireNonNull(targetShape, "targetShape");
        int size = Tensor.sizeOf(targetShape);

        // 要素の数が違えば，例外を投げる
        if (size != this.values.length) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(this.shape) + "の要素の数" + this.values.length + "が，形状"
                            + Arrays.toString(targetShape) + "の要素の数" + size + "と違う");
        }

        return new Tensor(targetShape.clone(), this.values);
    }

    /// {@summary 次元数2のテンソルを転置したテンソルを返す．}  
    ///
    /// 形状`(m, n)`のテンソルから，形状`(n, m)`で，添字`(j, i)`の要素がこのテンソルの添字`(i, j)`の要素であるテンソルを作る．  
    ///
    /// @return 転置したテンソル  
    /// @throws IllegalArgumentException このテンソルの次元数が2でない場合  
    public Tensor transpose() {

        // 次元数が2でなければ，例外を投げる
        if (this.shape.length != 2) {
            throw new IllegalArgumentException(
                    "次元数2のテンソルだけを転置でき，形状" + Arrays.toString(this.shape) + "は転置できない");
        }

        int rows = this.shape[0];
        int columns = this.shape[1];

        // 要素が無ければ，次元の長さだけを入れ替える．片方の長さが0でも，もう片方の長さだけループを回さないようにする
        if (this.values.length == 0) {
            return new Tensor(new int[] {columns, rows}, this.values);
        }

        // 元の添字(i, j)の要素を，転置した後の添字(j, i)の位置に置く
        float[] result = new float[this.values.length];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < columns; j++) {
                result[j * rows + i] = this.values[i * columns + j];
            }
        }

        return new Tensor(new int[] {columns, rows}, result);
    }

    /// {@summary 指定した形状に広げたテンソルを返す(ブロードキャスト)．}  
    ///
    /// 広げられるかは，次の手順で決まる．  
    ///
    /// 1. このテンソルの次元数が指定した形状の次元数より少なければ，このテンソルの形状の先頭に長さ1の次元を補って，次元数をそろえる．このテンソルの次元数のほうが多ければ，広げられない  
    /// 1. 次元ごとに，このテンソルの長さと指定した長さを比べる．すべての次元で，長さが等しいか，このテンソルの長さが1であれば広げられる  
    ///
    /// 長さ1の次元は，その要素を繰り返して指定した長さに広げる．返すテンソルは，広げた後のすべての要素を持つ．  
    ///
    /// スカラーとの要素ごとの演算([#add(Tensor)]など)は，[#scalar(float)]で作ったテンソルをこのメソッドで広げて行う．  
    ///
    /// @param targetShape 広げた後の形状  
    /// @return 広げたテンソル  
    /// @throws NullPointerException `targetShape`が`null`の場合  
    /// @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が`int`の範囲を超える場合，上の手順で広げられない場合  
    public Tensor broadcastTo(int... targetShape) {
        Objects.requireNonNull(targetShape, "targetShape");
        int size = Tensor.sizeOf(targetShape);

        // 指定した形状の次元数が元より少なければ，例外を投げる
        if (targetShape.length < this.shape.length) {
            throw this.cannotBroadcast(targetShape);
        }

        // 末尾の次元をそろえて，元の各次元の長さが指定した長さと等しいか1であることを確かめる
        int offset = targetShape.length - this.shape.length;
        for (int dimension = 0; dimension < this.shape.length; dimension++) {
            int length = this.shape[dimension];

            // 元の長さが指定した長さと等しくなく1でもなければ，例外を投げる
            if (length != targetShape[dimension + offset] && length != 1) {
                throw this.cannotBroadcast(targetShape);
            }
        }

        // 広げた後の各次元で1つ進んだときに，元の要素の位置がいくつ進むかを求める．補った次元と長さ1の次元では進まない
        int[] steps = new int[targetShape.length];
        int step = 1;
        for (int dimension = this.shape.length - 1; dimension >= 0; dimension--) {
            steps[dimension + offset] = this.shape[dimension] == 1 ? 0 : step;
            step *= this.shape[dimension];
        }

        // 広げた後の要素を前から1つずつ埋め，各次元の添字を数えながら元の要素の位置を進める
        float[] result = new float[size];
        int[] index = new int[targetShape.length];
        int source = 0;
        for (int position = 0; position < size; position++) {
            result[position] = this.values[source];
            for (int dimension = targetShape.length - 1; dimension >= 0; dimension--) {
                index[dimension]++;
                source += steps[dimension];

                // この次元で繰り上がらなければ次の要素へ進み，繰り上がれば添字を0に戻して1つ前の次元を進める
                if (index[dimension] < targetShape[dimension]) {
                    break;
                }
                source -= steps[dimension] * targetShape[dimension];
                index[dimension] = 0;
            }
        }

        return new Tensor(targetShape.clone(), result);
    }

    /// {@summary 要素ごとの和を返す．}  
    ///
    /// @param other 足すテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this + other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 正の無限大と負の無限大を足す要素がある場合  
    public Tensor add(Tensor other) {
        return this.combine(other, (a, b) -> a + b);
    }

    /// {@summary 要素ごとの差を返す．}  
    ///
    /// @param other 引くテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this - other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 同じ符号の無限大どうしを引く要素がある場合  
    public Tensor subtract(Tensor other) {
        return this.combine(other, (a, b) -> a - b);
    }

    /// {@summary 要素ごとの積を返す．}  
    ///
    /// @param other 掛けるテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this * other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 0と無限大を掛ける要素がある場合  
    public Tensor multiply(Tensor other) {
        return this.combine(other, (a, b) -> a * b);
    }

    /// {@summary 要素ごとの商を返す．}  
    ///
    /// 0でない値を0で割った要素は，IEEE 754の規則に従って無限大になる．  
    ///
    /// @param other 割るテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this / other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 0を0で割る要素か，無限大を無限大で割る要素がある場合  
    public Tensor divide(Tensor other) {
        return this.combine(other, (a, b) -> a / b);
    }

    /// {@summary 要素ごとの大きいほうの値を返す．}  
    ///
    /// @param other 比べるテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this`と`other`の大きいほうを並べたテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    public Tensor maximum(Tensor other) {
        return this.combine(other, Math::max);
    }

    /// {@summary 要素ごとに符号を反転したテンソルを返す．}  
    ///
    /// @return 要素ごとに`-this`を計算したテンソル  
    public Tensor negate() {
        return this.map(a -> -a);
    }

    /// {@summary 要素ごとの指数関数の値を返す．}  
    ///
    /// @return 要素ごとにネイピア数の`this`乗を計算したテンソル  
    public Tensor exp() {
        return this.map(a -> (float) Math.exp(a));
    }

    /// {@summary 要素ごとの自然対数を返す．}  
    ///
    /// 0の要素は負の無限大になる．  
    ///
    /// @return 要素ごとに`this`の自然対数を計算したテンソル  
    /// @throws ArithmeticException 負の要素がある場合  
    public Tensor log() {
        return this.map(a -> (float) Math.log(a));
    }

    /// {@summary デバイスが設定されていることを確かめる．}  
    ///
    /// @throws IllegalStateException デバイスが設定されていない場合  
    private static void requireDevice() {
        Tensor.DEVICE_SETTING.get();
    }

    /// {@summary 配列にNaNがあるかを返す．}  
    ///
    /// @param values 調べる配列  
    /// @return NaNがあれば`true`  
    private static boolean containsNaN(float[] values) {

        // 前から調べ，NaNを見つけた時点で返す
        for (float value : values) {
            if (Float.isNaN(value)) {
                return true;
            }
        }
        return false;
    }

    /// {@summary 形状を検査し，要素の数を返す．}  
    ///
    /// @param shape 検査する形状  
    /// @return 要素の数．長さ0の次元があれば0  
    /// @throws IllegalArgumentException 負の長さがある場合，要素の数が`int`の範囲を超える場合  
    private static int sizeOf(int[] shape) {

        // 長さ0の次元の有無と範囲の超過を記録しながら，長さ0でない次元の長さを掛ける
        int size = 1;
        boolean hasZero = false;
        boolean overflow = false;
        for (int length : shape) {

            // 負の長さなら例外を投げ，長さ0なら記録し，それ以外は範囲を超えていない間だけ掛ける
            if (length < 0) {
                throw new IllegalArgumentException("形状" + Arrays.toString(shape) + "に負の長さがある");
            } else if (length == 0) {
                hasZero = true;
            } else if (!overflow) {
                long product = (long) size * length;
                overflow = product > Integer.MAX_VALUE;
                size = (int) product;
            }
        }

        // 長さ0の次元があれば0を返し，無くて範囲を超えていれば例外を投げる
        if (hasZero) {
            return 0;
        } else if (overflow) {
            throw new IllegalArgumentException("形状" + Arrays.toString(shape) + "の要素の数がintの範囲を超える");
        }

        return size;
    }

    /// {@summary このテンソルを指定した形状に広げられないことを表す例外を作る．}  
    ///
    /// @param targetShape 広げようとした形状  
    /// @return 両方の形状をメッセージに含む例外  
    private IllegalArgumentException cannotBroadcast(int[] targetShape) {
        return new IllegalArgumentException(
                "形状" + Arrays.toString(this.shape) + "を" + Arrays.toString(targetShape) + "に広げられない");
    }

    /// {@summary 形状が同じ2つのテンソルの，要素ごとの二項演算の結果を返す．}  
    ///
    /// @param other 右側のテンソル  
    /// @param operator 要素に施す演算．第1引数がこのテンソルの要素，第2引数が`other`の要素  
    /// @return 要素ごとに`operator`を施したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    private Tensor combine(Tensor other, FloatBinaryOperator operator) {
        Objects.requireNonNull(other, "other");

        // 形状が違えば，例外を投げる
        if (!Arrays.equals(this.shape, other.shape)) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(this.shape) + "と" + Arrays.toString(other.shape) + "が違う");
        }

        // 同じ位置の要素どうしに演算を施す
        float[] result = new float[this.values.length];
        for (int i = 0; i < this.values.length; i++) {
            result[i] = operator.apply(this.values[i], other.values[i]);
        }

        return new Tensor(this.shape, result);
    }

    /// {@summary 要素ごとの単項演算の結果を返す．}  
    ///
    /// @param operator 要素に施す演算  
    /// @return 要素ごとに`operator`を施したテンソル  
    private Tensor map(FloatUnaryOperator operator) {

        // 各要素に演算を施す
        float[] result = new float[this.values.length];
        for (int i = 0; i < this.values.length; i++) {
            result[i] = operator.apply(this.values[i]);
        }

        return new Tensor(this.shape, result);
    }

    /// {@summary 2つの`float`から`float`を求める演算．}  
    @FunctionalInterface
    private interface FloatBinaryOperator {

        /// {@summary 演算を施す．}  
        ///
        /// @param a 第1の値  
        /// @param b 第2の値  
        /// @return 演算の結果  
        float apply(float a, float b);
    }

    /// {@summary 1つの`float`から`float`を求める演算．}  
    @FunctionalInterface
    private interface FloatUnaryOperator {

        /// {@summary 演算を施す．}  
        ///
        /// @param a 値  
        /// @return 演算の結果  
        float apply(float a);
    }
}
