package tetranous.tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.function.UnaryOperator;

/// {@summary 任意の次元数を持つ，`float`の要素の多次元配列．}  
///
/// テンソルは不変である．作った後に形状と要素の値は変わらず，演算は常に新しいテンソルを返す．  
///
/// 形状は，各次元の長さを並べたものである．次元数0の形状`()`は，要素を1個持つスカラーを表す．長さ0の次元を持つ形状は，要素を持たない．  
///
/// 演算は，積・和・指数関数などの計算の1回ごとに，結果を`float`に丸める．  
///
/// 要素はNaNにならない．NaNを指定してテンソルを作ることはできず，演算の結果にNaNが生じる場合は[ArithmeticException]が投げられる．正と負の無限大は，要素として持てる．  
///
/// [#withGradient()]で独立変数を作り，その独立変数を使って形状`()`のテンソルを求めると，[#backward(List)]で各独立変数についての勾配を得られる．  
///
/// 例えば，独立変数`a`と`b`についての`e`の勾配を次のように求める．  
///
/// ```java
/// Tensor.setDevice(Device.CPU);
/// Tensor a = Tensor.scalar(2).withGradient();
/// Tensor b = Tensor.scalar(3).withGradient();
///
/// // eの値を求める
/// Tensor c = a.multiply(b);
/// Tensor r = c.subtract(Tensor.scalar(4));
/// Tensor e = r.multiply(r);
///
/// // aとbの順に勾配を求める
/// List<Tensor> gradients = e.backward(List.of(a, b));
/// float gradientA = gradients.get(0).get(); // 12
/// float gradientB = gradients.get(1).get(); // 8
/// ```
///
/// 自動微分に対応しない演算で値だけを使うには，[#detach()]で定数にする．  
///
/// 自動微分の仕組みは，`docs/concepts/math/automatic-differentiation.md`を参照．  
public final class Tensor {
    /// {@summary プログラム全体で使うデバイスの設定．}  
    private static final DeviceSetting DEVICE_SETTING = new DeviceSetting();

    /// {@summary プログラム全体で使う乱数生成器．}  
    private static final Random RANDOM = new Random();

    /// {@summary 各次元の長さ．}  
    ///
    /// このクラスは，作った後にこの配列を書き換えず，外へは複製だけを渡す．このため，演算の結果のテンソルとこの配列を共有してよい．  
    private final int[] shape;

    /// {@summary 要素の値．}  
    ///
    /// [#of(int\[\], float\[\])]の`values`と同じ順に並べる．このクラスは，作った後にこの配列を書き換えず，外へは複製だけを渡す．このため，演算の結果のテンソルとこの配列を共有してよい．  
    private final float[] values;

    /// {@summary このテンソルの計算グラフのノード．計算グラフに含まれない場合は`null`．}  
    private final GradientNode gradientNode;

    /// {@summary 検査済みの形状と要素の配列をそのまま持つテンソルを作る．}  
    ///
    /// 引数の配列は複製せずに持つので，呼び出し側は渡した後に配列を書き換えない．  
    ///
    /// @param shape 検査済みの形状  
    /// @param values 要素の数が`shape`に合い，NaNを含まない配列  
    /// @param gradientNode 計算グラフのノード．定数なら`null`  
    private Tensor(int[] shape, float[] values, GradientNode gradientNode) {
        this.shape = shape;
        this.values = values;
        this.gradientNode = gradientNode;
    }

    /// {@summary 演算の結果にNaNが無いことを確かめてテンソルを作る．}  
    ///
    /// @param shape 検査済みの形状  
    /// @param values 演算で求めた，`shape`に合う要素数の配列  
    /// @param gradientNode 計算グラフのノード．定数なら`null`  
    /// @return 演算の結果のテンソル  
    /// @throws ArithmeticException `values`にNaNがある場合  
    private static Tensor fromResult(int[] shape, float[] values, GradientNode gradientNode) {
        // NaNの要素があれば，例外を投げる
        if (Tensor.containsNaN(values)) {
            throw new ArithmeticException("演算の結果にNaNが生じた");
        }

        return new Tensor(shape, values, gradientNode);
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

    /// {@summary プログラム全体で使う乱数のシード値を設定する．}  
    ///
    /// 同じシード値を設定して同じ順に乱数を使うと，同じ値を再現できる．設定を省くと[Random]がシード値を決める．  
    ///
    /// @param seed シード値  
    public static void setSeed(long seed) {
        Tensor.RANDOM.setSeed(seed);
    }

    /// {@summary 0を中心とする一様分布の乱数を要素に持つテンソルを作る．}  
    ///
    /// @param shape 各次元の長さ  
    /// @param bound 分布の上限．正の有限の値を指定する．下限は符号を反転した値になる  
    /// @return 行優先の順で乱数を並べた定数のテンソル  
    /// @throws NullPointerException `shape`が`null`の場合  
    /// @throws IllegalArgumentException 形状に負の長さがある場合，要素の数が`int`の範囲を超える場合，`bound`が正の有限の値でない場合  
    /// @throws IllegalStateException デバイスが設定されていない場合  
    public static Tensor uniform(int[] shape, float bound) {
        Objects.requireNonNull(shape, "shape");
        Tensor.requireDevice();

        // 分布の上限を確かめる
        if (bound <= 0 || !Float.isFinite(bound)) {
            throw new IllegalArgumentException("一様分布の上限" + bound + "が正の有限の値でない");
        }

        // 0以上1未満の乱数を，指定した範囲に移す
        int[] copiedShape = shape.clone();
        float[] values = new float[Tensor.sizeOf(copiedShape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = (2 * Tensor.RANDOM.nextFloat() - 1) * bound;
        }

        return new Tensor(copiedShape, values, null);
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
        int[] copiedShape = shape.clone();
        int size = Tensor.sizeOf(copiedShape);

        // 値の個数が形状の要素の数と違えば，例外を投げる
        if (values.length != size) {
            throw new IllegalArgumentException(
                    "valuesの長さ" + values.length + "が，形状" + Arrays.toString(copiedShape) + "の要素の数" + size + "と違う");
        }

        // テンソルに持たせる複製にNaNが無いことを確かめる
        float[] copiedValues = values.clone();
        if (Tensor.containsNaN(copiedValues)) {
            throw new IllegalArgumentException("valuesにNaNがある");
        }

        return new Tensor(copiedShape, copiedValues, null);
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

        return new Tensor(new int[0], new float[] {value}, null);
    }

    /// {@summary このテンソルと同じ形状と要素を持つ独立変数を作る．}  
    ///
    /// 呼び出すたびに別の独立変数を作る．元のテンソルを求めた演算には勾配を伝えない．  
    ///
    /// @return 新しい独立変数  
    public Tensor withGradient() {
        return new Tensor(this.shape, this.values, GradientNode.independentVariable());
    }

    /// {@summary このテンソルの値を定数として返す．}  
    ///
    /// @return 形状と要素が同じで，元の独立変数に勾配を伝えないテンソル  
    public Tensor detach() {
        // 既に定数ならそのまま返す
        if (this.gradientNode == null) {
            return this;
        }

        return new Tensor(this.shape, this.values, null);
    }

    /// {@summary 形状`()`のこのテンソルから逆伝播し，各独立変数についての勾配を求める．}  
    ///
    /// 1つの独立変数を複数の経路で使った場合は，各経路からの勾配を足す．このテンソルを求めるのに使わなかった独立変数の勾配は，すべての要素が0になる．同じ独立変数を複数回指定すると，各位置に同じ勾配が入る．  
    ///
    /// 呼び出すたびに勾配を求め直す．返す勾配は定数として扱える．  
    ///
    /// @param independentVariables [#withGradient()]で作った独立変数の一覧．空でもよい  
    /// @return 各独立変数と同じ形状の勾配を`independentVariables`と同じ順に並べた，変更できない一覧  
    /// @throws NullPointerException `independentVariables`かその要素が`null`の場合  
    /// @throws IllegalArgumentException このテンソルの形状が`()`でない場合，一覧に独立変数以外のテンソルがある場合  
    /// @throws ArithmeticException 逆伝播の途中でNaNが生じる場合  
    public List<Tensor> backward(List<Tensor> independentVariables) {
        List<Tensor> copiedIndependentVariables = List.copyOf(independentVariables);

        // 逆伝播の始点がスカラーであることを確かめる
        if (this.shape.length != 0) {
            throw new IllegalArgumentException("形状" + Arrays.toString(this.shape) + "がスカラーでない");
        }

        // 一覧の各要素が独立変数であることを確かめる
        for (Tensor independentVariable : copiedIndependentVariables) {
            // 計算グラフに含まれない値か，演算の結果なら例外を投げる
            if (independentVariable.gradientNode == null || !independentVariable.gradientNode.isIndependentVariable()) {
                throw new IllegalArgumentException("independentVariablesに独立変数でないテンソルがある");
            }
        }

        // 独立変数を使って計算した場合だけ逆伝播する
        Map<GradientNode, Tensor> gradients = Map.of();
        if (this.gradientNode != null) {
            gradients = this.gradientNode.backward();
        }

        // 指定された順に勾配を並べる
        List<Tensor> result = new ArrayList<>(copiedIndependentVariables.size());
        for (Tensor independentVariable : copiedIndependentVariables) {
            Tensor gradient = gradients.get(independentVariable.gradientNode);

            // 使わなかった独立変数には元の形状で0を返す
            if (gradient == null) {
                gradient = new Tensor(independentVariable.shape, new float[independentVariable.values.length], null);
            }

            result.add(gradient);
        }

        return List.copyOf(result);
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

        // 勾配を元の形状に戻す規則を記録する
        int[] originalShape = this.shape;
        GradientNode node = GradientNode.unary(this.gradientNode, gradient -> gradient.reshape(originalShape));
        return new Tensor(targetShape.clone(), this.values, node);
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

        // 要素がある場合だけ行と列を入れ替える
        float[] result = new float[this.values.length];
        if (result.length != 0) {
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < columns; j++) {
                    result[j * rows + i] = this.values[i * columns + j];
                }
            }
        }

        // 入力が計算グラフに含まれる場合は，逆伝播で勾配を転置する規則を記録する
        GradientNode node = GradientNode.unary(this.gradientNode, Tensor::transpose);
        return Tensor.fromResult(new int[] {columns, rows}, result, node);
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
            // 長さ1の次元では進み幅を0のままにする
            if (this.shape[dimension] != 1) {
                steps[dimension + offset] = step;
            }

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

        // 同じ入力から広げた要素の勾配を足す規則を記録する
        int[] originalShape = this.shape;
        GradientNode node = GradientNode.unary(this.gradientNode, gradient -> gradient.sumTo(originalShape));
        return Tensor.fromResult(targetShape.clone(), result, node);
    }

    /// {@summary 要素ごとの和を返す．}  
    ///
    /// @param other 足すテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this + other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 正の無限大と負の無限大を足す要素がある場合  
    public Tensor add(Tensor other) {
        // 和を求め，両方の入力に同じ勾配を伝える規則を指定する
        return this.combine(other, (a, b) -> a + b, UnaryOperator.identity(), UnaryOperator.identity());
    }

    /// {@summary 要素ごとの差を返す．}  
    ///
    /// @param other 引くテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this - other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 同じ符号の無限大どうしを引く要素がある場合  
    public Tensor subtract(Tensor other) {
        // 差を求め，引く側に伝える勾配だけ符号を反転する規則を指定する
        return this.combine(other, (a, b) -> a - b, UnaryOperator.identity(), Tensor::negate);
    }

    /// {@summary 要素ごとの積を返す．}  
    ///
    /// @param other 掛けるテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this * other`を計算したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 0と無限大を掛ける要素がある場合  
    public Tensor multiply(Tensor other) {
        Objects.requireNonNull(other, "other");

        // 積を求め，勾配にもう一方の入力を掛ける規則を指定する
        Tensor left = this.detach();
        Tensor right = other.detach();
        return this.combine(other, (a, b) -> a * b, right::multiply, left::multiply);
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
    /// @throws UnsupportedOperationException このテンソルか`other`が独立変数か，独立変数を使った演算の結果である場合  
    public Tensor divide(Tensor other) {
        return this.combine(other, (a, b) -> a / b);
    }

    /// {@summary 要素ごとの大きいほうの値を返す．}  
    ///
    /// `0`と`-0`では，順によらず`0`を返す([Math#max(float, float)]と同じ)．  
    ///
    /// @param other 比べるテンソル．形状がこのテンソルと同じであること．形状が違う場合は，先に[#broadcastTo(int...)]でそろえる  
    /// @return 要素ごとに`this`と`other`の大きいほうを並べたテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws UnsupportedOperationException このテンソルか`other`が独立変数か，独立変数を使った演算の結果である場合  
    public Tensor maximum(Tensor other) {
        return this.combine(other, Math::max);
    }

    /// {@summary 要素ごとに符号を反転したテンソルを返す．}  
    ///
    /// @return 要素ごとに`-this`を計算したテンソル  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor negate() {
        this.requireDetached();
        return this.map(a -> -a);
    }

    /// {@summary 要素ごとの指数関数の値を返す．}  
    ///
    /// @return 要素ごとにネイピア数の`this`乗を計算したテンソル  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor exp() {
        this.requireDetached();
        return this.map(a -> (float) Math.exp(a));
    }

    /// {@summary 要素ごとの自然対数を返す．}  
    ///
    /// 0の要素は負の無限大になる．  
    ///
    /// @return 要素ごとに`this`の自然対数を計算したテンソル  
    /// @throws ArithmeticException 負の要素がある場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor log() {
        this.requireDetached();
        return this.map(a -> (float) Math.log(a));
    }

    /// {@summary 各要素に関数を施し，逆伝播で使う規則を指定する．}  
    ///
    /// `backward`は[#backward(List)]で逆伝播するときに呼ばれる．どちらの関数も，同じ引数にはいつ呼んでも同じ値を返すものを指定する．  
    ///
    /// 例えば，各要素を2乗する場合は，`map(x -> x * x, (x, g) -> 2 * x * g)`とする．  
    ///
    /// @param function 入力の要素から出力の要素を求める関数  
    /// @param backward 入力の要素についての勾配を求める関数．第1引数が入力の要素，第2引数が出力の対応する要素についての勾配  
    /// @return 各要素に`function`を施した，このテンソルと同じ形状のテンソル  
    /// @throws NullPointerException `function`か`backward`が`null`の場合  
    /// @throws ArithmeticException `function`がNaNを返す場合  
    public Tensor map(FloatUnaryOperator function, FloatBinaryOperator backward) {
        Objects.requireNonNull(function, "function");
        Objects.requireNonNull(backward, "backward");

        // 入力の各要素と同じ位置の勾配にbackwardを施す規則を記録する
        Tensor input = this.detach();
        GradientNode node = GradientNode.unary(this.gradientNode, gradient -> input.combine(gradient, backward));
        return Tensor.fromResult(this.shape, input.mapValues(function), node);
    }

    /// {@summary すべての要素の和を返す．}  
    ///
    /// 要素を行優先の順に足す．要素が無ければ0を返す．  
    ///
    /// @return 和を要素に持つ，形状`()`のテンソル  
    /// @throws ArithmeticException 足す途中で正の無限大と負の無限大の和が生じる場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor sum() {
        this.requireDetached();
        return this.reshape(this.values.length).sum(0).reshape();
    }

    /// {@summary 指定した次元に沿った和を返す．}  
    ///
    /// 指定した次元の長さを1にした形状のテンソルを返す．結果の各要素は，このテンソルのうち，指定した次元以外の添字が結果の要素と同じ要素すべての和である．形状`(2, 3)`のテンソルの`sum(1)`は，各行の和を並べた形状`(2, 1)`のテンソルである．  
    ///
    /// その次元の添字の小さい順に足す．その次元の長さが0なら，和は0である．  
    ///
    /// @param dimension 和をとる次元．0以上，次元数未満  
    /// @return 和を要素に持つテンソル  
    /// @throws IndexOutOfBoundsException `dimension`が0未満か，次元数以上の場合  
    /// @throws IllegalArgumentException 結果の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException 足す途中で正の無限大と負の無限大の和が生じる場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor sum(int dimension) {
        this.requireDetached();
        return this.reduce(dimension, (a, b) -> a + b);
    }

    /// {@summary すべての要素の平均を返す．}  
    ///
    /// [#sum()]の値を要素の数で割る．  
    ///
    /// @return 平均を要素に持つ，形状`()`のテンソル  
    /// @throws IllegalArgumentException 要素が無い場合  
    /// @throws ArithmeticException 足す途中で正の無限大と負の無限大の和が生じる場合  
    public Tensor mean() {
        this.requireElements();
        float mean = this.detach().sum().get() / this.values.length;

        // 勾配を要素の数で割って全要素に配る規則を記録する
        int[] originalShape = this.shape;
        int size = this.values.length;
        GradientNode node = GradientNode.unary(this.gradientNode,
                gradient -> Tensor.scalar(gradient.get() / size).broadcastTo(originalShape));
        return Tensor.fromResult(new int[0], new float[] {mean}, node);
    }

    /// {@summary 指定した次元に沿った平均を返す．}  
    ///
    /// [#sum(int)]の各要素を，指定した次元の長さで割る．結果の形状は[#sum(int)]と同じである．  
    ///
    /// @param dimension 平均をとる次元．0以上，次元数未満  
    /// @return 平均を要素に持つテンソル  
    /// @throws IndexOutOfBoundsException `dimension`が0未満か，次元数以上の場合  
    /// @throws IllegalArgumentException 指定した次元の長さが0の場合  
    /// @throws ArithmeticException 足す途中で正の無限大と負の無限大の和が生じる場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor mean(int dimension) {
        this.requireDetached();
        this.requireNonZeroLength(dimension);
        float length = this.shape[dimension];
        return this.sum(dimension).map(a -> a / length);
    }

    /// {@summary すべての要素の最大値を返す．}  
    ///
    /// @return 最大値を要素に持つ，形状`()`のテンソル  
    /// @throws IllegalArgumentException 要素が無い場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor max() {
        this.requireDetached();
        this.requireElements();
        return this.reshape(this.values.length).max(0).reshape();
    }

    /// {@summary 指定した次元に沿った最大値を返す．}  
    ///
    /// 指定した次元の長さを1にした形状のテンソルを返す．結果の各要素は，このテンソルのうち，指定した次元以外の添字が結果の要素と同じ要素すべての最大値である．形状`(2, 3)`のテンソルの`max(1)`は，各行の最大値を並べた形状`(2, 1)`のテンソルである．  
    ///
    /// 最大値が複数あれば，その次元の添字が最も小さい要素の値を返す．`0`と`-0`のように`==`で等しい値は同じ大きさとして扱うので，返す値の符号は添字の順で決まる．  
    ///
    /// @param dimension 最大値をとる次元．0以上，次元数未満  
    /// @return 最大値を要素に持つテンソル  
    /// @throws IndexOutOfBoundsException `dimension`が0未満か，次元数以上の場合  
    /// @throws IllegalArgumentException 指定した次元の長さが0の場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public Tensor max(int dimension) {
        this.requireDetached();
        this.requireNonZeroLength(dimension);
        return this.reduce(dimension, (a, b) -> b > a ? b : a);
    }

    /// {@summary 指定した次元に沿った最大値の，その次元での添字を返す．}  
    ///
    /// 最大値が複数あれば，最も小さい添字を返す．返した添字の位置にあるこのテンソルの要素は，[#max(int)]の結果の対応する要素と等しい．  
    ///
    /// @param dimension 最大値をとる次元．0以上，次元数未満  
    /// @return 最大値の添字の配列．[#max(int)]の結果の[#toArray()]と同じ順に並ぶ．形状`(2, 3)`のテンソルの`argmax(1)`は，各行で最大の要素の列の添字を2つ並べた配列である  
    /// @throws IndexOutOfBoundsException `dimension`が0未満か，次元数以上の場合  
    /// @throws IllegalArgumentException 指定した次元の長さが0の場合  
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    public int[] argmax(int dimension) {
        this.requireDetached();
        this.requireNonZeroLength(dimension);

        // 要素が無ければ，空の配列を返す．ほかの次元の長さの積がintの範囲を超えても，ループを回さないようにする
        if (this.values.length == 0) {
            return new int[0];
        }

        int length = this.shape[dimension];
        int inner = this.innerSize(dimension);
        int outer = this.values.length / (length * inner);

        // 結果の各位置について，その次元の添字の小さい順に比べ，より大きい値を見つけたときだけ添字を更新する
        int[] result = new int[outer * inner];
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                int base = o * length * inner + i;
                float best = this.values[base];
                int bestIndex = 0;
                for (int k = 1; k < length; k++) {
                    float value = this.values[base + k * inner];

                    // より大きい値なら，値と添字を更新する
                    if (value > best) {
                        best = value;
                        bestIndex = k;
                    }
                }
                result[o * inner + i] = bestIndex;
            }
        }

        return result;
    }

    /// {@summary 次元数2のテンソルどうしの行列積を返す．}  
    ///
    /// 形状`(m, k)`のこのテンソルと形状`(k, n)`の`other`から，形状`(m, n)`のテンソルを作る．結果の添字`(i, j)`の要素は，このテンソルの添字`(i, p)`の要素と`other`の添字`(p, j)`の要素の積を，`p = 0, 1, …, k - 1`について足した値である．  
    ///
    /// `p = 0`の積を初めの値とし，`p = 1, 2, …`の積を`p`の小さい順に足す．`k`が0なら，結果のすべての要素は0である．  
    ///
    /// @param other 右から掛けるテンソル．次元数が2で，次元0の長さがこのテンソルの次元1の長さと同じであること  
    /// @return 行列積を要素に持つ，形状`(m, n)`のテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException このテンソルか`other`の次元数が2でない場合，このテンソルの次元1の長さと`other`の次元0の長さが違う場合，結果の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException 掛ける途中で0と無限大の積が生じる場合か，足す途中で正の無限大と負の無限大の和が生じる場合  
    public Tensor matrixMultiply(Tensor other) {
        Objects.requireNonNull(other, "other");

        // どちらかの次元数が2でなければ，例外を投げる
        if (this.shape.length != 2 || other.shape.length != 2) {
            throw new IllegalArgumentException(
                    "行列積は次元数2のテンソルどうしだけで求められ，形状" + Arrays.toString(this.shape) + "と"
                            + Arrays.toString(other.shape) + "の行列積は求められない");
        }

        int rows = this.shape[0];
        int terms = this.shape[1];
        int columns = other.shape[1];

        // このテンソルの次元1の長さとotherの次元0の長さが違えば，例外を投げる
        if (other.shape[0] != terms) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(this.shape) + "の次元1の長さと，形状" + Arrays.toString(other.shape)
                            + "の次元0の長さが違う");
        }

        int[] resultShape = {rows, columns};
        float[] result = new float[Tensor.sizeOf(resultShape)];

        // 結果に要素があり，足す積もあるときだけ計算する
        if (result.length != 0 && terms != 0) {
            // 結果の各位置について，p = 0の積を初めの値とし，pの小さい順に積を足す
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < columns; j++) {
                    float accumulated = this.values[i * terms] * other.values[j];
                    for (int p = 1; p < terms; p++) {
                        accumulated += this.values[i * terms + p] * other.values[p * columns + j];
                    }
                    result[i * columns + j] = accumulated;
                }
            }
        }

        // もう一方の入力を転置し，勾配との行列積を求める規則を記録する
        Tensor left = this.detach();
        Tensor right = other.detach();
        GradientNode node = GradientNode.binary(
                this.gradientNode, gradient -> gradient.matrixMultiply(right.transpose()),
                other.gradientNode, gradient -> left.transpose().matrixMultiply(gradient));

        return Tensor.fromResult(resultShape, result, node);
    }

    /// {@summary このテンソルが計算グラフに含まれないことを確かめる．}  
    ///
    /// @throws UnsupportedOperationException このテンソルが独立変数か，独立変数を使った演算の結果である場合  
    private void requireDetached() {
        // このテンソルが自動微分の対象なら，例外を投げる
        if (this.gradientNode != null) {
            throw new UnsupportedOperationException("自動微分に対応していない演算である");
        }
    }

    /// {@summary ブロードキャストで広げた次元に沿って勾配を足す．}  
    ///
    /// @param originalShape ブロードキャストの前の形状  
    /// @return 元の形状の勾配  
    /// @throws ArithmeticException 足す途中で正の無限大と負の無限大の和が生じる場合  
    private Tensor sumTo(int[] originalShape) {
        // 広げた後に要素が無ければ，途中の形状にかかわらず元の要素の勾配はすべて0になる
        if (this.values.length == 0) {
            return new Tensor(originalShape, new float[Tensor.sizeOf(originalShape)], null);
        }

        // 先頭に補った次元と，長さ1から広げた次元の和をとる
        Tensor result = this;
        int offset = this.shape.length - originalShape.length;
        for (int dimension = 0; dimension < this.shape.length; dimension++) {
            // 先頭に補った次元では，元の長さを1とする
            int length = 1;
            if (dimension >= offset) {
                length = originalShape[dimension - offset];
            }

            // 長さが変わった次元だけを集約する
            if (length != this.shape[dimension]) {
                result = result.sum(dimension);
            }
        }

        return result.reshape(originalShape);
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

    /// {@summary 要素があることを確かめる．}  
    ///
    /// @throws IllegalArgumentException 要素が無い場合  
    private void requireElements() {
        // 要素が無ければ，例外を投げる
        if (this.values.length == 0) {
            throw new IllegalArgumentException("形状" + Arrays.toString(this.shape) + "のテンソルは要素を持たない");
        }
    }

    /// {@summary 次元が範囲内にあり，その長さが0でないことを確かめる．}  
    ///
    /// @param dimension 確かめる次元  
    /// @throws IndexOutOfBoundsException `dimension`が0未満か，次元数以上の場合  
    /// @throws IllegalArgumentException 指定した次元の長さが0の場合  
    private void requireNonZeroLength(int dimension) {
        Objects.checkIndex(dimension, this.shape.length);

        // 次元の長さが0なら，例外を投げる
        if (this.shape[dimension] == 0) {
            throw new IllegalArgumentException(
                    "形状" + Arrays.toString(this.shape) + "の次元" + dimension + "の長さが0である");
        }
    }

    /// {@summary 指定した次元より後のすべての次元の長さの積を返す．}  
    ///
    /// 呼び出し側は，積が`int`の範囲に収まることを確かめてから呼ぶ．  
    ///
    /// @param dimension 次元  
    /// @return 指定した次元より後の次元の長さの積．後に次元が無ければ1  
    private int innerSize(int dimension) {
        // 後ろの次元の長さを順に掛ける
        int size = 1;
        for (int d = dimension + 1; d < this.shape.length; d++) {
            size *= this.shape[d];
        }

        return size;
    }

    /// {@summary 指定した次元に沿って，要素を二項演算で集約した結果を返す．}  
    ///
    /// その次元の添字が0の要素を初めの値とし，添字1，2，…の要素を順に`operator`でそれまでの値と組み合わせる．その次元の長さが0なら，結果の要素は0である．  
    ///
    /// @param dimension 集約する次元  
    /// @param operator 集約に使う演算．第1引数がそれまでの値，第2引数が次の要素  
    /// @return 指定した次元の長さを1にした形状のテンソル  
    /// @throws IndexOutOfBoundsException `dimension`が0未満か，次元数以上の場合  
    /// @throws IllegalArgumentException 結果の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException 結果の要素にNaNが生じる場合  
    private Tensor reduce(int dimension, FloatBinaryOperator operator) {
        Objects.checkIndex(dimension, this.shape.length);
        int[] resultShape = this.shape.clone();
        resultShape[dimension] = 1;
        float[] result = new float[Tensor.sizeOf(resultShape)];
        int length = this.shape[dimension];

        // 結果か元のテンソルが要素を持たなければ，0の要素を返す．ほかの次元の長さの積がintの範囲を超えても，ループを回さないようにする
        if (result.length == 0 || length == 0) {
            return Tensor.fromResult(resultShape, result, null);
        }

        int inner = this.innerSize(dimension);
        int outer = result.length / inner;

        // 結果の各位置について，その次元の添字の小さい順に要素を組み合わせる
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                int base = o * length * inner + i;
                float accumulated = this.values[base];
                for (int k = 1; k < length; k++) {
                    accumulated = operator.apply(accumulated, this.values[base + k * inner]);
                }
                result[o * inner + i] = accumulated;
            }
        }

        return Tensor.fromResult(resultShape, result, null);
    }

    /// {@summary このテンソルを指定した形状に広げられないことを表す例外を作る．}  
    ///
    /// @param targetShape 広げようとした形状  
    /// @return 両方の形状をメッセージに含む例外  
    private IllegalArgumentException cannotBroadcast(int[] targetShape) {
        return new IllegalArgumentException(
                "形状" + Arrays.toString(this.shape) + "を" + Arrays.toString(targetShape) + "に広げられない");
    }

    /// {@summary 2つの定数に要素ごとの二項演算を施す．}  
    ///
    /// @param other 右側のテンソル  
    /// @param operator 要素に施す演算．第1引数がこのテンソルの要素，第2引数が`other`の要素  
    /// @return 要素ごとに`operator`を施したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 結果の要素にNaNが生じる場合  
    /// @throws UnsupportedOperationException どちらかの入力が定数でない場合  
    private Tensor combine(Tensor other, FloatBinaryOperator operator) {
        Objects.requireNonNull(other, "other");
        this.requireDetached();
        other.requireDetached();
        return this.combine(other, operator, null, null);
    }

    /// {@summary 形状が同じ2つのテンソルの，要素ごとの二項演算の結果を返す．}  
    ///
    /// @param other 右側のテンソル  
    /// @param operator 要素に施す演算．第1引数がこのテンソルの要素，第2引数が`other`の要素  
    /// @param leftBackward 左の入力に勾配を伝える関数．左の入力が定数なら`null`でもよい  
    /// @param rightBackward 右の入力に勾配を伝える関数．右の入力が定数なら`null`でもよい  
    /// @return 要素ごとに`operator`を施したテンソル  
    /// @throws NullPointerException `other`が`null`の場合  
    /// @throws IllegalArgumentException 形状が違う場合  
    /// @throws ArithmeticException 結果の要素にNaNが生じる場合  
    private Tensor combine(Tensor other, FloatBinaryOperator operator,
            UnaryOperator<Tensor> leftBackward, UnaryOperator<Tensor> rightBackward) {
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

        // 計算グラフに含まれる各入力に勾配を伝える規則を記録する
        GradientNode node = GradientNode.binary(this.gradientNode, leftBackward, other.gradientNode, rightBackward);
        return Tensor.fromResult(this.shape, result, node);
    }

    /// {@summary 要素ごとの単項演算の結果を返す．}  
    ///
    /// @param operator 要素に施す演算  
    /// @return 要素ごとに`operator`を施したテンソル  
    /// @throws ArithmeticException 結果の要素にNaNが生じる場合  
    private Tensor map(FloatUnaryOperator operator) {
        return Tensor.fromResult(this.shape, this.mapValues(operator), null);
    }

    /// {@summary 各要素に単項演算を施した値を配列で返す．}  
    ///
    /// @param operator 要素に施す演算  
    /// @return 元の要素と同じ順に結果を並べた配列  
    private float[] mapValues(FloatUnaryOperator operator) {
        // 各要素に演算を施す
        float[] result = new float[this.values.length];
        for (int i = 0; i < this.values.length; i++) {
            result[i] = operator.apply(this.values[i]);
        }

        return result;
    }

    /// {@summary 2つの`float`から`float`を求める演算．}  
    @FunctionalInterface
    public interface FloatBinaryOperator {
        /// {@summary 演算を施す．}  
        ///
        /// @param a 第1の値  
        /// @param b 第2の値  
        /// @return 演算の結果  
        float apply(float a, float b);
    }

    /// {@summary 1つの`float`から`float`を求める演算．}  
    @FunctionalInterface
    public interface FloatUnaryOperator {
        /// {@summary 演算を施す．}  
        ///
        /// @param a 値  
        /// @return 演算の結果  
        float apply(float a);
    }
}
