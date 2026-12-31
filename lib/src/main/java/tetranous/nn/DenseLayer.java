package tetranous.nn;

import java.util.Arrays;
import java.util.Objects;
import tetranous.tensor.Tensor;

/// {@summary 全結合層．}  
///
/// 入力の数を`k`，ノードの数を`m`，ミニバッチのデータの数を`n`とする．`k`・`m`・`n`は，どれも0以上である．  
///
/// 理論は，`docs/concepts/neural-network/dense-layer.md`を参照．  
public final class DenseLayer {

    /// {@summary ノードの数．}  
    private final int nodeCount;

    /// {@summary 重みの初期化方法．初期化済みなら`null`．}  
    private final WeightInitializer weightInitializer;

    /// {@summary 重み．未初期化なら`null`．}  
    private final Tensor weight;

    /// {@summary バイアス．未初期化なら`null`．}  
    private final Tensor bias;

    /// {@summary 活性化関数．}  
    private final ActivationFunction activationFunction;

    /// {@summary 未初期化の全結合層を作る．}  
    ///
    /// 重みの初期化には[WeightInitializer#XAVIER_UNIFORM]を使う．  
    ///
    /// @param nodeCount ノードの数`m`(0以上)  
    /// @param activationFunction 活性化関数  
    /// @throws NullPointerException `activationFunction`が`null`の場合  
    /// @throws IllegalArgumentException ノードの数が負の場合  
    public DenseLayer(int nodeCount, ActivationFunction activationFunction) {
        this(nodeCount, activationFunction, WeightInitializer.XAVIER_UNIFORM);
    }

    /// {@summary 重みの初期化方法を指定して未初期化の全結合層を作る．}  
    ///
    /// [DenseNetwork#DenseNetwork(int, DenseLayer...)]に渡すと，入力の数に合わせて重みとバイアスが決まる．  
    ///
    /// @param nodeCount ノードの数`m`(0以上)  
    /// @param activationFunction 活性化関数  
    /// @param weightInitializer 重みの初期化方法  
    /// @throws NullPointerException `activationFunction`か`weightInitializer`が`null`の場合  
    /// @throws IllegalArgumentException ノードの数が負の場合  
    public DenseLayer(int nodeCount, ActivationFunction activationFunction, WeightInitializer weightInitializer) {
        // ノードの数が負なら，例外を投げる
        if (nodeCount < 0) {
            throw new IllegalArgumentException("ノードの数" + nodeCount + "が負である");
        }

        this.nodeCount = nodeCount;
        this.activationFunction = Objects.requireNonNull(activationFunction, "activationFunction");
        this.weightInitializer = Objects.requireNonNull(weightInitializer, "weightInitializer");
        this.weight = null;
        this.bias = null;
    }

    /// {@summary 重み・バイアス・活性化関数を指定して初期化済みの全結合層を作る．}  
    ///
    /// 例えば，テストで手計算と出力を比べるときは，`new DenseLayer(weight, bias, ActivationFunction.IDENTITY)`で手計算と同じ重みとバイアスを使える．通常の学習には[#DenseLayer(int, ActivationFunction)]などで作った層を[DenseNetwork#DenseNetwork(int, DenseLayer...)]に渡す．  
    ///
    /// @param weight 形状`(m, k)`の重み  
    /// @param bias 形状`(m)`のバイアス  
    /// @param activationFunction 活性化関数  
    /// @throws NullPointerException `weight`・`bias`・`activationFunction`のどれかが`null`の場合  
    /// @throws IllegalArgumentException `weight`の次元数が2でない場合，`bias`の次元数が1でない場合，`weight`の次元0の長さと`bias`の長さが違う場合  
    DenseLayer(Tensor weight, Tensor bias, ActivationFunction activationFunction) {
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(bias, "bias");
        Objects.requireNonNull(activationFunction, "activationFunction");
        int[] weightShape = weight.shape();
        int[] biasShape = bias.shape();

        // 重みの次元数が2でなければ，例外を投げる
        if (weightShape.length != 2) {
            throw new IllegalArgumentException("重みの形状" + Arrays.toString(weightShape) + "の次元数が2でない");
        }

        // バイアスの次元数が1でなければ，例外を投げる
        if (biasShape.length != 1) {
            throw new IllegalArgumentException("バイアスの形状" + Arrays.toString(biasShape) + "の次元数が1でない");
        }

        // 重みの次元0の長さとバイアスの長さが違えば，例外を投げる
        if (weightShape[0] != biasShape[0]) {
            throw new IllegalArgumentException(
                    "重みの形状" + Arrays.toString(weightShape) + "の次元0の長さと，バイアスの形状"
                            + Arrays.toString(biasShape) + "の長さが違う");
        }

        this.nodeCount = weightShape[0];
        this.weightInitializer = null;
        this.weight = weight;
        this.bias = bias;
        this.activationFunction = activationFunction;
    }

    /// {@summary 初期化済みかどうかを返す．}  
    ///
    /// @return 重みとバイアスが決まっていれば`true`  
    boolean isInitialized() {
        return this.weight != null;
    }

    /// {@summary 入力の数に合わせて初期化した新しい層を返す．}  
    ///
    /// @param inputCount 入力の数`k`(0以上)  
    /// @return 重みとバイアスが独立変数で，バイアスの各要素が0の層  
    /// @throws IllegalStateException 初期化済みの場合，デバイスが設定されていない場合  
    /// @throws IllegalArgumentException 入力の数が負の場合，重みの要素の数が`int`の範囲を超える場合  
    DenseLayer initialized(int inputCount) {
        // 初期化済みなら，例外を投げる
        if (this.isInitialized()) {
            throw new IllegalStateException("全結合層は初期化済みである");
        }

        // 重みを一様分布から取り出し，バイアスを0にする
        Tensor weight = this.weightInitializer.initialize(inputCount, this.nodeCount);
        Tensor bias = Tensor.of(new int[] {this.nodeCount}, new float[this.nodeCount]);
        return this.withParameters(weight, bias);
    }

    /// {@summary 指定した重みとバイアスを独立変数とする新しい層を返す．}  
    ///
    /// @param weight 形状`(m, k)`の重み  
    /// @param bias 形状`(m)`のバイアス  
    /// @return 活性化関数がこの層と同じ全結合層  
    /// @throws NullPointerException `weight`か`bias`が`null`の場合  
    /// @throws IllegalArgumentException 重みの次元数が2でない場合，バイアスの次元数が1でない場合，重みの次元0の長さとバイアスの長さが違う場合  
    DenseLayer withParameters(Tensor weight, Tensor bias) {
        return new DenseLayer(weight.withGradient(), bias.withGradient(), this.activationFunction);
    }

    /// {@summary 重みを取得する．}  
    ///
    /// 順伝播で使うテンソルそのものを返す．テンソルの形状と要素の値は変更できない．重みが独立変数の場合，逆伝播でこのテンソルを指定すると，重みについての勾配が得られる．  
    ///
    /// @return 形状`(m, k)`の重み  
    /// @throws IllegalStateException 未初期化の場合  
    Tensor getWeight() {
        // 未初期化なら，例外を投げる
        if (!this.isInitialized()) {
            throw new IllegalStateException("全結合層が未初期化である");
        }

        return this.weight;
    }

    /// {@summary バイアスを取得する．}  
    ///
    /// 順伝播で使うテンソルそのものを返す．テンソルの形状と要素の値は変更できない．バイアスが独立変数の場合，逆伝播でこのテンソルを指定すると，バイアスについての勾配が得られる．  
    ///
    /// @return 形状`(m)`のバイアス  
    /// @throws IllegalStateException 未初期化の場合  
    Tensor getBias() {
        // 未初期化なら，例外を投げる
        if (!this.isInitialized()) {
            throw new IllegalStateException("全結合層が未初期化である");
        }

        return this.bias;
    }

    /// {@summary 入力の数を取得する．}  
    ///
    /// @return 入力の数`k`  
    /// @throws IllegalStateException 未初期化の場合  
    public int inputCount() {
        return this.getWeight().shape()[1];
    }

    /// {@summary ノードの数を取得する．}  
    ///
    /// @return ノードの数`m`  
    public int nodeCount() {
        return this.nodeCount;
    }

    /// {@summary ミニバッチの入力に対する出力を計算する．}  
    ///
    /// @param input 形状`(n, k)`の入力  
    /// @return 形状`(n, m)`の出力  
    /// @throws NullPointerException `input`が`null`の場合  
    /// @throws IllegalArgumentException `input`の次元数が2でない場合，`input`の次元1の長さと入力の数が違う場合，出力の要素の数が`int`の範囲を超える場合  
    /// @throws ArithmeticException 計算の途中で，0と無限大の積か，正の無限大と負の無限大の和が生じる場合，活性化関数の値が定まらない場合(条件は[ActivationFunction]の各定数の説明を参照)  
    /// @throws IllegalStateException 未初期化の場合  
    public Tensor forward(Tensor input) {
        int inputCount = this.inputCount();
        Objects.requireNonNull(input, "input");
        int[] inputShape = input.shape();

        // 入力の次元数が2でなければ，例外を投げる
        if (inputShape.length != 2) {
            throw new IllegalArgumentException("入力の形状" + Arrays.toString(inputShape) + "の次元数が2でない");
        }

        // 入力の次元1の長さと入力の数が違えば，例外を投げる
        if (inputShape[1] != inputCount) {
            throw new IllegalArgumentException(
                    "入力の形状" + Arrays.toString(inputShape) + "の次元1の長さと，重みの形状"
                            + Arrays.toString(this.weight.shape()) + "の次元1の長さが違う");
        }

        // 重みだけを転置して入力との行列積を求め，その各行にバイアスを足し，活性化関数を施す
        Tensor weightedSum = input.matrixMultiply(this.weight.transpose());
        Tensor shifted = weightedSum.add(this.bias.broadcastTo(weightedSum.shape()));
        return this.activationFunction.apply(shifted);
    }
}
