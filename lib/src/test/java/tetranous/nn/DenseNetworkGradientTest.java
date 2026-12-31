package tetranous.nn;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [DenseNetwork]の各層のパラメータについての勾配のテスト．}  
class DenseNetworkGradientTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 各層の重みとバイアスについての平均二乗誤差の勾配は，中央差分で求めた値と1e-4の誤差で一致する．}  
    @Test
    void meanSquaredErrorGradientMatchesCentralDifferences() {
        DenseNetworkGradientTest.assertMatchesCentralDifferences(
                DenseNetworkGradientTest.singleOutputParameters(), DenseNetworkGradientTest::meanSquaredError);
    }

    /// {@summary 出力層にsoftmaxを使うとき，各層の重みとバイアスについての交差エントロピーの勾配は，中央差分で求めた値と1e-4の誤差で一致する．}  
    @Test
    void crossEntropyGradientMatchesCentralDifferences() {
        DenseNetworkGradientTest.assertMatchesCentralDifferences(
                DenseNetworkGradientTest.threeClassParameters(), DenseNetworkGradientTest::crossEntropy);
    }

    /// {@summary 初期化した重みとバイアスは，順伝播に使う独立変数である．}  
    @Test
    void initializesIndependentVariables() {
        DenseNetwork network = new DenseNetwork(2, new DenseLayer(1, ActivationFunction.IDENTITY));
        Tensor output = network.forward(TestTensors.matrix(new float[][] {{3, -1}}));
        List<Tensor> gradients = output.mean().backward(network.getParameters());
        TestTensors.assertTensor(new int[] {1, 2}, new float[] {3, -1}, gradients.get(0));
        TestTensors.assertTensor(new int[] {1}, new float[] {1}, gradients.get(1));
    }

    /// {@summary 定数で指定したパラメータを設定し直すと，値を変えずに学習を始められる．}  
    @Test
    void startsTrainingFromConstants() {
        Tensor weight = TestTensors.matrix(new float[][] {{2}});
        Tensor bias = TestTensors.vector(1);
        DenseNetwork network = new DenseNetwork(new DenseLayer(weight, bias, ActivationFunction.IDENTITY));
        Assertions.assertSame(weight, network.getParameters().get(0));
        Assertions.assertSame(bias, network.getParameters().get(1));

        // 最初の順伝播の前に独立変数にする
        network.setParameters(network.getParameters());
        Tensor output = network.forward(TestTensors.matrix(new float[][] {{3}}));
        TestTensors.assertTensor(new int[] {1, 1}, new float[] {7}, output);
        List<Tensor> gradients = output.mean().backward(network.getParameters());
        TestTensors.assertTensor(new int[] {1, 1}, new float[] {3}, gradients.get(0));
        TestTensors.assertTensor(new int[] {1}, new float[] {1}, gradients.get(1));
    }

    /// {@summary 更新後は各層の勾配が手計算と一致し，更新前の独立変数の勾配は0になる．}  
    @Test
    void replacesEachParameterWithANewIndependentVariable() {
        DenseNetwork network = new DenseNetwork(1,
                new DenseLayer(1, ActivationFunction.RELU), new DenseLayer(1, ActivationFunction.IDENTITY));
        List<Tensor> previous = network.getParameters();
        Tensor weight = TestTensors.matrix(new float[][] {{2}}).withGradient();
        Tensor bias = TestTensors.vector(1).withGradient();
        network.setParameters(List.of(weight, bias, TestTensors.matrix(new float[][] {{2}}), TestTensors.vector(1)));

        // 入力3に対する各層の出力は7と15で，出力についての勾配は4と2になる
        Tensor output = network.forward(TestTensors.matrix(new float[][] {{3}}));
        Tensor loss = LossFunction.MEAN_SQUARED_ERROR.apply(output, TestTensors.matrix(new float[][] {{14}}));
        List<Tensor> gradients = loss.backward(network.getParameters());
        TestTensors.assertTensor(new int[] {1, 1}, new float[] {3 * 4}, gradients.get(0));
        TestTensors.assertTensor(new int[] {1}, new float[] {4}, gradients.get(1));
        TestTensors.assertTensor(new int[] {1, 1}, new float[] {7 * 2}, gradients.get(2));
        TestTensors.assertTensor(new int[] {1}, new float[] {2}, gradients.get(3));

        // 更新前の独立変数にも，更新時に渡した独立変数にも勾配を伝えない
        List<Tensor> unused = new ArrayList<>(previous);
        unused.add(weight);
        unused.add(bias);
        for (Tensor gradient : loss.backward(unused)) {
            Assertions.assertArrayEquals(new float[] {0}, gradient.toArray());
        }

        // 更新後も隠れ層にReLUを施す
        TestTensors.assertTensor(new int[] {1, 1}, new float[] {1},
                network.forward(TestTensors.matrix(new float[][] {{-1}})));
    }

    /// {@summary 勾配降下法で2回更新すると，更新のたびにミニバッチの平均二乗誤差が減る．}  
    @Test
    void reducesMeanSquaredErrorAfterEachUpdate() {
        DenseNetworkGradientTest.assertReducesLossAfterEachUpdate(
                DenseNetworkGradientTest.singleOutputParameters(), DenseNetworkGradientTest::meanSquaredError);
    }

    /// {@summary 出力層にsoftmaxを使うとき，勾配降下法で2回更新すると，更新のたびにミニバッチの交差エントロピーが減る．}  
    @Test
    void reducesCrossEntropyAfterEachUpdate() {
        DenseNetworkGradientTest.assertReducesLossAfterEachUpdate(
                DenseNetworkGradientTest.threeClassParameters(), DenseNetworkGradientTest::crossEntropy);
    }

    /// {@summary 各パラメータについての損失の勾配が，中央差分で求めた値と1e-4の誤差で一致することを確かめる．}  
    ///
    /// @param parameters パラメータの値  
    /// @param lossFunction パラメータから損失を求める関数  
    private static void assertMatchesCentralDifferences(
            List<Tensor> parameters, Function<List<Tensor>, Tensor> lossFunction) {
        List<Tensor> independentVariables = parameters.stream().map(Tensor::withGradient).toList();
        Tensor loss = lossFunction.apply(independentVariables);
        List<Tensor> gradients = loss.backward(independentVariables);

        // パラメータごとに形状を確かめ，各要素を1つずつ変えて求めた中央差分と比べる
        float step = 0.005f;
        for (int i = 0; i < parameters.size(); i++) {
            Assertions.assertArrayEquals(parameters.get(i).shape(), gradients.get(i).shape());
            float[] gradient = gradients.get(i).toArray();
            for (int j = 0; j < gradient.length; j++) {
                float upper = lossFunction.apply(DenseNetworkGradientTest.shifted(parameters, i, j, step)).get();
                float lower = lossFunction.apply(DenseNetworkGradientTest.shifted(parameters, i, j, -step)).get();
                Assertions.assertEquals((upper - lower) / (2 * step), gradient[j], 1e-4f,
                        "パラメータ" + i + "の要素" + j);
            }
        }
    }

    /// {@summary 勾配降下法で2回更新し，更新のたびに損失が減ることを確かめる．}  
    ///
    /// @param initialParameters パラメータの初期値  
    /// @param lossFunction パラメータから損失を求める関数  
    private static void assertReducesLossAfterEachUpdate(
            List<Tensor> initialParameters, Function<List<Tensor>, Tensor> lossFunction) {
        Optimizer optimizer = new GradientDescent(0.5f);
        List<Tensor> parameters = initialParameters;

        // 更新のたびに，新しい独立変数で順伝播と逆伝播を行う
        for (int i = 0; i < 2; i++) {
            List<Tensor> independentVariables = parameters.stream().map(Tensor::withGradient).toList();
            Tensor loss = lossFunction.apply(independentVariables);
            List<Tensor> gradients = loss.backward(independentVariables);

            // 更新後のパラメータで損失を求め直し，更新前と比べる
            parameters = optimizer.update(parameters, gradients);
            Assertions.assertTrue(lossFunction.apply(parameters).get() < loss.get());
        }
    }

    /// {@summary 出力層のノードが1つの多層パーセプトロンの，パラメータの初期値を作る．}  
    ///
    /// @return 隠れ層の重みとバイアス，出力層の重みとバイアスの順に並べた初期値  
    private static List<Tensor> singleOutputParameters() {
        return List.of(
                TestTensors.matrix(new float[][] {{0.5f, -0.25f}, {-0.5f, 0.75f}}),
                TestTensors.vector(0.25f, -0.5f),
                TestTensors.matrix(new float[][] {{0.75f, -0.25f}}),
                TestTensors.vector(0.25f));
    }

    /// {@summary 3クラスの分類をする多層パーセプトロンの，パラメータの初期値を作る．}  
    ///
    /// @return 隠れ層の重みとバイアス，出力層の重みとバイアスの順に並べた初期値  
    private static List<Tensor> threeClassParameters() {
        return List.of(
                TestTensors.matrix(new float[][] {{0.5f, -0.25f}, {-0.5f, 0.75f}}),
                TestTensors.vector(0.25f, -0.5f),
                TestTensors.matrix(new float[][] {{0.75f, -0.25f}, {-0.5f, 0.5f}, {0.25f, 1}}),
                TestTensors.vector(0.25f, 0, -0.25f));
    }

    /// {@summary 出力層にシグモイド関数を使い，ミニバッチの平均二乗誤差を求める．}  
    ///
    /// @param parameters [#singleOutputParameters()]と同じ順に並べたパラメータ  
    /// @return 平均二乗誤差  
    private static Tensor meanSquaredError(List<Tensor> parameters) {
        Tensor target = TestTensors.matrix(new float[][] {{1}, {0}, {0}});
        return LossFunction.MEAN_SQUARED_ERROR.apply(
                DenseNetworkGradientTest.output(parameters, ActivationFunction.SIGMOID), target);
    }

    /// {@summary 出力層にsoftmaxを使い，ミニバッチの交差エントロピーを求める．}  
    ///
    /// @param parameters [#threeClassParameters()]と同じ順に並べたパラメータ  
    /// @return 交差エントロピー  
    private static Tensor crossEntropy(List<Tensor> parameters) {
        Tensor target = TestTensors.matrix(new float[][] {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}});
        return LossFunction.CROSS_ENTROPY.apply(
                DenseNetworkGradientTest.output(parameters, ActivationFunction.SOFTMAX), target);
    }

    /// {@summary 隠れ層にtanhを使う多層パーセプトロンで，3件のデータのミニバッチの出力を求める．}  
    ///
    /// @param parameters 隠れ層の重みとバイアス，出力層の重みとバイアスの順に並べたパラメータ  
    /// @param outputFunction 出力層の活性化関数  
    /// @return ミニバッチの出力  
    private static Tensor output(List<Tensor> parameters, ActivationFunction outputFunction) {
        DenseNetwork network = new DenseNetwork(
                new DenseLayer(parameters.get(0), parameters.get(1), ActivationFunction.TANH),
                new DenseLayer(parameters.get(2), parameters.get(3), outputFunction));
        return network.forward(TestTensors.matrix(new float[][] {{1, 2}, {-1, 0}, {0.5f, -1}}));
    }

    /// {@summary パラメータの1要素だけを変えた一覧を作る．}  
    ///
    /// @param parameters 元のパラメータの一覧  
    /// @param index 変えるパラメータの添字  
    /// @param element 変える要素の行優先の順での添字  
    /// @param shift 要素に足す値  
    /// @return 1要素だけを変えたパラメータの一覧  
    private static List<Tensor> shifted(List<Tensor> parameters, int index, int element, float shift) {
        Tensor parameter = parameters.get(index);
        float[] values = parameter.toArray();
        values[element] += shift;
        List<Tensor> result = new ArrayList<>(parameters);
        result.set(index, Tensor.of(parameter.shape(), values));
        return result;
    }
}
