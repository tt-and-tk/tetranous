package tetranous.apps.mnist;

import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.nn.DenseNetwork;
import tetranous.nn.LossFunction;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [MnistTraining]のテスト．}  
///
/// 配布元とは通信せず，このクラスが作る小さなデータで学習する．  
class MnistTrainingTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 学習で損失が減り，見分けやすい画像ではすべての数字を正しく予測する．}  
    @Test
    void learnsDigits() {
        MnistDataset dataset = MnistTrainingTest.createDataset();
        DenseNetwork model = MnistTraining.createModel();
        LossFunction loss = LossFunction.CROSS_ENTROPY;

        // 初期値での損失と学習後の損失を比べる
        float initial = loss.apply(model.forward(dataset.inputs()), dataset.targets()).get();
        MnistTraining.train(model, dataset, dataset);
        Tensor predictions = model.forward(dataset.inputs());
        Assertions.assertTrue(loss.apply(predictions, dataset.targets()).get() < initial);
        Assertions.assertEquals(1, MnistTraining.accuracy(predictions, dataset.targets()));
    }

    /// {@summary 同じデータで2回学習すると，学習後のパラメータが一致する．}  
    @Test
    void reproducesTraining() {
        MnistDataset dataset = MnistTrainingTest.createDataset();
        DenseNetwork first = MnistTraining.createModel();
        MnistTraining.train(first, dataset, dataset);
        DenseNetwork second = MnistTraining.createModel();
        MnistTraining.train(second, dataset, dataset);

        // 各層の重みとバイアスを順に比べる
        List<Tensor> firstParameters = first.getParameters();
        List<Tensor> secondParameters = second.getParameters();
        Assertions.assertEquals(firstParameters.size(), secondParameters.size());
        for (int i = 0; i < firstParameters.size(); i++) {
            Assertions.assertArrayEquals(firstParameters.get(i).toArray(), secondParameters.get(i).toArray());
        }
    }

    /// {@summary 正解率は，出力が最大のクラスが正解の数字と一致したデータの割合である．}  
    @Test
    void calculatesAccuracy() {
        // 4件の正解は順に0・1・2・9で，3件目だけは予測した数字が3になる
        Tensor predictions = Tensor.of(new int[] {4, 10}, new float[] {
                0.4f, 0.3f, 0.3f, 0, 0, 0, 0, 0, 0, 0,
                0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0.4f, 0.6f, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0.1f, 0.2f, 0.7f});
        Tensor targets = Tensor.of(new int[] {4, 10}, new float[] {
                1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 1});
        Assertions.assertEquals(0.75, MnistTraining.accuracy(predictions, targets));
    }

    /// {@summary 数字ごとに違う範囲の画素だけが1の画像を持つデータを作る．}  
    ///
    /// 正解の数字は0から9までを順に繰り返す．件数はバッチサイズで割り切れない．  
    ///
    /// @return 150件のデータ  
    private static MnistDataset createDataset() {
        int dataCount = 150;
        float[] inputs = new float[dataCount * 784];
        float[] targets = new float[dataCount * 10];
        for (int i = 0; i < dataCount; i++) {
            int digit = i % 10;
            targets[i * 10 + digit] = 1;

            // 数字ごとに78個ずつずらした範囲の画素を1にする
            for (int j = 0; j < 78; j++) {
                inputs[i * 784 + digit * 78 + j] = 1;
            }
        }

        return new MnistDataset(
                Tensor.of(new int[] {dataCount, 784}, inputs),
                Tensor.of(new int[] {dataCount, 10}, targets));
    }
}
