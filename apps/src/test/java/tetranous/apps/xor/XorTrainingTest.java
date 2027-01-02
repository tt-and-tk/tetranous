package tetranous.apps.xor;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.nn.DenseNetwork;
import tetranous.nn.LossFunction;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [XorTraining]のテスト．}  
class XorTrainingTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 学習で平均二乗誤差が減り，4通りの入力すべてでXORの値が正しく求まる．}  
    @Test
    void learnsXor() {
        // 初期値での損失と学習後の損失を比べる
        Tensor inputs = Tensor.of(new int[] {4, 2}, new float[] {0, 0, 0, 1, 1, 0, 1, 1});
        Tensor targets = Tensor.of(new int[] {4, 1}, new float[] {0, 1, 1, 0});
        DenseNetwork model = XorTraining.createModel();
        LossFunction loss = LossFunction.MEAN_SQUARED_ERROR;
        float initial = loss.apply(model.forward(inputs), targets).get();
        Tensor predictions = XorTraining.train(model, inputs, targets);
        Assertions.assertTrue(loss.apply(predictions, targets).get() < initial);

        // 最後の更新を反映した予測値が0.5以上なら1と判定する
        Assertions.assertArrayEquals(model.forward(inputs).toArray(), predictions.toArray());
        for (int i = 0; i < 4; i++) {
            Assertions.assertEquals(targets.get(i, 0), predictions.get(i, 0) >= 0.5f ? 1f : 0f);
        }
    }
}
