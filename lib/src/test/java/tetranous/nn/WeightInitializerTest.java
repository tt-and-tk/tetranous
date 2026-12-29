package tetranous.nn;

import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary [WeightInitializer]のテスト．}  
class WeightInitializerTest {

    /// {@summary このクラスのテストの前に，デバイスをCPUに設定する．}  
    @BeforeAll
    static void setDevice() {
        Tensor.setDevice(Device.CPU);
    }

    /// {@summary 初期化方法ごとの範囲で一様分布から取った重みを定数として返す．}  
    @Test
    void samplesUniformWeights() {
        // 入力の数を3，ノードの数を5とし，同じ乱数列で作った重みと比べる
        Tensor.setSeed(42);
        Tensor xavier = WeightInitializer.XAVIER_UNIFORM.sample(3, 5);
        Tensor he = WeightInitializer.HE_UNIFORM.sample(3, 5);
        Tensor.setSeed(42);
        int[] shape = {5, 3};
        TestTensors.assertTensor(shape, Tensor.uniform(shape, (float) Math.sqrt(6.0 / 8)).toArray(), xavier);
        TestTensors.assertTensor(shape, Tensor.uniform(shape, (float) Math.sqrt(6.0 / 3)).toArray(), he);

        // 重みは独立変数として逆伝播に指定できない
        Assertions.assertThrows(IllegalArgumentException.class, () -> xavier.sum().backward(List.of(xavier)));
        Assertions.assertThrows(IllegalArgumentException.class, () -> he.sum().backward(List.of(he)));
    }

    /// {@summary 要素の数が0なら，乱数を使わずに指定した形状の重みを返す．}  
    @Test
    void emptyWeightsDoNotConsumeRandomNumbers() {
        for (WeightInitializer initializer : WeightInitializer.values()) {
            Tensor.setSeed(42);
            Tensor expected = initializer.sample(3, 2);

            // 同じシード値で空の重みを作った後，次の重みが変わらないことを確かめる
            Tensor.setSeed(42);
            TestTensors.assertTensor(new int[] {2, 0}, new float[0], initializer.sample(0, 2));
            TestTensors.assertTensor(new int[] {0, 3}, new float[0], initializer.sample(3, 0));
            TestTensors.assertTensor(new int[] {0, 0}, new float[0], initializer.sample(0, 0));
            TestTensors.assertTensor(expected.shape(), expected.toArray(), initializer.sample(3, 2));
        }
    }

    /// {@summary 各次元の長さが負か，要素の数が`int`の範囲を超えれば，[IllegalArgumentException]を投げる．}  
    @Test
    void rejectsInvalidShape() {
        for (WeightInitializer initializer : WeightInitializer.values()) {
            Assertions.assertThrows(IllegalArgumentException.class, () -> initializer.sample(-1, 0));
            Assertions.assertThrows(IllegalArgumentException.class, () -> initializer.sample(0, -1));
            Assertions.assertThrows(IllegalArgumentException.class, () -> initializer.sample(1 << 16, 1 << 16));
        }
    }
}
