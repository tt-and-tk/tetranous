package tetranous.apps.xor;

import java.util.List;
import java.util.Locale;
import tetranous.nn.ActivationFunction;
import tetranous.nn.DenseLayer;
import tetranous.nn.DenseNetwork;
import tetranous.nn.GradientDescent;
import tetranous.nn.LossFunction;
import tetranous.nn.Optimizer;
import tetranous.random.RandomSource;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary 多層パーセプトロンで排他的論理和(XOR)を学習するプログラム．}  
public final class XorTraining {

    /// {@summary パラメータを更新する回数．}  
    private static final int EPOCHS = 100;

    /// {@summary インスタンスの生成を防ぐ．}  
    private XorTraining() {}

    /// {@summary XORを学習し，損失の推移と学習後の予測値を表示する．}  
    ///
    /// @param args コマンドライン引数．使わない  
    public static void main(String[] args) {
        Tensor.setDevice(Device.CPU);

        // 4通りの入力を1つのミニバッチにまとめる
        Tensor inputs = Tensor.of(new int[] {4, 2}, new float[] {0, 0, 0, 1, 1, 0, 1, 1});
        Tensor targets = Tensor.of(new int[] {4, 1}, new float[] {0, 1, 1, 0});

        // 学習後の予測値を正解と並べて表示する
        Tensor predictions = XorTraining.train(XorTraining.createModel(), inputs, targets);
        System.out.println("入力    正解  予測値");
        for (int i = 0; i < 4; i++) {
            System.out.printf(Locale.ROOT, "(%.0f, %.0f)  %.0f     %.6f%n",
                    inputs.get(i, 0), inputs.get(i, 1), targets.get(i, 0), predictions.get(i, 0));
        }
    }

    /// {@summary 乱数のシード値を固定して多層パーセプトロンを作る．}  
    ///
    /// @return 隠れ層に4つのノードを持つ多層パーセプトロン  
    static DenseNetwork createModel() {
        // 同じ初期値で学習を始める
        RandomSource.setSeed(42);
        return new DenseNetwork(2,
                new DenseLayer(4, ActivationFunction.TANH),
                new DenseLayer(1, ActivationFunction.IDENTITY));
    }

    /// {@summary 4件のデータを使ってXORを学習し，更新回数と平均二乗誤差を表示する．}  
    ///
    /// @param model 学習する多層パーセプトロン  
    /// @param inputs 形状`(4, 2)`のXORの入力  
    /// @param targets 入力と同じ順に正解を並べた形状`(4, 1)`のテンソル  
    /// @return 学習後の予測値  
    static Tensor train(DenseNetwork model, Tensor inputs, Tensor targets) {
        LossFunction lossFunction = LossFunction.MEAN_SQUARED_ERROR;
        Optimizer optimizer = new GradientDescent(0.25f);

        // 4件の平均二乗誤差から各パラメータの勾配を求め，まとめて更新する
        for (int epoch = 0; epoch < XorTraining.EPOCHS; epoch++) {
            Tensor output = model.forward(inputs);
            Tensor loss = lossFunction.apply(output, targets);

            // 最初の更新前と10回更新するごとに損失を表示する
            if (epoch % 10 == 0) {
                XorTraining.printLoss(epoch, loss);
            }

            // 逆伝播で求めた勾配を使ってパラメータを置き換える
            List<Tensor> parameters = model.getParameters();
            List<Tensor> gradients = loss.backward(parameters);
            model.setParameters(optimizer.update(parameters, gradients));
        }

        // 最後の更新を反映した予測値と損失を求める
        Tensor predictions = model.forward(inputs);
        XorTraining.printLoss(XorTraining.EPOCHS, lossFunction.apply(predictions, targets));
        return predictions.detach();
    }

    /// {@summary 更新回数と平均二乗誤差を表示する．}  
    ///
    /// @param epoch 更新回数  
    /// @param loss 平均二乗誤差  
    private static void printLoss(int epoch, Tensor loss) {
        System.out.printf(Locale.ROOT, "更新回数 %5d  損失 %.6f%n", epoch, loss.get());
    }
}
