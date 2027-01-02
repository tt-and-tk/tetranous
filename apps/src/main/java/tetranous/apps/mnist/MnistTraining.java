package tetranous.apps.mnist;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import tetranous.nn.ActivationFunction;
import tetranous.nn.DenseLayer;
import tetranous.nn.DenseNetwork;
import tetranous.nn.GradientDescent;
import tetranous.nn.LossFunction;
import tetranous.nn.Optimizer;
import tetranous.nn.WeightInitializer;
import tetranous.random.RandomSource;
import tetranous.tensor.Device;
import tetranous.tensor.Tensor;

/// {@summary 多層パーセプトロンでMNISTの手書き数字の分類を学習するプログラム．}  
///
/// エポック・ミニバッチ・正解率の意味と，学習の進め方の理由は，`docs/practices/model-training.md`を参照．  
public final class MnistTraining {

    /// {@summary エポック数．}  
    private static final int EPOCHS = 10;

    /// {@summary バッチサイズ．}  
    private static final int BATCH_SIZE = 100;

    /// {@summary インスタンスの生成を防ぐ．}  
    private MnistTraining() {}

    /// {@summary MNISTを学習し，損失と正解率の推移を表示する．}  
    ///
    /// データのファイルの保存先と取得の条件は[MnistDataset]を参照．  
    ///
    /// @param args コマンドライン引数．使わない  
    /// @throws IOException データのファイルを取得できなかった場合，データのファイルを読み書きできない場合  
    /// @throws InterruptedException データのファイルの取得中にスレッドが割り込まれた場合  
    public static void main(String[] args) throws IOException, InterruptedException {
        Tensor.setDevice(Device.CPU);
        MnistDataset training = MnistDataset.loadTraining();
        MnistDataset test = MnistDataset.loadTest();
        MnistTraining.train(MnistTraining.createModel(), training, test);
    }

    /// {@summary 乱数のシード値を固定して多層パーセプトロンを作る．}  
    ///
    /// 続けて[#train(DenseNetwork, MnistDataset, MnistDataset)]を呼ぶと，訓練データの並べ替えにも同じ乱数列の続きが使われる．  
    ///
    /// @return 隠れ層に128個のノードを持つ多層パーセプトロン  
    static DenseNetwork createModel() {
        // 同じ初期値と同じ並べ替えで学習できるようにする
        RandomSource.setSeed(42);
        return new DenseNetwork(784,
                new DenseLayer(128, ActivationFunction.RELU, WeightInitializer.HE_UNIFORM),
                new DenseLayer(10, ActivationFunction.SOFTMAX, WeightInitializer.XAVIER_UNIFORM));
    }

    /// {@summary 訓練データで学習し，損失と正解率の推移を表示する．}  
    ///
    /// 学習を始める前に，テストデータの損失と正解率を表示する．エポックを終えるごとに，訓練データの損失と，テストデータの損失と正解率を表示する．  
    ///
    /// 訓練データの損失は，そのエポックの各ミニバッチで更新の直前に求めた損失を，データの件数で重み付けした平均である．  
    ///
    /// @param model 学習する多層パーセプトロン  
    /// @param training 1件以上の訓練データ  
    /// @param test 1件以上のテストデータ  
    static void train(DenseNetwork model, MnistDataset training, MnistDataset test) {
        LossFunction lossFunction = LossFunction.CROSS_ENTROPY;
        Optimizer optimizer = new GradientDescent(0.5f);
        int dataCount = training.inputs().shape()[0];
        System.out.println("学習前       " + MnistTraining.evaluate(model, test, lossFunction));

        // エポックごとに訓練データの順を並べ替え，ミニバッチに分けて学習する
        for (int epoch = 1; epoch <= MnistTraining.EPOCHS; epoch++) {
            int[] order = RandomSource.permutation(dataCount);
            double lossSum = 0;
            for (MnistDataset batch : training.split(order, MnistTraining.BATCH_SIZE)) {
                // 更新前のパラメータでの損失を，件数を掛けて足す
                Tensor loss = lossFunction.apply(model.forward(batch.inputs()), batch.targets());
                lossSum += (double) loss.get() * batch.inputs().shape()[0];

                // 逆伝播で求めた勾配を使ってパラメータを置き換える
                List<Tensor> parameters = model.getParameters();
                List<Tensor> gradients = loss.backward(parameters);
                model.setParameters(optimizer.update(parameters, gradients));
            }

            System.out.printf(Locale.ROOT, "エポック %2d  訓練データの損失 %.6f  %s%n",
                    epoch, lossSum / dataCount, MnistTraining.evaluate(model, test, lossFunction));
        }
    }

    /// {@summary テストデータ全件の損失と正解率を求め，表示する文字列にする．}  
    ///
    /// @param model 評価する多層パーセプトロン  
    /// @param test 1件以上のテストデータ  
    /// @param lossFunction 損失関数  
    /// @return テストデータの損失と正解率を表す文字列  
    private static String evaluate(DenseNetwork model, MnistDataset test, LossFunction lossFunction) {
        // 1回の順伝播で求めた予測値を，損失と正解率の両方に使う
        Tensor predictions = model.forward(test.inputs());
        return String.format(Locale.ROOT, "テストデータの損失 %.6f  テストデータの正解率 %.2f%%",
                lossFunction.apply(predictions, test.targets()).get(),
                100 * MnistTraining.accuracy(predictions, test.targets()));
    }

    /// {@summary 正解率を求める．}  
    ///
    /// 予測した数字は，出力が最大のクラスとする．最大の出力が複数あれば，そのうち最も小さい数字とする．  
    ///
    /// @param predictions 予測値．形状は`(n, 10)`で，`n`は1以上  
    /// @param targets 正解の数字を表すone-hotベクトルを，`predictions`と同じ順に並べた形状`(n, 10)`のテンソル  
    /// @return 予測した数字が正解の数字と一致したデータの割合．0以上1以下  
    static double accuracy(Tensor predictions, Tensor targets) {
        int[] predictedDigits = predictions.detach().argmax(1);
        int[] correctDigits = targets.argmax(1);

        // 予測した数字が正解の数字と一致した件数を数える
        int correctCount = 0;
        for (int i = 0; i < correctDigits.length; i++) {
            if (predictedDigits[i] == correctDigits[i]) {
                correctCount++;
            }
        }

        return (double) correctCount / correctDigits.length;
    }
}
