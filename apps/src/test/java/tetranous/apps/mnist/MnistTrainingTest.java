package tetranous.apps.mnist;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.stream.IntStream;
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
        MnistDataset dataset = MnistTrainingTest.createDataset(150, 0);
        DenseNetwork model = MnistTraining.createModel();
        LossFunction loss = LossFunction.CROSS_ENTROPY;

        // 初期値での損失と学習後の損失を比べる
        float initial = loss.apply(model.forward(dataset.inputs()), dataset.targets()).get();
        MnistTraining.train(model, dataset, dataset);
        Tensor predictions = model.forward(dataset.inputs());
        Assertions.assertTrue(loss.apply(predictions, dataset.targets()).get() < initial);
        Assertions.assertEquals(1, MnistTraining.accuracy(predictions, dataset.targets()));
    }

    /// {@summary 学習前と各エポックの後に，その時点のモデルをテストデータで評価した値を表示する．同じデータで2回学習すると，表示と学習後のパラメータが一致する．}  
    @Test
    void reproducesTraining() {
        MnistDataset training = MnistTrainingTest.createDataset(150, 0);
        MnistDataset test = MnistTrainingTest.createDataset(20, 1);
        DenseNetwork first = MnistTraining.createModel();
        String initialEvaluation = MnistTrainingTest.evaluation(first, test);
        List<String> lines = MnistTrainingTest.trainAndReadOutput(first, training, test);

        // 学習前の1行の後に，エポックの順に10行が並ぶ
        Assertions.assertEquals(11, lines.size());
        Assertions.assertTrue(lines.get(0).startsWith("学習前"));
        for (int epoch = 1; epoch <= 10; epoch++) {
            Assertions.assertTrue(lines.get(epoch).startsWith(
                    String.format(Locale.ROOT, "エポック %2d  訓練データの損失 ", epoch)));
        }

        // 最初の行は学習前のモデル，最後の行は学習後のモデルの評価である
        Assertions.assertTrue(lines.get(0).endsWith(initialEvaluation));
        Assertions.assertTrue(lines.get(10).endsWith(MnistTrainingTest.evaluation(first, test)));

        // 同じ初期状態からもう一度学習する
        DenseNetwork second = MnistTraining.createModel();
        Assertions.assertEquals(lines, MnistTrainingTest.trainAndReadOutput(second, training, test));

        // 各層の重みとバイアスを順に比べる
        List<Tensor> firstParameters = first.getParameters();
        List<Tensor> secondParameters = second.getParameters();
        Assertions.assertEquals(firstParameters.size(), secondParameters.size());
        for (int i = 0; i < firstParameters.size(); i++) {
            Assertions.assertArrayEquals(firstParameters.get(i).toArray(), secondParameters.get(i).toArray());
        }
    }

    /// {@summary 1エポックの損失は，件数の違うミニバッチの損失を件数で重み付けした平均である．}  
    @Test
    void averagesLossByDataCount() {
        // 正解の数字の偏りによってミニバッチごとの損失が違うように，10件と2件に分ける
        MnistDataset dataset = MnistTrainingTest.createDataset(12, 0);
        List<MnistDataset> batches = dataset.split(IntStream.range(0, 12).toArray(), 10);
        DenseNetwork model = MnistTraining.createModel();
        LossFunction loss = LossFunction.CROSS_ENTROPY;
        float expected = loss.apply(model.forward(dataset.inputs()), dataset.targets()).get();

        // パラメータを変えない最適化手法を使うと，全件の損失とほぼ等しくなる
        double actual = MnistTraining.trainEpoch(model, batches, loss, (parameters, gradients) -> parameters);
        Assertions.assertEquals(expected, actual, 1e-5);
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

    /// {@summary 学習し，標準出力に表示された行を返す．}  
    ///
    /// @param model 学習する多層パーセプトロン  
    /// @param training 訓練データ  
    /// @param test テストデータ  
    /// @return 表示された順に並べた行  
    private static List<String> trainAndReadOutput(DenseNetwork model, MnistDataset training, MnistDataset test) {
        // 学習の間だけ，標準出力の内容を受け取る
        PrintStream standardOutput = System.out;
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        try (PrintStream stream = new PrintStream(output, true, StandardCharsets.UTF_8)) {
            System.setOut(stream);
            MnistTraining.train(model, training, test);
        } finally {
            System.setOut(standardOutput);
        }

        return output.toString(StandardCharsets.UTF_8).lines().toList();
    }

    /// {@summary モデルをテストデータで評価し，表示に含まれるはずの文字列にする．}  
    ///
    /// @param model 評価する多層パーセプトロン  
    /// @param test テストデータ  
    /// @return テストデータの損失と正解率を表す文字列  
    private static String evaluation(DenseNetwork model, MnistDataset test) {
        Tensor predictions = model.forward(test.inputs());
        return String.format(Locale.ROOT, "テストデータの損失 %.6f  テストデータの正解率 %.2f%%",
                LossFunction.CROSS_ENTROPY.apply(predictions, test.targets()).get(),
                100 * MnistTraining.accuracy(predictions, test.targets()));
    }

    /// {@summary 数字ごとに違う範囲の画素だけが1の画像を持つデータを作る．}  
    ///
    /// 正解の数字は0から9までを順に繰り返す．`shift`の違うデータでは，同じ画像に対する正解の数字が違う．  
    ///
    /// @param dataCount 件数  
    /// @param shift 画素を1にする範囲を，正解の数字よりいくつ後の数字の範囲にするか(0以上)．9の次は0とする  
    /// @return 作ったデータ  
    private static MnistDataset createDataset(int dataCount, int shift) {
        float[] inputs = new float[dataCount * 784];
        float[] targets = new float[dataCount * 10];
        for (int i = 0; i < dataCount; i++) {
            int digit = i % 10;
            targets[i * 10 + digit] = 1;

            // 数字ごとに78個ずつずらした範囲の画素を1にする
            int start = (digit + shift) % 10 * 78;
            for (int j = 0; j < 78; j++) {
                inputs[i * 784 + start + j] = 1;
            }
        }

        return new MnistDataset(
                Tensor.of(new int[] {dataCount, 784}, inputs),
                Tensor.of(new int[] {dataCount, 10}, targets));
    }
}
