package tetranous.apps.mnist;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.GZIPInputStream;
import tetranous.tensor.Tensor;

/// {@summary 手書き数字の画像のデータセットMNISTのデータ．}  
///
/// 訓練データは6万件，テストデータは1万件である．2つの使い分けは`docs/practices/model-training.md`の「学習に使わないデータを分けておく」の節を参照．  
///
/// 件数を`n`とする．`inputs`と`targets`の同じ行は同じ画像についての値である．読み込んだデータの行は配布元のファイルの順に並ぶ．  
///
/// 学習に使うミニバッチもこの型で表す．データを複数のミニバッチに分けるには[#split(int\[\], int)]を使う．  
///
/// 読み込むときに必要なファイルが保存先のディレクトリに無ければ，無いファイルだけを配布元から取得して保存する．必要なファイルがすべてあれば通信しない．  
///
/// [#loadTraining()]と[#loadTest()]の保存先は作業ディレクトリの下の`data/cache/mnist/`である．この2つのメソッドは作業ディレクトリをリポジトリの最上位にして使う．  
///
/// @param inputs 入力．形状は`(n, 784)`．1行が1枚の画像で，28行28列の画素を上の行から順に，各行では左から順に並べる．要素は画素の明るさ(0〜255の整数)を255で割った0以上1以下の値  
/// @param targets 目的変数の値．形状は`(n, 10)`．1行が1枚の画像の正解の数字を表すone-hotベクトルで，正解の数字を添字とする要素だけが1である．one-hotベクトルは`docs/concepts/neural-network/loss-function.md`を参照  
record MnistDataset(Tensor inputs, Tensor targets) {

    /// {@summary データのファイルを保存するディレクトリ．作業ディレクトリからの相対パスで表す．}  
    private static final Path DIRECTORY = Path.of("data", "cache", "mnist");

    /// {@summary 配布元のURI．試す順に並べる．}  
    private static final List<URI> SOURCES = List.of(
            URI.create("https://storage.googleapis.com/cvdf-datasets/mnist/"),
            URI.create("https://ossci-datasets.s3.amazonaws.com/mnist/"));

    /// {@summary 配布元への接続の制限時間．}  
    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(10);

    /// {@summary 要求を送ってから応答が始まるまでの制限時間．}  
    private static final Duration RESPONSE_TIMEOUT = Duration.ofSeconds(30);

    /// {@summary 画像のファイルで画素より前にあるバイトの数．}  
    private static final int IMAGE_HEADER_LENGTH = 16;

    /// {@summary 正解の数字のファイルで正解の数字より前にあるバイトの数．}  
    private static final int LABEL_HEADER_LENGTH = 8;

    /// {@summary 1枚の画像の画素の数．}  
    private static final int PIXEL_COUNT = 28 * 28;

    /// {@summary クラスの数．0から9までの数字がそれぞれ1つのクラスである．}  
    private static final int CLASS_COUNT = 10;

    /// {@summary 訓練データを読み込む．}  
    ///
    /// @return 6万件の訓練データ  
    /// @throws IOException すべての配布元からファイルを取得できなかった場合，ファイルを読み書きできない場合，ファイルの内容をgzipとして展開できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    /// @throws IllegalArgumentException 画像と正解の数字の件数が違う場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([Tensor#setDevice(tetranous.tensor.Device)]を参照)  
    static MnistDataset loadTraining() throws IOException, InterruptedException {
        return MnistDataset.load(MnistDataset.DIRECTORY, MnistDataset.SOURCES,
                "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz");
    }

    /// {@summary テストデータを読み込む．}  
    ///
    /// @return 1万件のテストデータ  
    /// @throws IOException すべての配布元からファイルを取得できなかった場合，ファイルを読み書きできない場合，ファイルの内容をgzipとして展開できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    /// @throws IllegalArgumentException 画像と正解の数字の件数が違う場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([Tensor#setDevice(tetranous.tensor.Device)]を参照)  
    static MnistDataset loadTest() throws IOException, InterruptedException {
        return MnistDataset.load(MnistDataset.DIRECTORY, MnistDataset.SOURCES,
                "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz");
    }

    /// {@summary 保存先・配布元・ファイル名を指定してデータを読み込む．}  
    ///
    /// @param directory ファイルを保存するディレクトリ．無ければファイルを取得するときに作られる  
    /// @param sources 配布元のURI．試す順に並べる．それぞれ`/`で終わること  
    /// @param imageFile 画像のファイル名．gzipで圧縮されたIDX形式のファイルであること  
    /// @param labelFile 正解の数字のファイル名．gzipで圧縮されたIDX形式のファイルであること  
    /// @return 読み込んだデータ  
    /// @throws IOException すべての配布元からファイルを取得できなかった場合，ファイルを読み書きできない場合，ファイルの内容をgzipとして展開できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    /// @throws IllegalArgumentException 画像と正解の数字の件数が違う場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([Tensor#setDevice(tetranous.tensor.Device)]を参照)  
    static MnistDataset load(Path directory, List<URI> sources, String imageFile, String labelFile)
            throws IOException, InterruptedException {
        byte[] images = MnistDataset.read(directory, sources, imageFile);
        byte[] labels = MnistDataset.read(directory, sources, labelFile);

        // 画素を符号なしのバイトとして読み，255で割る
        float[] inputs = new float[images.length - MnistDataset.IMAGE_HEADER_LENGTH];
        for (int i = 0; i < inputs.length; i++) {
            inputs[i] = (images[MnistDataset.IMAGE_HEADER_LENGTH + i] & 0xFF) / 255f;
        }

        // 正解の数字を添字とする要素だけを1にする
        int dataCount = labels.length - MnistDataset.LABEL_HEADER_LENGTH;
        float[] targets = new float[dataCount * MnistDataset.CLASS_COUNT];
        for (int i = 0; i < dataCount; i++) {
            int label = labels[MnistDataset.LABEL_HEADER_LENGTH + i] & 0xFF;
            targets[i * MnistDataset.CLASS_COUNT + label] = 1;
        }

        return new MnistDataset(
                Tensor.of(new int[] {dataCount, MnistDataset.PIXEL_COUNT}, inputs),
                Tensor.of(new int[] {dataCount, MnistDataset.CLASS_COUNT}, targets));
    }

    /// {@summary データを指定した順に並べ，先頭から同じ件数ずつのミニバッチに分ける．}  
    ///
    /// 件数がバッチサイズで割り切れない場合，最後のミニバッチは残りの件数になる．  
    ///
    /// @param order 並べる順に行の番号を入れた長さ`n`の配列．0以上`n`未満の整数が1回ずつ現れること  
    /// @param batchSize バッチサイズ(1以上)  
    /// @return 並べた順のミニバッチの一覧  
    /// @throws IllegalArgumentException `order`の長さが件数と違う場合，`batchSize`が1未満の場合  
    /// @throws IndexOutOfBoundsException `order`に0未満か`n`以上の番号がある場合  
    /// @throws IllegalStateException デバイスが設定されていない場合([Tensor#setDevice(tetranous.tensor.Device)]を参照)  
    List<MnistDataset> split(int[] order, int batchSize) {
        // 並べる順の長さが件数と違えば，例外を投げる
        int totalCount = this.inputs.shape()[0];
        if (order.length != totalCount) {
            throw new IllegalArgumentException("並べる順の長さ" + order.length + "が件数" + totalCount + "と違う");
        }

        // バッチサイズが1未満なら，例外を投げる
        if (batchSize < 1) {
            throw new IllegalArgumentException("バッチサイズ" + batchSize + "が1未満である");
        }

        // 配列の複製が1回で済むように，すべての要素を先に取り出す
        float[] allInputs = this.inputs.toArray();
        float[] allTargets = this.targets.toArray();

        // 先頭から順にバッチサイズの件数ずつ1つのミニバッチにまとめる．残りがバッチサイズより少なければ残りのすべてをまとめる
        List<MnistDataset> batches = new ArrayList<>();
        for (int start = 0; start < order.length; start += batchSize) {
            int dataCount = Math.min(batchSize, order.length - start);
            float[] batchInputs = new float[dataCount * MnistDataset.PIXEL_COUNT];
            float[] batchTargets = new float[dataCount * MnistDataset.CLASS_COUNT];

            // 指定された行の画素と正解をミニバッチの行に写す
            for (int i = 0; i < dataCount; i++) {
                int row = order[start + i];
                System.arraycopy(allInputs, row * MnistDataset.PIXEL_COUNT,
                        batchInputs, i * MnistDataset.PIXEL_COUNT, MnistDataset.PIXEL_COUNT);
                System.arraycopy(allTargets, row * MnistDataset.CLASS_COUNT,
                        batchTargets, i * MnistDataset.CLASS_COUNT, MnistDataset.CLASS_COUNT);
            }

            batches.add(new MnistDataset(
                    Tensor.of(new int[] {dataCount, MnistDataset.PIXEL_COUNT}, batchInputs),
                    Tensor.of(new int[] {dataCount, MnistDataset.CLASS_COUNT}, batchTargets)));
        }

        return batches;
    }

    /// {@summary ファイルを読み，gzipを展開した内容を返す．}  
    ///
    /// ファイルが無ければ配布元から取得して保存する．  
    ///
    /// @param directory ファイルを保存するディレクトリ  
    /// @param sources 配布元のURI．試す順に並べる．それぞれ`/`で終わること  
    /// @param fileName ファイル名  
    /// @return gzipを展開した内容  
    /// @throws IOException すべての配布元からファイルを取得できなかった場合，ファイルを読み書きできない場合，ファイルの内容をgzipとして展開できない場合  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    private static byte[] read(Path directory, List<URI> sources, String fileName)
            throws IOException, InterruptedException {
        Path file = directory.resolve(fileName);

        // ファイルが無ければ取得する
        if (Files.notExists(file)) {
            MnistDataset.download(file, sources);
        }

        // gzipを展開する
        try (InputStream compressed = Files.newInputStream(file);
                InputStream content = new GZIPInputStream(compressed)) {
            return content.readAllBytes();
        }
    }

    /// {@summary 配布元を順に試し，ファイルを取得して保存する．}  
    ///
    /// 保存先のディレクトリが無ければ作る．取得が途中で終わった場合，`file`は作られない．  
    ///
    /// @param file 保存するファイル．ファイル名は配布元のファイルと同じであること  
    /// @param sources 配布元のURI．試す順に並べる．それぞれ`/`で終わること  
    /// @throws IOException すべての配布元からファイルを取得できなかった場合，ファイルを書き込めない場合．取得できなかった場合は配布元ごとの原因を[Throwable#getSuppressed()]で得られる  
    /// @throws InterruptedException ファイルの取得中にスレッドが割り込まれた場合  
    private static void download(Path file, List<URI> sources) throws IOException, InterruptedException {
        String fileName = file.getFileName().toString();
        IOException failure = new IOException("どの配布元からも" + fileName + "を取得できなかった");

        // 途中までの内容が取得済みのファイルとして扱われないように，一時ファイルに書いてから正式な名前に移す
        Files.createDirectories(file.getParent());
        Path temporaryFile = Files.createTempFile(file.getParent(), fileName, ".tmp");
        try (HttpClient client = HttpClient.newBuilder().connectTimeout(MnistDataset.CONNECT_TIMEOUT).build()) {
            for (URI source : sources) {
                URI uri = source.resolve(fileName);
                HttpRequest request = HttpRequest.newBuilder(uri).timeout(MnistDataset.RESPONSE_TIMEOUT).build();

                // 前の配布元から受け取った内容を消してから，応答の本文を書き込む
                int statusCode;
                try {
                    statusCode = client.send(request, HttpResponse.BodyHandlers.ofFile(temporaryFile,
                            StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)).statusCode();
                } catch (IOException e) {
                    failure.addSuppressed(e);
                    continue;
                }

                // 取得できていれば正式な名前に移して終える
                if (statusCode == 200) {
                    Files.move(temporaryFile, file, StandardCopyOption.ATOMIC_MOVE);
                    return;
                }

                failure.addSuppressed(new IOException(uri + "の応答の状態コードが" + statusCode + "だった"));
            }
        } finally {
            Files.deleteIfExists(temporaryFile);
        }

        throw failure;
    }
}
